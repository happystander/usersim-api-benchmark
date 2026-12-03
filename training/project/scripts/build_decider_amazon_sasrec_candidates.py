#!/usr/bin/env python3
"""CPU stages for the new Amazon next-item experiment (never starts a GPU job).

Pipeline: plan -> inspect CSVs -> select/static metadata/prior prefixes ->
external audited SASRec train/rank -> build immutable native Decider cache.
Every stage writes a new artifact; shortages fail instead of duplicating GTs.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.data import NoShuffle, sha256_file
from decider.prompt import build, MAX_OPTIONS

DOMAINS = {
    'amazon_industrial': 'Industrial_and_Scientific',
    'amazon_games': 'Video_Games',
    'amazon_office': 'Office_Products',
}
BASE = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/'
DEFAULT_RAW = ROOT / 'data/raw/Amazon2023_candidate3'
DEFAULT_OUT = ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011'
SEED = 20261011
DEFAULT_OOD_SELECTIONS = [ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_v1' / domain / 'selection.jsonl'
                         for domain in ('amazon_books', 'amazon_movies')]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), 'Refusing to overwrite: ' + str(path))
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def json_rows(path):
    with Path(path).open() as handle:
        for line in handle:
            require(bool(line.strip()), 'Blank JSONL row')
            yield json.loads(line)


def write_rows(path, rows):
    with Path(path).open('x') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def proof(path):
    path = Path(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}


def priority(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def event_id(domain, user, item, timestamp):
    return priority('amazon2023-5core-review-event', domain, user, item, int(timestamp))


def read_ood_exclusions(paths):
    """Category names differ, but the same Amazon review can occur in two files."""
    excluded, evidence = set(), {}
    for path in paths:
        path = Path(path)
        require(path.is_file(), 'Fixed OOD selection missing: ' + str(path))
        evidence[str(path.resolve())] = sha256_file(path)
        manifest_path = path.parent / 'manifest.json'
        if manifest_path.is_file():
            info = read(manifest_path)
            require(info.get('files', {}).get(path.name, {}).get('sha256') == sha256_file(path), 'Fixed OOD selection seal changed')
            evidence[str(manifest_path.resolve())] = sha256_file(manifest_path)
        for row in json_rows(path):
            excluded.add((str(row['user_id']), str(row['target_item_id']), int(row['target_timestamp'])))
    return excluded, evidence


def without_heldout(events, excluded):
    return [r for r in events if (str(r[1]), str(r[2]), int(r[4])) not in excluded]


def sources(raw, core=5, metadata_raw=None):
    require(core in (0, 5), 'Only official de-duplicated 0-core/5-core sources are supported')
    return {domain: {
        'review': {'path': str(Path(raw) / (category + '.csv.gz')),
                   'url': BASE + f'benchmark/{core}core/rating_only/' + category + '.csv.gz'},
        'meta': {'path': str(Path(metadata_raw or raw) / ('meta_' + category + '.jsonl.gz')),
                 'url': BASE + 'raw/meta_categories/meta_' + category + '.jsonl.gz'},
    } for domain, category in DOMAINS.items()}


def pin_source(spec):
    path = Path(spec['path'])
    require(path.is_file(), 'Required source is absent: ' + str(path))
    provenance = path.with_suffix(path.suffix + '.source.json')
    require(provenance.is_file(), 'Source lacks downloader provenance: ' + str(path))
    info = read(provenance)
    require(info.get('url') == spec['url'] and info.get('sha256') == sha256_file(path),
            'Source URL/hash differs: ' + str(path))
    require(info.get('bytes', path.stat().st_size) == path.stat().st_size, 'Source size differs')
    return {str(path.resolve()): sha256_file(path), str(provenance.resolve()): sha256_file(provenance)}


def clean(value, limit):
    if not isinstance(value, str):
        return ''
    return ' '.join(html.unescape(value).split())[:limit]


def safe_metadata(row):
    """Whitelist identifying product text, excluding reviews and aggregates."""
    title = clean(row.get('title'), 180)
    categories = row.get('categories') or []
    categories = [clean(x, 100) for x in categories if isinstance(x, str)] if isinstance(categories, list) else []
    details = row.get('details') or {}
    details = details if isinstance(details, dict) else {}
    attributes = {key: clean(details.get(key), 70) for key in
                  ('Brand', 'Manufacturer', 'Material', 'Platform', 'Color', 'Size', 'Style')}
    attributes = {key: value for key, value in attributes.items() if value}
    def text_list(key):
        value = row.get(key) or []
        return clean(' '.join(x for x in value if isinstance(x, str)), 180) if isinstance(value, list) else ''
    return {'title': title, 'categories': clean(' > '.join(categories), 120),
            'attributes': attributes, 'features': text_list('features'), 'description': text_list('description')}


def item_text(item, metadata, *, history=False):
    parts = [f'Item {item}', metadata.get('title', '')]
    if metadata.get('categories'):
        parts.append('Category: ' + metadata['categories'])
    attributes = metadata.get('attributes') or {}
    if attributes:
        parts.append(clean('; '.join(k + ': ' + v for k, v in attributes.items()), 150))
    if not history:
        parts.extend(metadata.get(key, '') for key in ('features', 'description'))
    return ' | '.join(x for x in parts if x)


def open_db(path):
    return sqlite3.connect('file:' + str(Path(path).resolve()) + '?mode=ro', uri=True)


def user_groups(db, domain=None):
    where, parameters = (' WHERE domain=?', (domain,)) if domain else ('', ())
    query = 'SELECT domain,user_id,item_id,rating,timestamp,source_id FROM events' + where + ' ORDER BY domain,user_id,timestamp,item_id'
    for key, group in itertools.groupby(db.execute(query, parameters), lambda r: (r[0], r[1])):
        yield key, list(group)


def review_identity(row):
    """Record objective malformed-source exclusions, never label/difficulty filters."""
    user, item = row['user_id'], row['parent_asin']
    reasons = []
    if not user or not item:
        reasons.append('missing_identity')
    try:
        stamp = int(row['timestamp'])
    except (ValueError, TypeError):
        stamp = None
        reasons.append('invalid_timestamp')
    else:
        if stamp <= 0:
            reasons.append('nonpositive_timestamp')
    try:
        rating = float(row['rating'])
    except (ValueError, TypeError):
        rating = None
        reasons.append('invalid_rating')
    else:
        if not math.isfinite(rating) or not 1 <= rating <= 5:
            reasons.append('invalid_rating')
    return user, item, stamp, rating, reasons


def inspect(raw, out, domains=None, core=5, invalid_policy='reject'):
    """Stream official de-duplicated CSVs and measure actual long-history supply."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'reviews.sqlite3'
    require(not path.exists(), 'Review index already exists')
    require(invalid_policy in ('reject', 'exclude'), 'Invalid malformed-source policy')
    evidence, counts, invalid_files = {}, {}, {}
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE events(domain TEXT,user_id TEXT,item_id TEXT,rating REAL,timestamp INTEGER,source_id TEXT,PRIMARY KEY(domain,user_id,item_id))')
        for domain, specs in sources(raw, core).items():
            if domains is not None and domain not in domains:
                continue
            evidence.update(pin_source(specs['review']))
            n, duplicates, invalid_n, invalid_reasons = 0, 0, 0, Counter()
            invalid_path = out / (domain + '.invalid_rows.jsonl')
            with gzip.open(specs['review']['path'], 'rt', newline='') as handle, invalid_path.open('x') as invalid_log:
                reader = csv.DictReader(handle)
                require(set(reader.fieldnames or []) == {'user_id', 'parent_asin', 'rating', 'timestamp'}, 'Unexpected official CSV schema')
                batch = []
                for row in reader:
                    n += 1
                    user, item, stamp, rating, reasons = review_identity(row)
                    if reasons:
                        invalid_n += 1
                        invalid_reasons.update(reasons)
                        invalid_log.write(json.dumps({'source_line': n + 1, 'source_row_sha256': priority(row), 'reasons': reasons}) + '\n')
                        require(invalid_policy == 'exclude', f'{domain} line {n + 1}: malformed source row {reasons}; no index was sealed')
                        continue
                    batch.append((domain, user, item, rating, stamp, event_id(domain, user, item, stamp)))
                    if len(batch) == 10000:
                        before = db.total_changes
                        db.executemany('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?)', batch)
                        duplicates += len(batch) - (db.total_changes - before)
                        batch.clear()
                    if n % 1000000 == 0:
                        print(json.dumps({'event': 'inspect_domain_progress', 'domain': domain, 'source_rows': n,
                                          'invalid_rows': invalid_n}), flush=True)
                if batch:
                    before = db.total_changes
                    db.executemany('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?)', batch)
                    duplicates += len(batch) - (db.total_changes - before)
            # Upstream advertises de-duplication. Never silently change its target population.
            require(duplicates == 0, f'{domain}: upstream user/item duplicates found; review source before proceeding')
            counts[domain] = {'source_rows': n, 'indexed_rows': n - invalid_n, 'invalid_rows': invalid_n,
                              'invalid_reasons': dict(invalid_reasons), 'duplicate_user_item_pairs': duplicates}
            invalid_files[domain] = proof(invalid_path)
            evidence[str(invalid_path.resolve())] = invalid_files[domain]['sha256']
            db.commit()
            print(json.dumps({'event': 'inspect_domain_complete', 'domain': domain, **counts[domain]}), flush=True)
        db.execute('CREATE INDEX chronological_user ON events(domain,user_id,timestamp,item_id)')
        db.execute('CREATE INDEX event_time ON events(timestamp)')
        db.execute('CREATE INDEX item_time ON events(domain,item_id,timestamp)')
        db.commit()
        timestamps = np.fromiter((r[0] for r in db.execute('SELECT timestamp FROM events')), dtype=np.int64)
        cuts = [int(x) for x in np.quantile(timestamps, [0.4, 0.8, 0.9], method='higher')]
        require(cuts[0] < cuts[1] < cuts[2], 'Cannot form three strict chronological windows')
        survey = survey_supply(db, cuts, domains)
    report = {'status': 'PASS', 'schema': 'amazon_sasrec_review_index_v1', 'review_core': core, 'source_evidence_sha256': evidence,
              'files': {'reviews': proof(path)}, 'counts': counts, 'invalid_source_rows': invalid_files,
              'malformed_source_policy': invalid_policy + ': require nonempty user/item, timestamp>0 and finite 1..5 rating; every rejected line/hash recorded.',
              'suggested_cutoffs': {'T0': cuts[0], 'T1': cuts[1], 'T2': cuts[2]},
              'cutoff_rule': 'Global review timestamp quantiles 40%,80%,90%; selection is model-blind.',
              'supply': survey, 'note': 'CSV-only optimistic supply. Metadata availability and prior fit-catalog filters reduce it.'}
    dump(out / 'review_index_manifest.json', report)
    return report


def time_split(timestamp, cuts):
    t0, t1, t2 = cuts
    if timestamp < t0:
        return 'prior'
    if timestamp < t1:
        return 'train'
    if timestamp < t2:
        return 'validation'
    return 'test'


def survey_supply(db, cuts, domains=None):
    result = {}
    for domain in DOMAINS if domains is None else domains:
        lengths = []
        supply = defaultdict(Counter)
        user_supply = defaultdict(set)
        for (_, user), events in user_groups(db, domain):
            stamps = [r[4] for r in events]
            lengths.append(len(events))
            for row in events:
                count = bisect_left(stamps, row[4])
                split = time_split(row[4], cuts)
                for threshold in (1, 5, 10, 20, 50):
                    if count >= threshold:
                        supply[split][str(threshold)] += 1
                        user_supply[(split, threshold)].add(user)
        result[domain] = {
            'users': len(lengths), 'interactions': sum(lengths),
            'user_sequence_length': {'median': float(np.median(lengths)), 'p90': float(np.quantile(lengths, .9)), 'max': max(lengths)},
            'targets_by_strict_past_history_threshold': {split: dict(c) for split, c in supply.items()},
            'users_by_strict_past_history_threshold': {split: {str(t): len(user_supply[(split, t)]) for t in (1, 5, 10, 20, 50)} for split in supply},
        }
    return result


def quotas(total, names):
    q, remainder = divmod(total, len(names))
    return {name: q + int(i < remainder) for i, name in enumerate(names)}


def prepare_metadata(raw, index_dir, out, reuse=None, metadata_raw=None):
    dbpath = Path(out) / 'metadata.sqlite3'
    require(not dbpath.exists(), 'Static metadata index already exists')
    evidence, coverage = {}, {}
    index_sha = sha256_file(Path(index_dir) / 'reviews.sqlite3')
    specs_all = sources(raw, metadata_raw=metadata_raw)
    if reuse is not None:
        reuse = Path(reuse)
        require(reuse.is_file(), 'Reusable static metadata index is absent')
        reuse_sha = sha256_file(reuse)
        seal = reuse.parent / 'metadata_index_manifest.json'
        if seal.is_file():
            info = read(seal)
            require(info['metadata_sha256'] == reuse_sha and info['review_index_sha256'] == index_sha,
                    'Reusable metadata does not match this frozen review index')
            evidence[str(seal.resolve())] = sha256_file(seal)
        else:
            # Compatibility with the completed first immutable inspection attempt.
            prior = read(reuse.parent / 'sasrec_input' / next(iter(DOMAINS)) / 'manifest.json')
            inherited = prior['source_evidence_sha256']
            require(inherited.get(str(reuse.resolve())) == reuse_sha
                    and inherited.get(str((Path(index_dir) / 'reviews.sqlite3').resolve())) == index_sha,
                    'Reusable metadata lacks a matching prior/source seal')
        for specs in specs_all.values():
            evidence.update(pin_source(specs['meta']))
        require(not Path(str(reuse) + '-wal').exists() and not Path(str(reuse) + '-journal').exists(),
                'Cannot clone an active metadata database')
        shutil.copyfile(reuse, dbpath)
        evidence[str(reuse.resolve())] = reuse_sha
        with open_db(Path(index_dir) / 'reviews.sqlite3') as reviews, open_db(dbpath) as db:
            for domain in DOMAINS:
                n = reviews.execute('SELECT count(DISTINCT item_id) FROM events WHERE domain=?', (domain,)).fetchone()[0]
                m = db.execute('SELECT count(*) FROM metadata WHERE domain=?', (domain,)).fetchone()[0]
                coverage[domain] = {'review_items': n, 'items_with_title': m}
        dump(Path(out) / 'metadata_index_manifest.json', {'status': 'PASS', 'review_index_sha256': index_sha,
             'metadata_sha256': sha256_file(dbpath), 'source_evidence_sha256': evidence, 'coverage': coverage})
        return evidence, coverage
    with open_db(Path(index_dir) / 'reviews.sqlite3') as reviews, sqlite3.connect(dbpath) as db:
        db.execute('CREATE TABLE metadata(domain TEXT,item_id TEXT,payload TEXT,PRIMARY KEY(domain,item_id))')
        for domain, specs in specs_all.items():
            evidence.update(pin_source(specs['meta']))
            needed = {r[0] for r in reviews.execute('SELECT DISTINCT item_id FROM events WHERE domain=?', (domain,))}
            matched = set()
            with gzip.open(specs['meta']['path'], 'rt') as handle:
                for line in handle:
                    source = json.loads(line)
                    item = source.get('parent_asin')
                    if item not in needed or item in matched:
                        continue
                    payload = safe_metadata(source)
                    if payload['title']:
                        db.execute('INSERT INTO metadata VALUES(?,?,?)', (domain, item, json.dumps(payload, ensure_ascii=False)))
                        matched.add(item)
            coverage[domain] = {'review_items': len(needed), 'items_with_title': len(matched)}
            db.commit()
    dump(Path(out) / 'metadata_index_manifest.json', {'status': 'PASS', 'review_index_sha256': index_sha,
         'metadata_sha256': sha256_file(dbpath), 'source_evidence_sha256': evidence, 'coverage': coverage})
    return evidence, coverage


def make_prior(domain, groups, metas, cutoff, directory, min_prior_items=3):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    kept = []
    for (_, user), events in groups:
        past = [r for r in events if r[4] < cutoff and r[2] in metas]
        if len(past) >= min_prior_items and len({r[4] for r in past}) >= 3:
            kept.append((user, past))
    catalog = sorted({r[2] for _, rows in kept for r in rows})
    vocab = {'items': [None] + catalog, 'item_to_index': {item: i + 1 for i, item in enumerate(catalog)}}
    require(catalog and kept, 'No usable strictly prior SASRec sequences: ' + domain)
    fit_items = sorted({vocab['item_to_index'][r[2]] for _, rows in kept for r in rows if r[4] < rows[-1][4]})
    records = [{'user_id': user, 'items': [vocab['item_to_index'][r[2]] for r in rows],
                'timestamps': [r[4] for r in rows], 'source_ids': [r[5] for r in rows]} for user, rows in kept]
    dump(directory / 'vocab.json', vocab)
    write_rows(directory / 'sequences.jsonl', records)
    info = {'schema': 'amazon_sasrec_prior_v1', 'domain': domain, 'cutoff': cutoff,
            'fit_max_timestamp': max(r[4] for _, rows in kept for r in rows if r[4] < rows[-1][4]),
            'prior_max_timestamp': max(r[4] for _, rows in kept for r in rows),
            'fit_item_ids': fit_items, 'item_count': len(catalog), 'user_count': len(kept),
            'event_count': sum(len(rows) for _, rows in kept), 'no_future_decider_target': True,
            'min_prior_interactions': min_prior_items, 'min_prior_distinct_timestamps': 3,
            'holdout_policy': 'Remove the entire last-timestamp group per user; choose its item-sorted first item for prior validation.',
            'files': {'vocab': proof(directory / 'vocab.json'), 'sequences': proof(directory / 'sequences.jsonl')}}
    return info, vocab


def choose_targets(pools, sizes, *, max_per_user=12, seed=SEED, max_heldout_per_user=1):
    """Distinct real events, longer strict histories first, bounded user reuse."""
    counts, selected, used_events = Counter(), [], set()
    # Reserve future held-out targets first; never turn them into training targets.
    for split in ('test', 'validation', 'train'):
        for domain, count in quotas(sizes[split], list(DOMAINS)).items():
            pool = sorted(pools.get((split, domain), []),
                          key=lambda r: (-r['history_available_count'], priority(seed, 'target', r['sample_id'])))
            taken, local = [], Counter()
            for row in pool:
                user = (domain, row['user_id'])
                physical_event = (str(row['user_id']), str(row['target_item_id']), int(row['target_timestamp']))
                if physical_event in used_events or counts[user] >= max_per_user or (split != 'train' and local[user] >= max_heldout_per_user):
                    continue
                taken.append(dict(row))
                used_events.add(physical_event)
                counts[user] += 1
                local[user] += 1
                if len(taken) == count:
                    break
            require(len(taken) == count,
                    f'Supply shortage {split}/{domain}: requested {count}, available {len(taken)} after history/catalog/user-cap filters. No duplication or history relaxation is allowed.')
            taken.sort(key=lambda r: priority(seed, 'K', r['sample_id']))
            for i, row in enumerate(taken):
                row.update(split=split, n_options=5 + i % 6)
            selected.extend(taken)
    require(len({r['target_source_id'] for r in selected}) == len(selected), 'Target overlaps splits')
    require(len(used_events) == len(selected), 'The same physical Amazon review was selected in two categories')
    selected.sort(key=lambda r: (r['split'], priority(seed, 'mixed-order', r['sample_id'])))
    return selected


def survey_grid(index_dir, metadata_path, out, min_history=10, max_per_user=12, seed=SEED,
                exclude_paths=None, min_prior_items=3,
                q0_values=(.2, .3, .4, .5, .6, .7), q1_values=(.6, .7, .8, .85, .9),
                q2_values=(.8, .85, .9, .93, .95), max_heldout_per_user=1):
    """Choose time windows from audited supply alone, never prediction outcomes."""
    index_dir, metadata_path, out = Path(index_dir), Path(metadata_path), Path(out)
    require(not out.exists(), 'Supply-grid report already exists')
    source = read(index_dir / 'review_index_manifest.json')
    require(source['files']['reviews'] == proof(index_dir / 'reviews.sqlite3'), 'Review index changed')
    require(set(source['counts']) == set(DOMAINS), 'Supply grid requires all three domains')
    for path, digest in source['source_evidence_sha256'].items():
        require(sha256_file(path) == digest, 'Grid review source changed')
    meta_sha = sha256_file(metadata_path)
    meta_seal = metadata_path.parent / 'metadata_index_manifest.json'
    if meta_seal.is_file():
        info = read(meta_seal)
        require(info['metadata_sha256'] == meta_sha and info['review_index_sha256'] == source['files']['reviews']['sha256'],
                'Grid metadata index belongs to a different review population')
    else:
        inherited = read(metadata_path.parent / 'sasrec_input' / next(iter(DOMAINS)) / 'manifest.json')['source_evidence_sha256']
        require(inherited.get(str(metadata_path.resolve())) == meta_sha
                and inherited.get(str((index_dir / 'reviews.sqlite3').resolve())) == source['files']['reviews']['sha256'],
                'Grid metadata lacks a matching prior/source seal')
    excluded, exclusion_evidence = read_ood_exclusions(DEFAULT_OOD_SELECTIONS if exclude_paths is None else exclude_paths)
    sizes = {'train': 50000, 'validation': 5000, 'test': 5000}
    records = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with open_db(index_dir / 'reviews.sqlite3') as db, open_db(metadata_path) as meta_db, \
            out.with_suffix('.trials.jsonl').open('x') as trial_file:
        timestamps = np.fromiter((r[0] for r in db.execute('SELECT timestamp FROM events')), dtype=np.int64)
        quantiles = sorted(set(q0_values + q1_values + q2_values))
        cutvalues = dict(zip(quantiles, (int(x) for x in np.quantile(timestamps, quantiles, method='higher'))))
        del timestamps
        metas = {domain: {r[0] for r in meta_db.execute('SELECT item_id FROM metadata WHERE domain=?', (domain,))}
                 for domain in DOMAINS}
        for q0 in q0_values:
            cutoff, eligible, prior_stats, empty_counts, catalog_counts = cutvalues[q0], {}, {}, Counter(), Counter()
            for domain in DOMAINS:
                fit_items, nusers, nevents = set(), 0, 0
                for _, events in user_groups(db, domain):
                    events = without_heldout(events, excluded)
                    past = [r for r in events if r[4] < cutoff and r[2] in metas[domain]]
                    if len(past) >= min_prior_items and len({r[4] for r in past}) >= 3:
                        nusers += 1
                        nevents += len(past)
                        fit_items.update(r[2] for r in past if r[4] < past[-1][4])
                prior_stats[domain] = {'users': nusers, 'events': nevents, 'fit_catalog_items': len(fit_items)}
                targets = []
                for (_, user), events in user_groups(db, domain):
                    events = without_heldout(events, excluded)
                    stamps = [r[4] for r in events]
                    for row in events:
                        h = bisect_left(stamps, row[4])
                        if row[4] < cutoff or h < min_history or row[2] not in fit_items:
                            continue
                        history = events[:h]
                        if row[2] in {r[2] for r in history}:
                            continue
                        known = {r[2] for r in history if r[2] in fit_items}
                        if not known:
                            empty_counts[domain] += 1
                            continue
                        if len(fit_items) - len(known) < 10:
                            catalog_counts[domain] += 1
                            continue
                        targets.append({'sample_id': row[5], 'target_source_id': row[5], 'target_item_id': row[2], 'user_id': user,
                                        'domain': domain, 'target_timestamp': row[4], 'history_available_count': h})
                eligible[domain] = targets
            for q1, q2 in itertools.product(q1_values, q2_values):
                if not q0 < q1 < q2:
                    continue
                cuts = [cutvalues[q] for q in (q0, q1, q2)]
                if not cuts[0] < cuts[1] < cuts[2]:
                    continue
                pools = defaultdict(list)
                for domain, targets in eligible.items():
                    for row in targets:
                        pools[(time_split(row['target_timestamp'], cuts), domain)].append(row)
                counts = {f'{split}/{domain}': len(pools[(split, domain)]) for split in sizes for domain in DOMAINS}
                users = {f'{split}/{domain}': len({r['user_id'] for r in pools[(split, domain)]})
                         for split in sizes for domain in DOMAINS}
                ratios = []
                for split, size in sizes.items():
                    for domain, quota in quotas(size, list(DOMAINS)).items():
                        available = counts[f'{split}/{domain}'] if split == 'train' else sum(
                            min(n, max_heldout_per_user) for n in Counter(r['user_id'] for r in pools[(split, domain)]).values())
                        ratios.append(available / quota)
                item = {'quantiles': [q0, q1, q2], 'cutoffs': cuts, 'eligible_target_counts': counts,
                        'eligible_user_counts': users, 'minimum_necessary_capacity_ratio': min(ratios),
                        'prior_supply': prior_stats, 'excluded_empty_sasrec_known_history_by_domain': dict(empty_counts),
                        'excluded_fewer_than10_unseen_catalog_items_by_domain': dict(catalog_counts),
                        'feasible': False}
                if min(ratios) >= 1:
                    try:
                        selected = choose_targets(pools, sizes, max_per_user=max_per_user, seed=seed,
                                                  max_heldout_per_user=max_heldout_per_user)
                    except ValueError as error:
                        item['cap_shortage'] = str(error)
                    else:
                        histories = np.array([r['history_available_count'] for r in selected])
                        item.update(feasible=True, selected_history={'mean': float(histories.mean()),
                                    'median': float(np.median(histories)), 'min': int(histories.min()),
                                    'fraction_ge20': float((histories >= 20).mean()),
                                    'fraction_ge50': float((histories >= 50).mean())})
                records.append(item)
                trial_file.write(json.dumps(item, separators=(',', ':')) + '\n')
            trial_file.flush()
            print(json.dumps({'event': 'survey_grid_T0_complete', 'q0': q0, 'prior_supply': prior_stats,
                              'eligible_targets': {d: len(rows) for d, rows in eligible.items()},
                              'feasible_so_far': sum(r['feasible'] for r in records)}), flush=True)
    feasible = [r for r in records if r['feasible']]
    recommended = max(feasible, key=lambda r: (r['selected_history']['mean'], r['minimum_necessary_capacity_ratio'])) if feasible else None
    result = {'status': 'MEASURED', 'review_core': source.get('review_core', 5), 'sizes': sizes,
              'min_history_count': min_history, 'min_prior_interactions': min_prior_items,
              'max_heldout_targets_per_user_domain_split': max_heldout_per_user,
              'max_targets_per_domain_user': max_per_user, 'n_trials': len(records), 'n_feasible': len(feasible),
              'selection_rule': 'Model-blind strict chronological supply; exact quotas and user caps. Prefer longest mean selected history among feasible windows.',
              'recommended': recommended, 'best_capacity': max(records, key=lambda r: r['minimum_necessary_capacity_ratio']),
              'trials': records, 'source_evidence_sha256': {**source['source_evidence_sha256'], **exclusion_evidence,
                  str((index_dir / 'reviews.sqlite3').resolve()): sha256_file(index_dir / 'reviews.sqlite3'),
                  str(metadata_path.resolve()): sha256_file(metadata_path)},
              'code_sha256': {str(Path(__file__).resolve()): sha256_file(__file__)}}
    dump(out, result)
    return result


def select(raw, index_dir, out, cuts=None, sizes=None, min_history=20, max_per_user=12, seed=SEED, exclude_paths=None,
           reuse_metadata=None, metadata_raw=None, min_prior_items=3, max_heldout_per_user=1):
    out, index_dir = Path(out), Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / 'selection_manifest.json').exists(), 'Selection already frozen')
    source = read(index_dir / 'review_index_manifest.json')
    require(set(source['counts']) == set(DOMAINS), 'Final selection requires the complete three-domain review index')
    require(source['files']['reviews'] == proof(index_dir / 'reviews.sqlite3'), 'Review index changed')
    for path, digest in source['source_evidence_sha256'].items():
        require(sha256_file(path) == digest, 'Review source changed')
    cuts = cuts or [source['suggested_cutoffs'][key] for key in ('T0', 'T1', 'T2')]
    require(len(cuts) == 3 and cuts[0] < cuts[1] < cuts[2], 'Invalid chronological cutoffs')
    sizes = sizes or {'train': 50000, 'validation': 5000, 'test': 5000}
    excluded, exclusion_evidence = read_ood_exclusions(DEFAULT_OOD_SELECTIONS if exclude_paths is None else exclude_paths)
    write_rows(out / 'excluded_ood_targets.jsonl', [{'user_id': u, 'target_item_id': i, 'target_timestamp': t} for u, i, t in sorted(excluded)])
    meta_evidence, coverage = prepare_metadata(raw, index_dir, out, reuse_metadata, metadata_raw)
    evidence = {**source['source_evidence_sha256'], **meta_evidence, **exclusion_evidence,
                str((out / 'excluded_ood_targets.jsonl').resolve()): sha256_file(out / 'excluded_ood_targets.jsonl'),
                str((index_dir / 'reviews.sqlite3').resolve()): sha256_file(index_dir / 'reviews.sqlite3'),
                str((index_dir / 'review_index_manifest.json').resolve()): sha256_file(index_dir / 'review_index_manifest.json'),
                str((out / 'metadata.sqlite3').resolve()): sha256_file(out / 'metadata.sqlite3'),
                str((out / 'metadata_index_manifest.json').resolve()): sha256_file(out / 'metadata_index_manifest.json')}
    priors, pools = {}, defaultdict(list)
    excluded_counts, excluded_prior_counts, empty_known_history, insufficient_catalog = Counter(), Counter(), Counter(), Counter()
    with open_db(index_dir / 'reviews.sqlite3') as db, open_db(out / 'metadata.sqlite3') as meta_db:
        for domain in DOMAINS:
            metas = {r[0]: json.loads(r[1]) for r in meta_db.execute('SELECT item_id,payload FROM metadata WHERE domain=?', (domain,))}
            prior, vocab = make_prior(domain, ((key, without_heldout(events, excluded)) for key, events in user_groups(db, domain)),
                                      metas, cuts[0], out / 'sasrec_input' / domain, min_prior_items)
            prior['source_evidence_sha256'] = evidence
            dump(out / 'sasrec_input' / domain / 'manifest.json', prior)
            priors[domain] = {'directory': str((out / 'sasrec_input' / domain).resolve()), 'manifest_sha256': sha256_file(out / 'sasrec_input' / domain / 'manifest.json')}
            fit_items = {vocab['items'][i] for i in prior['fit_item_ids']}
            for (_, user), events in user_groups(db, domain):
                removed = [r for r in events if (str(r[1]), str(r[2]), int(r[4])) in excluded]
                excluded_counts[domain] += len(removed)
                excluded_prior_counts[domain] += sum(r[4] < cuts[0] for r in removed)
                events = without_heldout(events, excluded)
                stamps = [r[4] for r in events]
                for row in events:
                    split = time_split(row[4], cuts)
                    h = bisect_left(stamps, row[4])
                    if split == 'prior' or h < min_history or row[2] not in fit_items:
                        continue
                    history = events[:h]
                    if row[2] in {r[2] for r in history}:
                        continue
                    known_history = [vocab['item_to_index'][r[2]] for r in history if r[2] in fit_items]
                    if not known_history:
                        empty_known_history[domain] += 1
                        continue
                    if len(fit_items) - len(set(known_history)) < 10:
                        insufficient_catalog[domain] += 1
                        continue
                    pools[(split, domain)].append({
                        'sample_id': row[5], 'id': row[5], 'domain': domain, 'user_id': user,
                        'target_source_id': row[5], 'target_item_id': row[2], 'target_timestamp': row[4],
                        'history_available_count': h,
                        'history_item_indices': known_history})
    # Publish measured supply even if requested quotas cannot be met. Root can
    # decide the next source/history threshold using facts, without a GPU job.
    dump(out / 'candidate_supply.json', {'status': 'MEASURED', 'cutoffs': dict(zip(('T0', 'T1', 'T2'), cuts)),
         'min_history_count': min_history, 'max_targets_per_domain_user': max_per_user,
         'max_heldout_targets_per_user_domain_split': max_heldout_per_user,
         'eligible_target_counts': {f'{split}/{domain}': len(pool) for (split, domain), pool in pools.items()},
         'eligible_user_counts': {f'{split}/{domain}': len({r['user_id'] for r in pool}) for (split, domain), pool in pools.items()},
         'excluded_fixed_ood_gt_events_by_domain': dict(excluded_counts),
         'excluded_fixed_ood_gt_prior_events_by_domain': dict(excluded_prior_counts),
         'excluded_empty_sasrec_known_history_by_domain': dict(empty_known_history),
         'excluded_fewer_than10_unseen_catalog_items_by_domain': dict(insufficient_catalog),
         'min_prior_interactions': min_prior_items,
         'note': 'Before global user caps and fixed domain quotas; no GTs duplicated.'})
    selected = choose_targets(pools, sizes, max_per_user=max_per_user, seed=seed,
                              max_heldout_per_user=max_heldout_per_user)
    write_rows(out / 'targets.jsonl', selected)
    manifest = {'schema': 'amazon_sasrec_selection_v1', 'status': 'PASS', 'seed': seed, 'cutoffs': dict(zip(('T0', 'T1', 'T2'), cuts)),
                'sizes': sizes, 'min_history_count': min_history, 'max_targets_per_domain_user': max_per_user,
                'min_prior_interactions': min_prior_items, 'review_core': source.get('review_core', 5),
                'max_heldout_targets_per_user_domain_split': max_heldout_per_user,
                'evaluation_resampling_unit': 'user_id; keep all targets of the same user together in bootstrap resampling.',
                'excluded_empty_sasrec_known_history_by_domain': dict(empty_known_history),
                'excluded_fewer_than10_unseen_catalog_items_by_domain': dict(insufficient_catalog),
                'split_user_policy': f'Chronological event splits; users may recur, each physical GT once globally; validation/test at most {max_heldout_per_user} targets/user/domain/split; total at most {max_per_user}/user/domain. Bootstrap by user.',
                'metadata_coverage': coverage, 'source_evidence_sha256': evidence, 'priors': priors,
                'fixed_ood_gt_exclusion': {'n_unique_review_events': len(excluded), 'file': 'excluded_ood_targets.jsonl',
                                          'excluded_source_events_by_domain': dict(excluded_counts),
                                          'excluded_prior_events_by_domain': dict(excluded_prior_counts),
                                          'policy': 'Exclude identical (user,parent_asin,timestamp) from SASRec prior fit, new GTs, and all supplied histories across categories.'},
                'files': {'targets': proof(out / 'targets.jsonl')}, 'review_index': str(index_dir.resolve()),
                'eligible_supply': {f'{split}/{domain}': len(pool) for (split, domain), pool in pools.items()},
                'selection_rule': 'More strict past interactions first, seeded source-ID tie-break; no model scores used.',
                'code_sha256': {str(Path(__file__).resolve()): sha256_file(__file__)}}
    dump(out / 'selection_manifest.json', manifest)
    return manifest


def inject_and_balance(selected, ranked, vocabs, seed=SEED):
    """Real SASRec top-K -> random replacement if absent -> balanced GT position."""
    groups = defaultdict(list)
    for original in selected:
        row = dict(original)
        ranking = ranked[row['sample_id']]
        top = ranking['top_item_indices']
        scores = ranking.get('scores')
        require(len(top) >= 10 and len(set(top)) == len(top) and all(type(i) is int and i > 0 for i in top), 'Ranking must provide at least ten unique valid items')
        require(isinstance(scores, list) and len(scores) == len(top)
                and all(type(x) in (int, float) and math.isfinite(x) for x in scores), 'Raw SASRec scores must match all original candidates')
        require(all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), 'Raw SASRec scores must be rank sorted')
        require(not set(top) & set(row['history_item_indices']), 'SASRec recommends an already seen item')
        vocab = vocabs[row['domain']]
        require(all(i < len(vocab['items']) for i in top), 'SASRec candidate is outside prior vocab')
        ids = [vocab['items'][i] for i in top[:row['n_options']]]
        all_top_ids = [vocab['items'][i] for i in top]
        original_rank = all_top_ids.index(row['target_item_id']) + 1 if row['target_item_id'] in all_top_ids else None
        rng = random.Random(priority(seed, 'replace', row['sample_id']))
        injected = row['target_item_id'] not in ids
        replacement = rng.randrange(len(ids)) if injected else None
        if injected:
            ids[replacement] = row['target_item_id']
        require(len(set(ids)) == len(ids) and ids.count(row['target_item_id']) == 1, 'Invalid GT insertion')
        row.update(candidate_item_ids=ids, gt_injected=injected, replaced_original_rank=replacement,
                   selected_k=row['n_options'], sasrec_top_item_ids=all_top_ids, sasrec_top_scores=scores,
                   sasrec_gt_top10_rank=original_rank, sasrec_topk_gt_present=not injected,
                   sasrec_original_recall_at_k=int(not injected),
                   sasrec_original_ndcg_at_k=(1 / math.log2(original_rank + 1) if not injected else 0.0))
        groups[(row['split'], row['domain'], row['n_options'])].append(row)
    result = []
    for (_, _, k), rows in groups.items():
        rows.sort(key=lambda r: priority(seed, 'position-balance', r['sample_id']))
        for i, row in enumerate(rows):
            position = i % k
            other = [x for x in row['candidate_item_ids'] if x != row['target_item_id']]
            random.Random(priority(seed, 'others', row['sample_id'])).shuffle(other)
            other.insert(position, row['target_item_id'])
            row.update(candidate_item_ids=other, correct_index=position, label=position,
                       action='next_item_k' + str(k), task='next_item_k' + str(k), ordered=False)
            result.append(row)
    return sorted(result, key=lambda r: (r['split'], priority(seed, 'mixed-order', r['sample_id'])))


class CachedTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer, self.cache = tokenizer, {}

    def encode(self, text, **kwargs):
        if text not in self.cache:
            self.cache[text] = self.tokenizer.encode(text, **kwargs)
        return self.cache[text]


def pack_native(row, history, metadata, tokenizer, max_length=10000):
    """Keep a maximal complete recent-history suffix, with all candidate text."""
    tok = CachedTokenizer(tokenizer)
    options = [item_text(item, metadata.get(item, {})) for item in row['candidate_item_ids']]
    lines = [f'{r[4]} | {item_text(r[2], metadata.get(r[2], {}), history=True)} | rating={r[3]:g}' for r in history]
    question = 'Which candidate item will this user interact with next? Choose one item using only their prior interactions.'
    prefix = 'Amazon user interaction history (oldest to newest). Rating records are past implicit item interactions.\n'
    def native(start, gold):
        q = SimpleNamespace(text=question, options=options, gold=gold)
        return build(SimpleNamespace(context=prefix + '\n'.join(lines[start:]), qs=[q]), tok,
                     rng=NoShuffle(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31 - 1, layout='state_first', chat=None)
    start = len(history)
    empty = native(start, row['correct_index'])
    require(len(empty['ids']) < max_length, 'Complete candidates exhaust token budget')
    estimate = len(empty['ids'])
    while start and estimate + len(tok.encode('\n' + lines[start - 1], add_special_tokens=False)) <= max_length:
        start -= 1
        estimate += len(tok.encode('\n' + lines[start], add_special_tokens=False))
    item = native(start, row['correct_index'])
    while len(item['ids']) > max_length and start < len(history):
        start += 1
        item = native(start, row['correct_index'])
    while start:
        more = native(start - 1, row['correct_index'])
        if len(more['ids']) > max_length:
            break
        start -= 1
        item = more
    flipped = native(start, (row['correct_index'] + 1) % row['n_options'])
    require(item['ids'] == flipped['ids'] and item['slots'] == flipped['slots'], 'GT alters the native input')
    require(item['perms'] == [list(range(row['n_options']))] and item['golds'] == [row['correct_index']]
            and item['slots'] == [len(item['ids']) - 1] and len(item['ids']) <= max_length, 'Native option/slot contract changed')
    return item, history[start:], prefix + '\n'.join(lines[start:]), question, options


def write_native_split(directory, split, rows, db, metas, tokenizer, min_history, max_length, excluded=None):
    excluded = excluded or set()
    names = {'tokens': split + '.tokens.bin', **{k: split + '.' + k + '.npy' for k in ('token_offsets', 'lengths', 'slots', 'golds', 'nopts', 'metadata_offsets')},
             'metadata': split + '.metadata.jsonl'}
    arrays = {k: [] for k in ('lengths', 'slots', 'golds', 'nopts', 'metadata_offsets')}
    arrays['token_offsets'] = [0]
    distribution = defaultdict(lambda: {'n': 0, 'n_options': 0, 'class_counts': []})
    audit_rows = []
    with (directory / names['tokens']).open('xb') as tokens, (directory / names['metadata']).open('xb') as meta_file:
        for index, row in enumerate(rows):
            target = db.execute('SELECT source_id FROM events WHERE domain=? AND user_id=? AND item_id=? AND timestamp=?',
                                (row['domain'], row['user_id'], row['target_item_id'], row['target_timestamp'])).fetchone()
            require(target is not None and target[0] == row['target_source_id'], 'GT differs from its actual source event')
            require((str(row['user_id']), str(row['target_item_id']), row['target_timestamp']) not in excluded, 'Fixed OOD GT admitted into new targets')
            history = without_heldout(list(db.execute('SELECT domain,user_id,item_id,rating,timestamp,source_id FROM events WHERE domain=? AND user_id=? AND timestamp<? ORDER BY timestamp,item_id',
                                                    (row['domain'], row['user_id'], row['target_timestamp']))), excluded)
            require(len(history) == row['history_available_count'] and all(r[4] < row['target_timestamp'] for r in history), 'History/target temporal proof differs')
            require(row['target_item_id'] not in {r[2] for r in history}, 'GT was already seen')
            native, kept, context, question, options = pack_native(row, history, metas[row['domain']], tokenizer, max_length)
            require(len(kept) >= min_history, 'Native token budget retains fewer than the selected history threshold')
            encoded = np.asarray(native['ids'], dtype='<u4').tobytes()
            audit = {**row, 'index': index, 'sequence_length': len(native['ids']), 'student_input_sha256': hashlib.sha256(encoded).hexdigest(),
                     'history_kept_count': len(kept), 'history_source_ids': [r[5] for r in kept],
                     'history_timestamps': [r[4] for r in kept], 'history_item_ids': [r[2] for r in kept],
                     'candidate_metadata_sha256': priority([metas[row['domain']][x] for x in row['candidate_item_ids']]),
                     'context': context, 'question': question, 'options': options}
            tokens.write(encoded)
            arrays['token_offsets'].append(arrays['token_offsets'][-1] + len(native['ids']))
            for key, value in (('lengths', len(native['ids'])), ('slots', native['slots'][0]), ('golds', row['correct_index']), ('nopts', row['n_options'])):
                arrays[key].append(value)
            arrays['metadata_offsets'].append(meta_file.tell())
            meta_file.write((json.dumps({'task': row['action'], 'ex_id': row['sample_id'], 'metadata': audit}, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
            audit_rows.append(audit)
            key = row['domain'] + '/' + row['action']
            entry = distribution[key]
            if not entry['class_counts']:
                entry['class_counts'] = [0] * row['n_options']
                entry['n_options'] = row['n_options']
            entry['n'] += 1
            entry['class_counts'][row['correct_index']] += 1
    for key, values in arrays.items():
        dtype = '<u8' if key in ('token_offsets', 'metadata_offsets') else '<i2' if key == 'golds' else '<u2' if key == 'nopts' else '<u4'
        np.save(directory / names[key], np.asarray(values, dtype=dtype))
    row_path = directory / (split + '.rows.jsonl')
    write_rows(row_path, audit_rows)
    require(all(max(d['class_counts']) - min(d['class_counts']) <= 1 for d in distribution.values()), 'GT positions are unbalanced')
    return {'n_questions': len(rows), 'n_records': len(rows), 'n_tokens': arrays['token_offsets'][-1],
            'rows_file': row_path.name, 'rows_sha256': sha256_file(row_path), 'distribution': dict(distribution),
            'records_by_domain': dict(Counter(r['domain'] for r in rows)), 'files': {key: proof(directory / name) for key, name in names.items()},
            'sequence_length': {'min': min(arrays['lengths']), 'max': max(arrays['lengths']), 'mean': float(np.mean(arrays['lengths']))}}


def verify_rank_checkpoint(rank_proof, prior_dir, prior):
    """Bind every ranking to the complete past-only fitted model, not its name."""
    prior_dir = Path(prior_dir).resolve()
    expected = {'path': str(prior_dir), 'manifest_sha256': sha256_file(prior_dir / 'manifest.json'),
                'domain': prior['domain'], 'cutoff': prior['cutoff'],
                'vocab_sha256': prior['files']['vocab']['sha256'], 'sequences_sha256': prior['files']['sequences']['sha256'],
                'generator_fit_event_max_timestamp': prior['fit_max_timestamp'], 'no_future_decider_target': True,
                'train_item_ids_sha256': hashlib.sha256(json.dumps(sorted(prior['fit_item_ids']),
                                         sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()}
    identity = rank_proof.get('prior_identity', {})
    require(all(identity.get(key) == value for key, value in expected.items()), 'SASRec ranking uses another prior corpus')
    directory = Path(rank_proof['checkpoint_directory']).resolve()
    require(Path(rank_proof['checkpoint_path']).resolve() == directory / 'model.pt', 'SASRec checkpoint model path differs')
    marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS' and rank_proof['checkpoint_complete_sha256'] == sha256_file(directory / 'COMPLETE'),
            'SASRec checkpoint completion seal changed')
    files = marker.get('files_sha256', {})
    require(set(files) == {'model.pt', 'config.json', 'progress.json'}
            and files == rank_proof.get('checkpoint_files_sha256') and files['model.pt'] == rank_proof['checkpoint_sha256'],
            'SASRec checkpoint file seal differs')
    evidence = {str(directory / 'COMPLETE'): sha256_file(directory / 'COMPLETE')}
    for name, digest in files.items():
        require(sha256_file(directory / name) == digest, 'SASRec checkpoint file changed: ' + name)
        evidence[str(directory / name)] = digest
    config = read(directory / 'config.json')
    require(config.get('prior') == identity and config.get('source_sha256') == rank_proof.get('source_sha256')
            and bool(config.get('source_sha256')), 'SASRec checkpoint training prior/source differs from ranking')
    for path, digest in config['source_sha256'].items():
        require(sha256_file(path) == digest, 'Frozen SASRec source changed: ' + path)
        evidence[str(Path(path).resolve())] = digest
    return evidence


def build_cache(prepared, ranked_dir, out, model, max_length=10000):
    prepared, ranked_dir, out = Path(prepared), Path(ranked_dir), Path(out)
    require(not out.exists(), 'Native cache already exists; no overwrite allowed')
    selection = read(prepared / 'selection_manifest.json')
    require(selection['status'] == 'PASS' and selection['files']['targets'] == proof(prepared / 'targets.jsonl'), 'Selection changed')
    evidence = dict(selection['source_evidence_sha256'])
    evidence[str((prepared / 'selection_manifest.json').resolve())] = sha256_file(prepared / 'selection_manifest.json')
    evidence[str((prepared / 'targets.jsonl').resolve())] = sha256_file(prepared / 'targets.jsonl')
    for path, digest in evidence.items():
        require(sha256_file(path) == digest, 'Prepared source changed: ' + path)
    selected = list(json_rows(prepared / 'targets.jsonl'))
    ranked, vocabs = {}, {}
    for domain in DOMAINS:
        expected_domain_ids = {r['sample_id'] for r in selected if r['domain'] == domain}
        prior_dir = Path(selection['priors'][domain]['directory'])
        require(sha256_file(prior_dir / 'manifest.json') == selection['priors'][domain]['manifest_sha256'], 'Prior manifest changed')
        prior = read(prior_dir / 'manifest.json')
        require(prior['files']['vocab'] == proof(prior_dir / 'vocab.json'), 'Prior vocab changed')
        require(prior['files']['sequences'] == proof(prior_dir / 'sequences.jsonl'), 'Prior sequences changed')
        vocabs[domain] = read(prior_dir / 'vocab.json')
        ranking_path = ranked_dir / ('ranked.' + domain + '.jsonl')
        rank_proof_path = ranked_dir / ('ranked.' + domain + '.manifest.json')
        rank_proof = read(rank_proof_path)
        require(rank_proof.get('status') == 'PASS' and rank_proof.get('selection_sha256') == sha256_file(prepared / 'targets.jsonl')
                and rank_proof.get('vocab_sha256') == prior['files']['vocab']['sha256']
                and rank_proof.get('fit_max_timestamp') == prior['fit_max_timestamp'] < selection['cutoffs']['T0']
                and rank_proof.get('no_future_decider_target') is True
                and rank_proof.get('ranked_sha256') == sha256_file(ranking_path), 'SASRec ranking provenance is invalid')
        require(set(rank_proof.get('train_item_ids', [])) == set(prior['fit_item_ids']), 'SASRec fit catalog differs')
        evidence.update(verify_rank_checkpoint(rank_proof, prior_dir, prior))
        for path in (prior_dir / 'manifest.json', prior_dir / 'vocab.json', prior_dir / 'sequences.jsonl', ranking_path, rank_proof_path):
            evidence[str(path.resolve())] = sha256_file(path)
        for r in json_rows(ranking_path):
            require(r['sample_id'] not in ranked, 'Duplicate ranking ID')
            require(r['sample_id'] in expected_domain_ids, 'Ranking belongs to another domain/selection')
            require(set(r['top_item_indices']) <= set(prior['fit_item_ids']), 'Ranking outside actual prior fit catalog')
            ranked[r['sample_id']] = r
    require(set(ranked) == {r['sample_id'] for r in selected}, 'Ranking does not cover exactly the frozen target selection')
    balanced = inject_and_balance(selected, ranked, vocabs, selection['seed'])
    excluded, _ = read_ood_exclusions([prepared / selection['fixed_ood_gt_exclusion']['file']])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    require(tokenizer.pad_token_id is not None, 'Tokenizer has no pad token')
    out.mkdir(parents=True)
    with open_db(Path(selection['review_index']) / 'reviews.sqlite3') as db, open_db(prepared / 'metadata.sqlite3') as meta_db:
        metas = {d: {r[0]: json.loads(r[1]) for r in meta_db.execute('SELECT item_id,payload FROM metadata WHERE domain=?', (d,))} for d in DOMAINS}
        splits = {split: write_native_split(out, split, [r for r in balanced if r['split'] == split], db, metas, tokenizer,
                                            selection['min_history_count'], max_length, excluded) for split in ('train', 'validation', 'test')}
    audit = {'status': 'PASS', 'no_target_leakage': True, 'sasrec_pre_target_cutoff': True,
             'no_duplicate_candidates': True, 'gt_exactly_once': True, 'native_gold_flip_invariant': True,
             'all_native_inputs_verified': True, 'split_target_overlap': 0, 'split_user_policy': selection['split_user_policy'],
             'source_evidence_sha256': evidence, 'n_native_inputs_verified': len(balanced),
             'fixed_amazon_ood_gt_overlap': 0, 'fixed_amazon_ood_gt_exclusion': selection['fixed_ood_gt_exclusion'],
             'metadata_policy': 'Static identifying text only; full-2023 metadata snapshot is not a historical as-of snapshot.',
             'gt_injection_counts': dict(Counter(r['domain'] for r in balanced if r['gt_injected'])),
             'interpretation': 'GT-included hard-candidate reranking; not full-catalog retrieval accuracy.'}
    original_metrics = {}
    for split in ('train', 'validation', 'test'):
        for domain in DOMAINS:
            for k in range(5, 11):
                group = [r for r in balanced if (r['split'], r['domain'], r['n_options']) == (split, domain, k)]
                if group:
                    original_metrics[f'{split}/{domain}/k{k}'] = {'n': len(group),
                        'naturally_retrieved_gt': sum(r['sasrec_topk_gt_present'] for r in group),
                        'gt_injected': sum(r['gt_injected'] for r in group),
                        'original_sasrec_recall_at_k': float(np.mean([r['sasrec_original_recall_at_k'] for r in group])),
                        'original_sasrec_ndcg_at_k': float(np.mean([r['sasrec_original_ndcg_at_k'] for r in group]))}
    audit['original_sasrec_retrieval_metrics'] = original_metrics
    dump(out / 'data_audit.json', audit)
    tokenizer_files = {p.name: sha256_file(p) for p in Path(model).iterdir() if p.is_file() and ('token' in p.name or p.name in ('special_tokens_map.json', 'vocab.json', 'merges.txt'))}
    manifest = {'schema': 'amazon_sasrec_candidates_native_v1', 'created_at': datetime.now(timezone.utc).isoformat(),
                'layout': 'plain', 'max_length': max_length, 'min_history_count': selection['min_history_count'], 'seed': selection['seed'],
                'pad_token_id': tokenizer.pad_token_id, 'tokenizer_files_sha256': tokenizer_files,
                'domain_counts': splits['train']['records_by_domain'], 'splits': splits,
                'validation_policy': selection['split_user_policy'] + ' Fixed validation targets never selected from training and never used to fit SASRec.',
                'data_audit_sha256': sha256_file(out / 'data_audit.json'), 'source_evidence_sha256': evidence,
                'selection_manifest_sha256': sha256_file(prepared / 'selection_manifest.json'),
                'protocol': {'reward': 'exact item match, 0/1', 'options': '5..10, nominal; per-domain/K GT positions balanced',
                             'history': 'strictly earlier complete interactions, maximal recent contiguous suffix within 10000 native tokens',
                             'candidate_rule': 'Frozen prior SASRec Top-K, unseen fit-catalog items; missing GT replaces one seeded random candidate; all positions then randomized and balanced.'},
                'code_sha256': {str(Path(__file__).resolve()): sha256_file(__file__)}}
    dump(out / 'manifest.json', manifest)
    dump(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': sha256_file(out / 'manifest.json')})
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('--raw', default=str(DEFAULT_RAW))
    plan.add_argument('--core', type=int, choices=(0, 5), default=5)
    plan.add_argument('--metadata-raw')
    p = commands.add_parser('inspect')
    p.add_argument('--raw', default=str(DEFAULT_RAW))
    p.add_argument('--out', default=str(DEFAULT_OUT / 'inspection'))
    p.add_argument('--domain', action='append', choices=list(DOMAINS), help='CPU supply survey of available domains only; use a separate output directory.')
    p.add_argument('--core', type=int, choices=(0, 5), default=5)
    p.add_argument('--invalid-policy', choices=('reject', 'exclude'), default='reject')
    p = commands.add_parser('select')
    p.add_argument('--raw', default=str(DEFAULT_RAW))
    p.add_argument('--index', default=str(DEFAULT_OUT / 'inspection'))
    p.add_argument('--out', default=str(DEFAULT_OUT / 'prepared'))
    p.add_argument('--cutoffs', nargs=3, type=int)
    p.add_argument('--train-size', type=int, default=50000)
    p.add_argument('--validation-size', type=int, default=5000)
    p.add_argument('--test-size', type=int, default=5000)
    p.add_argument('--min-history', type=int, default=20)
    p.add_argument('--max-user-targets', type=int, default=12)
    p.add_argument('--max-heldout-targets', type=int, default=1)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--exclude-ood-selection', action='append', help='Additional explicit fixed Amazon OOD selection paths; default is existing Books/Movies long-history selections.')
    p.add_argument('--reuse-metadata-index', help='Reuse a sealed metadata.sqlite3 from the same immutable review index.')
    p.add_argument('--metadata-raw', help='Separate existing metadata archive directory; useful with 0-core review CSVs.')
    p.add_argument('--min-prior-items', type=int, default=3)
    p = commands.add_parser('survey-grid')
    p.add_argument('--index', default=str(DEFAULT_OUT / 'inspection'))
    p.add_argument('--metadata-index', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--min-history', type=int, default=10)
    p.add_argument('--max-user-targets', type=int, default=12)
    p.add_argument('--max-heldout-targets', type=int, default=1)
    p.add_argument('--min-prior-items', type=int, default=3)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--exclude-ood-selection', action='append')
    p = commands.add_parser('build')
    p.add_argument('--prepared', default=str(DEFAULT_OUT / 'prepared'))
    p.add_argument('--ranked', required=True)
    p.add_argument('--out', default=str(DEFAULT_OUT / 'native'))
    p.add_argument('--model', default=str(ROOT / 'data/models/decider_2b_v8'))
    args = parser.parse_args(argv)
    if args.command == 'plan':
        result = {'sources': sources(args.raw, args.core, args.metadata_raw), 'download': False, 'gpu_jobs_started': False,
                  'pipeline': ['inspect official CSV supply', 'select strict temporal GTs + prior prefixes + static metadata',
                               'external frozen SASRec train/rank after existing OOD finishes', 'build immutable native cache'],
                  'default_training_questions': 50000, 'validation_questions': 5000, 'test_questions': 5000,
                  'prior_fit': 'strictly before global T0; held prior last timestamp group excluded',
                  'source_documentation': f'https://amazon-reviews-2023.github.io/data_processing/{args.core}core.html'}
    elif args.command == 'inspect':
        result = inspect(args.raw, args.out, args.domain, args.core, args.invalid_policy)
    elif args.command == 'select':
        require(min(args.train_size, args.validation_size, args.test_size, args.min_history, args.max_user_targets, args.max_heldout_targets) > 0, 'All quotas and history/user limits must be positive')
        result = select(args.raw, args.index, args.out, args.cutoffs,
                        {'train': args.train_size, 'validation': args.validation_size, 'test': args.test_size},
                        args.min_history, args.max_user_targets, args.seed, args.exclude_ood_selection,
                        args.reuse_metadata_index, args.metadata_raw, args.min_prior_items, args.max_heldout_targets)
    elif args.command == 'survey-grid':
        result = survey_grid(args.index, args.metadata_index, args.out, args.min_history,
                             args.max_user_targets, args.seed, args.exclude_ood_selection, args.min_prior_items,
                             max_heldout_per_user=args.max_heldout_targets)
    else:
        result = build_cache(args.prepared, args.ranked, args.out, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
