#!/usr/bin/env python3
"""Seal the complete fixed Amazon test window, without refitting any model.

Queries and labels are physically separate.  Output is streamed per user and
sealed in bounded chunks so that ranking and reranking can use bounded caches.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archives/l20_return_20261015/root'
OLD = ARCHIVE / 'data/processed/decider_amazon_sasrec_candidates_20261011'
PREPARED = OLD / 'prepared_0core_q35_q685_q82_h10_p3_cap2_v1'
FIT = ARCHIVE / 'data/processed/amazon_sasrec_rerank_v2_20261013'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
T2 = 1638543299183


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'Blank JSONL row: ' + str(path))
            yield json.loads(line)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def proof(path):
    path = Path(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)}


def log(event, **values):
    print(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'event': event, **values}), flush=True)


def physical(row):
    return str(row['user_id']), str(row['target_item_id']), int(row['target_timestamp'])


def ro_database(path):
    return sqlite3.connect('file:' + str(Path(path).resolve()) + '?mode=ro', uri=True)


def historical_path(value):
    path = Path(value)
    for prefix in (Path('/data2/lyq/laya_sim'), ROOT):
        if path.is_relative_to(prefix) and not path.is_relative_to(ARCHIVE):
            return ARCHIVE / path.relative_to(prefix)
    return path


def fit_identity(directory):
    directory = Path(directory).resolve()
    manifest, marker = read(directory / 'manifest.json'), read(directory / 'COMPLETE')
    require(manifest.get('schema') == 'amazon_sasrec_v2_data_v1'
            and manifest.get('status') == marker.get('status') == 'PASS'
            and marker['manifest_sha256'] == digest(directory / 'manifest.json'), 'Unsealed fit corpus')
    for name in ('vocab.json', 'popularity.json', 'train_sequences.jsonl'):
        expected = manifest['files'][name]
        require(proof(directory / name) == expected and marker['files_sha256'][name] == expected['sha256'],
                'Original fit bytes changed: ' + name)
    return {'path': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
            'complete_sha256': digest(directory / 'COMPLETE'),
            'vocab_sha256': manifest['files']['vocab.json']['sha256'],
            'popularity_sha256': manifest['files']['popularity.json']['sha256'],
            'files_sha256': {name: value['sha256'] for name, value in manifest['files'].items()}}


def window_counts(database, domains, cutoff):
    with ro_database(database) as db:
        result = {domain: {'events': 0, 'users': 0} for domain in domains}
        for domain, count, users, earliest, latest in db.execute(
                'SELECT domain,COUNT(*),COUNT(DISTINCT user_id),MIN(timestamp),MAX(timestamp) '
                'FROM events WHERE timestamp>=? GROUP BY domain', (cutoff,)):
            if domain in result:
                result[domain] = {'events': count, 'users': users, 'minimum_timestamp': earliest,
                                  'maximum_timestamp': latest}
    return result


def iter_users(db, domain, cutoff):
    # The indexed outer scan keeps only one user's complete history in memory.
    query = ('SELECT user_id,item_id,rating,timestamp,source_id FROM events '
             'WHERE domain=? AND user_id IN (SELECT user_id FROM events '
             'WHERE domain=? AND timestamp>=?) ORDER BY user_id,timestamp,item_id')
    for user, grouped in itertools.groupby(db.execute(query, (domain, domain, cutoff)), lambda row: row[0]):
        yield str(user), list(grouped)


def target_records(events, mapping, old_fit_items, excluded, cutoff, min_history=10):
    """Strict timestamp histories; neither cold targets nor empty history vanish."""
    events = [row for row in events if (str(row[0]), str(row[1]), int(row[3])) not in excluded]
    stamps = [int(row[3]) for row in events]
    require(stamps == sorted(stamps), 'Input user events not ordered')
    for position, event in enumerate(events):
        if event[3] < cutoff:
            continue
        stop = bisect_left(stamps, event[3])
        history = events[:stop]
        item_ids = [str(row[1]) for row in history]
        known = [mapping[item] for item in item_ids if item in mapping]
        old_known = {item for item in item_ids if item in old_fit_items}
        original = (len(history) >= min_history and event[1] in old_fit_items
                    and event[1] not in item_ids and bool(old_known)
                    and len(old_fit_items) - len(old_known) >= 10)
        yield event, history, known, original, len([t for t in stamps if t == event[3]]) - 1


class ChunkWriter:
    names = ('queries_test.jsonl', 'test.jsonl', 'raw_test.jsonl', 'labels.jsonl')

    def __init__(self, domain_dir, domain, identity, chunk_size):
        self.directory = Path(domain_dir)
        self.domain, self.identity, self.chunk_size = domain, identity, chunk_size
        self.chunks, self.handles, self.count, self.start = [], {}, 0, 0
        (self.directory / 'chunks').mkdir(parents=True)

    def write(self, query, label, raw, compact):
        if not self.handles:
            self.chunk_dir = self.directory / 'chunks' / ('chunk_%06d' % len(self.chunks))
            self.chunk_dir.mkdir()
            self.handles = {name: (self.chunk_dir / name).open('x') for name in self.names}
        for name, value in zip(self.names, (query, label, raw, compact)):
            line(self.handles[name], value)
        self.count += 1
        if self.count == self.chunk_size:
            self.close()

    def close(self):
        if not self.handles:
            return
        for stream in self.handles.values():
            stream.close()
        files = {name: proof(self.chunk_dir / name) for name in self.names}
        manifest = {'schema': 'amazon_full_test_chunk_v1', 'status': 'PASS', 'domain': self.domain,
                    'chunk_id': len(self.chunks), 'start_index': self.start, 'n_questions': self.count,
                    'files': files, 'fit_identity': self.identity,
                    'retrieval_queries_contain_no_gt_fields': True, 'gt_injection': False}
        dump(self.chunk_dir / 'manifest.json', manifest)
        dump(self.chunk_dir / 'COMPLETE', {'status': 'PASS',
             'manifest_sha256': digest(self.chunk_dir / 'manifest.json'),
             'files_sha256': {name: spec['sha256'] for name, spec in files.items()}})
        record = {'directory': str(self.chunk_dir.resolve()), 'chunk_id': len(self.chunks),
                  'start_index': self.start, 'n_questions': self.count,
                  'manifest_sha256': digest(self.chunk_dir / 'manifest.json'),
                  'complete_sha256': digest(self.chunk_dir / 'COMPLETE')}
        self.chunks.append(record)
        log('chunk_complete', domain=self.domain, **record)
        self.start += self.count
        self.count, self.handles = 0, {}


def build_core(database, prepared, fit_dirs, out, selection, *, chunk_size=5000,
               eligibility='all-events', domains=DOMAINS, source_evidence=None):
    """Fixture-friendly streaming builder; production entry binds all source bytes."""
    out, prepared = Path(out), Path(prepared)
    require(not out.exists(), 'New output already exists; never overwrite')
    require(eligibility in ('original', 'all-events') and chunk_size > 0, 'Invalid eligibility/chunk size')
    cutoff = selection['cutoffs']['T2']
    excluded = {physical(row) for row in rows(prepared / selection['fixed_ood_gt_exclusion']['file'])}
    blocked, old_test = set(), {}
    for target in rows(prepared / 'targets.jsonl'):
        if target['split'] in ('train', 'validation'):
            blocked.add(physical(target))
        elif target['split'] == 'test':
            old_test[target['sample_id']] = target['domain']
    out.mkdir(parents=True)
    dump(out / 'window_counts.json', window_counts(database, domains, cutoff))
    registry = sqlite3.connect(out / 'physical_target_registry.sqlite3')
    registry.execute('PRAGMA journal_mode=DELETE')
    registry.execute('CREATE TABLE targets(user_id TEXT,item_id TEXT,timestamp INTEGER,domain TEXT,source_id TEXT UNIQUE,'
                     'PRIMARY KEY(user_id,item_id,timestamp)) WITHOUT ROWID')
    domain_records, all_seen_old = {}, set()
    with ro_database(database) as db:
        for domain in domains:
            identity = fit_identity(fit_dirs[domain])
            vocab = read(Path(fit_dirs[domain]) / 'vocab.json')
            mapping = vocab['item_to_index']
            prior_dir = prepared / 'sasrec_input' / domain
            prior, old_vocab = read(prior_dir / 'manifest.json'), read(prior_dir / 'vocab.json')
            old_fit_items = {old_vocab['items'][index] for index in prior['fit_item_ids']}
            writer = ChunkWriter(out / domain, domain, identity, chunk_size)
            stats, unique_users = Counter(), 0
            old_ids = set()
            for user, events in iter_users(db, domain, cutoff):
                user_written = False
                stats['window_events_before_exclusions'] += sum(event[3] >= cutoff for event in events)
                stats['fixed_ood_window_events_excluded'] += sum(
                    event[3] >= cutoff and (str(event[0]), str(event[1]), int(event[3])) in excluded for event in events)
                for event, history, known, original, tied in target_records(
                        events, mapping, old_fit_items, excluded, cutoff, selection['min_history_count']):
                    stats['original_eligibility_before_global_dedup'] += original
                    if eligibility == 'original' and not original:
                        stats['original_eligibility_excluded'] += 1
                        continue
                    key = str(user), str(event[1]), int(event[3])
                    if key in blocked:
                        stats['fixed_train_validation_physical_gt_excluded'] += 1
                        continue
                    cursor = registry.execute('INSERT OR IGNORE INTO targets VALUES(?,?,?,?,?)',
                                              (*key, domain, str(event[4])))
                    if cursor.rowcount != 1:
                        previous = registry.execute('SELECT domain,source_id FROM targets '
                                                    'WHERE user_id=? AND item_id=? AND timestamp=?', key).fetchone()
                        require(previous is not None, 'Source ID collision across different physical events')
                        stats['cross_domain_physical_target_duplicate_excluded'] += 1
                        continue
                    index, sample = stats['n_questions'], str(event[4])
                    target_index = mapping.get(str(event[1]))
                    item_ids = [str(row[1]) for row in history]
                    repeat = str(event[1]) in item_ids
                    query = {'sample_id': sample, 'domain': domain, 'user_id': user,
                             'history': known, 'history_item_ids': item_ids}
                    compact = {'index': index, 'sample_id': sample, 'domain': domain, 'user_id': user,
                               'split': 'test', 'target_item_id': str(event[1]), 'target_source_id': sample,
                               'target_timestamp': int(event[3]), 'target_known': target_index is not None,
                               'target_index': target_index, 'is_repeat_target': repeat,
                               'history_available_count': len(history), 'history_known_count': len(known),
                               'history_empty': not history, 'history_known_empty': not known,
                               'original_eligibility': original, 'old_5000_subset': sample in old_test}
                    label = {'sample_id': sample, 'domain': domain, 'user_id': user, 'split': 'test',
                             'target_timestamp': int(event[3]), 'history': known, 'target': target_index,
                             'raw_target_item_id': str(event[1]), 'raw_target_source_id': sample}
                    raw = {'sample_id': sample, 'domain': domain, 'user_id': user, 'split': 'test',
                           'target_item_id': str(event[1]), 'target_source_id': sample,
                           'target_timestamp': int(event[3]), 'target_rating': event[2],
                           'history_item_ids': item_ids, 'history_timestamps': [int(row[3]) for row in history],
                           'history_ratings': [row[2] for row in history],
                           'history_source_ids': [str(row[4]) for row in history],
                           'history_available_count': len(history), 'history_known_count': len(known),
                           'history_known_fraction': len(known) / len(history) if history else 0.,
                           'history_encoded_count_200': min(200, len(known))}
                    require(all(timestamp < event[3] for timestamp in raw['history_timestamps']), 'Future history leaked')
                    writer.write(query, label, raw, compact)
                    stats['n_questions'] += 1
                    stats['n_cold_target'] += target_index is None
                    stats['n_empty_history'] += not history
                    stats['n_empty_known_history'] += not known
                    stats['n_repeat_target'] += repeat
                    stats['full_history_events'] += len(history)
                    stats['known_history_events'] += len(known)
                    stats['same_target_timestamp_events_excluded_from_history'] += tied
                    if sample in old_test:
                        require(old_test[sample] == domain, 'Original test source moved domain')
                        old_ids.add(sample)
                    user_written = True
                    if stats['n_questions'] % chunk_size == 0:
                        registry.commit()
                unique_users += user_written
            writer.close()
            registry.commit()
            stats['n_users'] = unique_users
            stats['old_5000_subset_covered'] = len(old_ids)
            all_seen_old.update(old_ids)
            expected_original = selection.get('eligible_supply', {}).get('test/' + domain)
            if expected_original is not None:
                require(stats['original_eligibility_before_global_dedup'] == expected_original,
                        'Original eligibility no longer reproduces frozen selection: ' + domain)
            manifest = {'schema': 'amazon_full_test_domain_v1', 'status': 'PASS', 'domain': domain,
                        'n_questions': stats['n_questions'], 'original_fit_identity': identity,
                        'cutoff_T2': cutoff, 'eligibility': eligibility, 'chunk_size': chunk_size,
                        'chunks': writer.chunks, 'counts': dict(stats),
                        'all_queries_preserved': True, 'all_eligible_window_events_preserved': True,
                        'retrieval_queries_contain_no_gt_fields': True, 'gt_injection': False,
                        'original_test_source_ids_expected': sum(value == domain for value in old_test.values()),
                        'source_evidence_sha256': source_evidence or {},
                        'selection_policy': 'Every timestamp>=fixed T2 event, excluding fixed external OOD GT, '
                            'fixed train/validation physical GT, and cross-domain duplicate physical GT; '
                            'domain order industrial,games,office; strict past only. No quota/user cap/model-score filter.',
                        'source_builder_sha256': {str(Path(__file__).resolve()): digest(__file__)}}
            require(stats['n_questions'] == sum(chunk['n_questions'] for chunk in writer.chunks), 'Chunk coverage changed')
            require(stats['old_5000_subset_covered'] == manifest['original_test_source_ids_expected'],
                    'Original 5000 test subset not covered: ' + domain)
            dump(out / domain / 'manifest.json', manifest)
            dump(out / domain / 'COMPLETE', {'status': 'PASS',
                 'manifest_sha256': digest(out / domain / 'manifest.json'),
                 'chunk_complete_sha256': {str(chunk['chunk_id']): chunk['complete_sha256'] for chunk in writer.chunks}})
            domain_records[domain] = {'directory': str((out / domain).resolve()),
                                     'manifest_sha256': digest(out / domain / 'manifest.json'),
                                     'complete_sha256': digest(out / domain / 'COMPLETE'),
                                     'n_questions': stats['n_questions'], 'counts': dict(stats)}
            log('domain_complete', domain=domain, **dict(stats))
    registry.close()
    require(all_seen_old == set(old_test), 'Not every old selected test target is in full test')
    manifest = {'schema': 'amazon_full_test_collection_v1', 'status': 'PASS', 'cutoff_T2': cutoff,
                'eligibility': eligibility, 'domains': domain_records,
                'n_questions': sum(record['n_questions'] for record in domain_records.values()),
                'window_counts': read(out / 'window_counts.json'), 'old_5000_subset_covered': len(all_seen_old),
                'old_5000_subset_expected': len(old_test), 'unchanged_fit_and_validation': True,
                'no_target_catalog_or_history_filter': eligibility == 'all-events', 'gt_injection': False,
                'source_evidence_sha256': source_evidence or {},
                'physical_registry': proof(out / 'physical_target_registry.sqlite3'),
                'source_builder_sha256': {str(Path(__file__).resolve()): digest(__file__)}}
    dump(out / 'manifest.json', manifest)
    dump(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json'),
         'domain_complete_sha256': {domain: record['complete_sha256'] for domain, record in domain_records.items()}})
    log('build_complete', n_questions=manifest['n_questions'], out=str(out))
    return manifest


def build(args):
    prepared, fit, out = args.prepared.resolve(), args.fit.resolve(), args.out.resolve()
    selection = read(prepared / 'selection_manifest.json')
    require(selection.get('schema') == 'amazon_sasrec_selection_v1' and selection['status'] == 'PASS',
            'Expected frozen original selection')
    require(selection['cutoffs']['T2'] == T2, 'Test boundary must remain unchanged')
    database = historical_path(Path(selection['review_index']) / 'reviews.sqlite3').resolve()
    if args.counts_only:
        value = window_counts(database, DOMAINS, T2)
        print(json.dumps(value, indent=2), flush=True)
        return value
    require(out != fit and not out.is_relative_to(fit) and not fit.is_relative_to(out), 'Output overlaps original fit')
    needed = (database, prepared / 'metadata.sqlite3', prepared / 'targets.jsonl',
              prepared / selection['fixed_ood_gt_exclusion']['file'])
    evidence = {str(prepared / 'selection_manifest.json'): digest(prepared / 'selection_manifest.json')}
    source_map = {str(historical_path(path).resolve()): expected
                  for path, expected in selection['source_evidence_sha256'].items()}
    source_map[str(prepared / 'targets.jsonl')] = selection['files']['targets']['sha256']
    for path in needed:
        actual = digest(path)
        require(source_map.get(str(path)) == actual, 'Frozen source hash mismatch: ' + str(path))
        evidence[str(path)] = actual
        log('source_verified', path=str(path), sha256=actual)
    for domain in DOMAINS:
        prior_dir = prepared / 'sasrec_input' / domain
        prior = read(prior_dir / 'manifest.json')
        require(digest(prior_dir / 'manifest.json') == selection['priors'][domain]['manifest_sha256'], 'Old prior changed')
        require(proof(prior_dir / 'vocab.json') == prior['files']['vocab'], 'Old T0 vocabulary changed')
        evidence[str(prior_dir / 'manifest.json')] = digest(prior_dir / 'manifest.json')
        evidence[str(prior_dir / 'vocab.json')] = digest(prior_dir / 'vocab.json')
    return build_core(database, prepared, {domain: fit / domain for domain in DOMAINS}, out, selection,
                      chunk_size=args.chunk_size, eligibility=args.eligibility, source_evidence=evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--fit', type=Path, default=FIT)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/amazon_full_test_20261015')
    parser.add_argument('--chunk-size', type=int, default=5000)
    parser.add_argument('--eligibility', choices=('original', 'all-events'), default='all-events')
    parser.add_argument('--counts-only', action='store_true')
    return build(parser.parse_args(argv))


if __name__ == '__main__':
    main()
