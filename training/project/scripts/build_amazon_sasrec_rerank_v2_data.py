#!/usr/bin/env python3
"""Build immutable CPU-only fit-prefix data and the original external held-outs.

No original index, metadata, selected target, native cache, or source is modified.
Retrieval queries are written separately from ground-truth labels.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011'
PREPARED = OLD / 'prepared_0core_q35_q685_q82_h10_p3_cap2_v1'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
SCHEMA = 'amazon_sasrec_v2_data_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(path, parent):
    try:
        Path(path).relative_to(parent)
        return True
    except ValueError:
        return False


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            require(bool(line.strip()), 'Blank JSONL row: ' + str(path))
            yield json.loads(line)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def dump(path, value):
    with Path(path).open('x') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n')


def line(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def proof(path):
    path = Path(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)}


def log(event, **fields):
    print(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'event': event, **fields},
                     ensure_ascii=False, allow_nan=False), flush=True)


def physical(row):
    return (str(row['user_id']), str(row['target_item_id']), int(row['target_timestamp']))


def ro_database(path):
    return sqlite3.connect('file:' + str(Path(path).resolve()) + '?mode=ro', uri=True)


def groups(connection, domain, cutoff):
    query = ('SELECT user_id,item_id,rating,timestamp,source_id FROM events '
             'WHERE domain=? AND timestamp<? ORDER BY user_id,timestamp,item_id')
    for user, grouped in itertools.groupby(connection.execute(query, (domain, cutoff)), lambda row: str(row[0])):
        yield user, list(grouped)


def fit_prefix(events, excluded, heldout, min_interactions=2):
    kept = [event for event in events if (str(event[0]), str(event[1]), int(event[3])) not in excluded
            and (str(event[0]), str(event[1]), int(event[3])) not in heldout]
    if len(kept) < min_interactions or len({int(event[3]) for event in kept}) < 2:
        return []
    require(all(kept[i][3] <= kept[i + 1][3] for i in range(len(kept) - 1)), 'Unordered fit prefix')
    return kept


def bind_inputs(prepared, native):
    """Verify actual source bytes once and bind original selected/native GTs."""
    prepared, native = Path(prepared).resolve(), Path(native).resolve()
    selection = read(prepared / 'selection_manifest.json')
    require(selection.get('status') == 'PASS' and selection.get('schema') == 'amazon_sasrec_selection_v1',
            'Expected the original sealed selection')
    require(selection['files']['targets'] == proof(prepared / 'targets.jsonl'), 'Original targets changed')
    manifest = read(native / 'manifest.json')
    marker = read(native / 'COMPLETE')
    require(marker.get('status') == 'PASS' and marker.get('manifest_sha256') == digest(native / 'manifest.json'),
            'Original native completion changed')
    require(manifest.get('selection_manifest_sha256') == digest(prepared / 'selection_manifest.json'),
            'Native and original selection identities differ')
    require(manifest.get('data_audit_sha256') == digest(native / 'data_audit.json'), 'Native data audit changed')
    evidence = dict(selection['source_evidence_sha256'])
    for path in (prepared / 'selection_manifest.json', prepared / 'targets.jsonl',
                 native / 'manifest.json', native / 'COMPLETE', native / 'data_audit.json'):
        evidence[str(path)] = digest(path)
    selected = {'validation': [], 'test': []}
    all_source_ids, all_physical = set(), set()
    for row in rows(prepared / 'targets.jsonl'):
        require(row['domain'] in DOMAINS and row['split'] in ('train', 'validation', 'test'), 'Unknown selected contract')
        require(row['sample_id'] == row['target_source_id'] and row['sample_id'] not in all_source_ids,
                'Original target source duplicated/mismatched')
        require(physical(row) not in all_physical, 'Original physical GT duplicated across domains/splits')
        all_source_ids.add(row['sample_id']); all_physical.add(physical(row))
        if row['split'] in selected:
            selected[row['split']].append(row)
    native_rows = {}
    for split, targets in selected.items():
        info = manifest['splits'][split]
        path = native / info['rows_file']
        require(digest(path) == info['rows_sha256'], 'Original held-out native rows changed: ' + split)
        evidence[str(path)] = info['rows_sha256']
        # Bind the actual frozen input/option/label bytes, without importing CUDA code.
        for data_file in info['files'].values():
            source = native / data_file['file']
            require(source.stat().st_size == data_file['bytes'], 'Native held-out file size changed')
            require(str(source) not in evidence or evidence[str(source)] == data_file['sha256'], 'Native source SHA conflict')
            evidence[str(source)] = data_file['sha256']
        records = list(rows(path))
        expected = {target['sample_id']: target for target in targets}
        require(len(records) == info['n_questions'] == len(targets) == 5000,
                'External split must preserve all original 5000 targets')
        require({row['sample_id'] for row in records} == set(expected), 'Native external targets differ from selection')
        for row in records:
            target = expected[row['sample_id']]
            require(all(row[key] == target[key] for key in
                        ('domain', 'user_id', 'target_item_id', 'target_timestamp', 'target_source_id', 'split')),
                    'Native physical GT differs from selected source')
            require(row['candidate_item_ids'][row['correct_index']] == row['target_item_id'], 'Native GT option mismatch')
            native_rows[row['sample_id']] = row
        # Freeze question ordering to the original native evaluation ordering.
        selected[split] = [expected[row['sample_id']] for row in records]
    exclusion_path = prepared / selection['fixed_ood_gt_exclusion']['file']
    evidence[str(exclusion_path)] = digest(exclusion_path)
    excluded = {physical(row) for row in rows(exclusion_path)}
    require(len(excluded) == selection['fixed_ood_gt_exclusion']['n_unique_review_events'], 'Fixed OOD exclusion count changed')
    require(not excluded & {physical(row) for targets in selected.values() for row in targets},
            'External target overlaps fixed Books/Movies OOD GT')
    for number, (path, expected) in enumerate(sorted(evidence.items()), 1):
        require(Path(path).is_file() and digest(path) == expected, 'Frozen source changed: ' + path)
        if number % 10 == 0 or number == len(evidence):
            log('input_hash_progress', verified=number, total=len(evidence))
    return selection, manifest, selected, native_rows, excluded, evidence


def history_for(connection, domain, target, excluded):
    data = list(connection.execute(
        'SELECT user_id,item_id,rating,timestamp,source_id FROM events '
        'WHERE domain=? AND user_id=? AND timestamp<? ORDER BY timestamp,item_id',
        (domain, target['user_id'], target['target_timestamp'])))
    return [event for event in data if (str(event[0]), str(event[1]), int(event[3])) not in excluded]


def write_domain(out, domain, cutoff, selected, native_rows, excluded, evidence,
                 database, metadata, min_interactions, selection, prepared, native):
    directory = out / domain
    directory.mkdir(exist_ok=False)
    heldout = {physical(row) for targets in selected.values() for row in targets}
    item_counts = Counter(); length_counts = Counter()
    train_users = train_events = strict_pairs = tied_pairs = encoded_pairs = 0
    max_timestamp = None
    excluded_fit_events = heldout_fit_events = skipped_users = skipped_events = 0
    with ro_database(database) as connection:
        for user, events in groups(connection, domain, cutoff):
            excluded_fit_events += sum((str(event[0]), str(event[1]), int(event[3])) in excluded for event in events)
            heldout_fit_events += sum((str(event[0]), str(event[1]), int(event[3])) in heldout for event in events)
            kept = fit_prefix(events, excluded, heldout, min_interactions)
            if not kept:
                skipped_users += 1; skipped_events += len(events)
                continue
            train_users += 1; train_events += len(kept); length_counts[len(kept)] += 1
            item_counts.update(str(event[1]) for event in kept)
            max_timestamp = max(max_timestamp or kept[-1][3], kept[-1][3])
            strict_pairs += sum(kept[i][3] < kept[i + 1][3] for i in range(len(kept) - 1))
            tied_pairs += sum(kept[i][3] == kept[i + 1][3] for i in range(len(kept) - 1))
            start = max(0, len(kept) - 1 - 200)
            encoded_pairs += sum(kept[i][3] < kept[i + 1][3] for i in range(start, len(kept) - 1))
        require(train_users > 0 and strict_pairs > 0 and max_timestamp < cutoff, 'Insufficient or future fit events')
        require(heldout_fit_events == 0, 'External target appeared before model cutoff')
        catalog = sorted(item_counts)
        mapping = {item: i + 1 for i, item in enumerate(catalog)}
        vocab = {'items': [None] + catalog, 'item_to_index': mapping}
        dump(directory / 'vocab.json', vocab)
        dump(directory / 'popularity.json', {'item_counts': [0] + [item_counts[item] for item in catalog],
            'policy': 'Frequency of actual fit-prefix events only; descending frequency, ascending item index for ties.'})
        log('fit_domain_supply', domain=domain, train_users=train_users, train_events=train_events,
            item_count=len(catalog), mean_fit_length=train_events / train_users,
            strict_next_item_queries=strict_pairs, recent200_valid_queries=encoded_pairs)
        with (directory / 'train_sequences.jsonl').open('x') as handle:
            written_users = written_events = 0
            for user, events in groups(connection, domain, cutoff):
                kept = fit_prefix(events, excluded, heldout, min_interactions)
                if not kept:
                    continue
                require(all(event[3] < cutoff for event in kept), 'Future event would enter fitting')
                line(handle, {'user_id': user, 'items': [mapping[str(event[1])] for event in kept],
                     'timestamps': [int(event[3]) for event in kept], 'source_ids': [event[4] for event in kept]})
                written_users += 1; written_events += len(kept)
            require((written_users, written_events) == (train_users, train_events), 'Two-pass fit source counts changed')
        statistics = {}
        for split in ('validation', 'test'):
            targets = [row for row in selected[split] if row['domain'] == domain]
            full_history_counts = []; known_counts = []
            cold = empty = fit_known_history = missing_metadata = 0
            visible_after_model_cutoff = same_timestamp_excluded = 0
            with (directory / (split + '.jsonl')).open('x') as labels, \
                 (directory / ('raw_' + split + '.jsonl')).open('x') as raw, \
                 (directory / ('queries_' + split + '.jsonl')).open('x') as queries:
                for target in targets:
                    require(target['target_timestamp'] >= cutoff, 'Held-out target is before model cutoff')
                    gt = list(connection.execute(
                        'SELECT rating,timestamp,source_id FROM events WHERE domain=? AND user_id=? AND item_id=?',
                        (domain, target['user_id'], target['target_item_id'])))
                    require(len(gt) == 1 and gt[0][1] == target['target_timestamp'] and gt[0][2] == target['target_source_id'],
                            'Held-out GT no longer matches raw source index')
                    history = history_for(connection, domain, target, excluded)
                    old = native_rows[target['sample_id']]
                    require(len(history) == target['history_available_count'], 'Complete held-out history changed from selection')
                    require(all(event[3] < target['target_timestamp'] for event in history), 'Target/future event in history')
                    require(target['target_item_id'] not in {event[1] for event in history}, 'Repeated held-out target item')
                    kept_count = old['history_kept_count']
                    require(kept_count > 0 and [event[4] for event in history[-kept_count:]] == old['history_source_ids']
                            and [event[3] for event in history[-kept_count:]] == old['history_timestamps']
                            and [event[1] for event in history[-kept_count:]] == old['history_item_ids'],
                            'Reconstructed complete history differs from the original native visible suffix')
                    known = [mapping[event[1]] for event in history if event[1] in mapping]
                    target_index = mapping.get(target['target_item_id'])
                    cold += target_index is None; empty += not known
                    full_history_counts.append(len(history)); known_counts.append(len(known))
                    visible_after_model_cutoff += sum(event[3] >= cutoff for event in history)
                    same_timestamp_excluded += int(connection.execute(
                        'SELECT COUNT(*) FROM events WHERE domain=? AND user_id=? AND timestamp=? AND item_id!=?',
                        (domain, target['user_id'], target['target_timestamp'], target['target_item_id'])).fetchone()[0])
                    query = {'sample_id': target['sample_id'], 'domain': domain, 'user_id': target['user_id'],
                             'history': known, 'history_item_ids': [event[1] for event in history]}
                    require(not {'target', 'target_item_id', 'raw_target_item_id', 'target_source_id'} & set(query),
                            'Ground truth entered retrieval query')
                    line(queries, query)
                    label = {key: target[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_timestamp')}
                    label.update(history=known, target=target_index, raw_target_item_id=target['target_item_id'],
                                 raw_target_source_id=target['target_source_id'])
                    line(labels, label)
                    context = {key: target[key] for key in
                               ('sample_id', 'domain', 'user_id', 'split', 'target_item_id', 'target_source_id', 'target_timestamp')}
                    context.update(target_rating=gt[0][0], history_item_ids=[event[1] for event in history],
                        history_timestamps=[event[3] for event in history], history_ratings=[event[2] for event in history],
                        history_source_ids=[event[4] for event in history], history_available_count=len(history),
                        history_known_count=len(known), history_known_fraction=len(known) / len(history) if history else 0.,
                        history_encoded_count_200=min(200, len(known)),
                        old_native_row_index=old['index'], old_native_student_input_sha256=old['student_input_sha256'],
                        old_native_visible_history_count=kept_count)
                    line(raw, context)
            statistics[split] = {'n_queries': len(targets), 'n_cold_target': cold, 'n_empty_known_history': empty,
                'all_queries_preserved': True, 'gt_injection': False, 'full_history_min': min(full_history_counts),
                'full_history_max': max(full_history_counts), 'full_history_mean': sum(full_history_counts) / len(targets),
                'known_history_mean': sum(known_counts) / len(targets),
                'known_event_coverage': sum(known_counts) / sum(full_history_counts),
                'encoded200_event_coverage': sum(min(200, count) for count in known_counts) / sum(full_history_counts),
                'known_history_after_model_cutoff_allowed_in_inference_only': visible_after_model_cutoff,
                'same_target_timestamp_events_excluded_from_history': same_timestamp_excluded}
            log('heldout_domain_complete', domain=domain, split=split, **statistics[split])
    with ro_database(metadata) as metadata_connection:
        metadata_items = sum(item in mapping for (item,) in metadata_connection.execute(
            'SELECT item_id FROM metadata WHERE domain=?', (domain,)))
    file_names = ('vocab.json', 'popularity.json', 'train_sequences.jsonl', 'validation.jsonl', 'test.jsonl',
                  'raw_validation.jsonl', 'raw_test.jsonl', 'queries_validation.jsonl', 'queries_test.jsonl')
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'version': 2, 'domain': domain, 'cutoff': cutoff,
        'item_count': len(catalog), 'train_item_ids': list(range(1, len(catalog) + 1)),
        'counts': {'train_users': train_users, 'train_events': train_events,
                   'validation': statistics['validation']['n_queries'], 'test': statistics['test']['n_queries']},
        'files': {name: proof(directory / name) for name in file_names},
        'source_evidence_sha256': evidence, 'source_builder_sha256': {str(Path(__file__).resolve()): digest(__file__)},
        'metadata_source': {'path': str(Path(metadata).resolve()), 'sha256': digest(metadata),
            'fields': ['title', 'categories', 'attributes', 'features', 'description'],
            'policy': 'Existing static identifying safe metadata only; snapshot is not an historical as-of snapshot.',
            'fit_catalog_items_with_metadata': metadata_items, 'fit_catalog_items_without_metadata': len(catalog) - metadata_items},
        'original_target_identity': {'prepared': str(prepared), 'native': str(native),
            'selection_manifest_sha256': digest(prepared / 'selection_manifest.json'),
            'targets_sha256': digest(prepared / 'targets.jsonl'), 'native_manifest_sha256': digest(native / 'manifest.json'),
            'native_complete_sha256': digest(native / 'COMPLETE'),
            'validation_rows_sha256': digest(native / selection['_native_rows_files']['validation']),
            'test_rows_sha256': digest(native / selection['_native_rows_files']['test'])},
        'audit': {'max_train_timestamp': max_timestamp, 'max_train_timestamp_strictly_before_cutoff': True,
            'train_heldout_physical_gt_overlap': heldout_fit_events, 'validation_test_physical_gt_overlap': 0,
            'validation_test_source_gt_overlap': 0, 'fixed_ood_gt_excluded': len(excluded),
            'fixed_ood_gt_fit_events_removed': excluded_fit_events, 'all_heldout_physical_gt_verified_in_original_db': True,
            'all_heldout_histories_strictly_before_target': True, 'all_old_native_visible_suffixes_match_complete_history': True,
            'retrieval_queries_contain_no_gt_fields': True, 'no_gt_injection': True,
            'user_training_min_interactions': min_interactions, 'user_training_min_distinct_timestamps': 2,
            'internal_holdout': False, 'fit_uses_all_eligible_interactions_strictly_before_T1': True,
            'catalog': 'Only items occurring in eligible actual fit prefixes; held-out labels never define vocabulary.',
            'skipped_short_or_single_timestamp_users': skipped_users, 'events_for_skipped_users': skipped_events,
            'training_mean_full_prefix_length': train_events / train_users,
            'training_prefix_length_counts': {str(key): value for key, value in sorted(length_counts.items())},
            'strict_next_item_queries_full_prefix': strict_pairs, 'same_time_query_pairs_masked': tied_pairs,
            'strict_next_item_queries_recent200': encoded_pairs, 'heldout': statistics},
        'evaluation_policy': 'Original fixed 5000 validation targets select SASRec; test only final comparison. '
            'Domain full denominators include cold target and empty-known-history queries; cold targets are misses; '
            'empty histories use fit-event-frequency fallback. No target injection or GT-based candidate selection.'}
    dump(directory / 'manifest.json', manifest)
    dump(directory / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(directory / 'manifest.json'),
        'files_sha256': {name: info['sha256'] for name, info in manifest['files'].items()}})
    return manifest


def build(prepared=PREPARED, native=OLD / 'native', out=ROOT / 'data/processed/amazon_sasrec_rerank_v2_20261013',
          min_interactions=2):
    prepared, native, out = (Path(path).resolve() for path in (prepared, native, out))
    require(min_interactions in (2, 3), 'Only two or three minimum fit interactions are supported')
    require(not out.exists(), 'New dataset output already exists; never overwrite')
    require(not inside(out, prepared) and not inside(prepared, out)
            and not inside(out, native) and not inside(native, out), 'Output overlaps frozen input')
    selection, native_manifest, selected, native_rows, excluded, evidence = bind_inputs(prepared, native)
    selection['_native_rows_files'] = {split: native_manifest['splits'][split]['rows_file'] for split in selected}
    cutoff = selection['cutoffs']['T1']
    database = Path(selection['review_index']) / 'reviews.sqlite3'
    metadata = prepared / 'metadata.sqlite3'
    require(str(database.resolve()) in evidence and str(metadata.resolve()) in evidence, 'Index/metadata lack source seal')
    out.mkdir(exist_ok=False)
    log('build_start', out=str(out), cutoff=cutoff, min_interactions=min_interactions)
    manifests = {}
    for domain in DOMAINS:
        manifests[domain] = write_domain(out, domain, cutoff, selected, native_rows, excluded, evidence,
                                        database, metadata, min_interactions, selection, prepared, native)
    overall = {'schema': 'amazon_sasrec_v2_collection_v1', 'status': 'PASS', 'cutoff': cutoff,
        'domains': {domain: {'directory': domain, 'manifest_sha256': digest(out / domain / 'manifest.json'),
                            'complete_sha256': digest(out / domain / 'COMPLETE'),
                            'counts': manifest['counts'], 'item_count': manifest['item_count']}
                    for domain, manifest in manifests.items()},
        'counts': {split: sum(manifest['counts'][split] for manifest in manifests.values())
                   for split in ('train_users', 'train_events', 'validation', 'test')},
        'source_evidence_sha256': evidence, 'source_builder_sha256': {str(Path(__file__).resolve()): digest(__file__)},
        'selection_preserved': True, 'all_original_validation_test_targets_preserved': True,
        'split_target_overlap': 0, 'gt_injection': False,
        'candidate_k_policy': 'Not set by data construction; same frozen queries support every natural Top-K.',
        'heldout_source_ids_sha256': {split: hashlib.sha256(json.dumps([target['sample_id'] for target in selected[split]],
            separators=(',', ':')).encode()).hexdigest() for split in selected}}
    require(overall['counts']['validation'] == overall['counts']['test'] == 5000, 'Global held-out size changed')
    dump(out / 'manifest.json', overall)
    dump(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json'),
        'domain_manifests_sha256': {domain: record['manifest_sha256'] for domain, record in overall['domains'].items()}})
    log('build_complete', out=str(out), **overall['counts'],
        total_bytes=sum(path.stat().st_size for path in out.rglob('*') if path.is_file()))
    return overall


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--native', type=Path, default=OLD / 'native')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/amazon_sasrec_rerank_v2_20261013')
    parser.add_argument('--min-interactions', type=int, choices=(2, 3), default=2)
    args = parser.parse_args(argv)
    build(args.prepared, args.native, args.out, args.min_interactions)


if __name__ == '__main__':
    main()
