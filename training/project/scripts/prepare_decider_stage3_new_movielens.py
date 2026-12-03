#!/usr/bin/env python3
"""Build genuinely new MovieLens targets from the complete frozen raw event index.

CPU only. Old Stage2 train/validation/test targets are excluded, and the original
seed42 validation/test user partitions are never eligible. The output is a new
standard TokenizedQuestions cache with at least 51 actually visible past rows.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import heapq
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import prepare_decider_movielens_stage2 as old

SOURCE = ROOT / 'data/processed/decider_movielens32m_enriched_balanced100k_10k_v1'
OUT = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006/movielens'
MODEL = ROOT / 'data/models/decider_2b_v8'
WORKER = {}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def file_info(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': old.sha(path)}


def statistics(values):
    return {'min': int(min(values)), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'max': int(max(values)),
            'mean': float(np.mean(values))}


def frozen_sources():
    manifest = read(SOURCE / 'manifest.json')
    assert read(SOURCE / 'COMPLETE')['manifest_sha256'] == old.sha(SOURCE / 'manifest.json')
    scan = read(SOURCE / 'SCANNED.json')
    evidence = {str(SOURCE / name): file_info(SOURCE / name) for name in
                ('manifest.json', 'COMPLETE', 'SCANNED.json', 'user_ids.npy', 'user_offsets.npy')}
    for name, expected in (('events_by_user_time.bin', scan['event_file_sha256']),
                           ('movies.json', scan['movies_sha256'])):
        info = file_info(SOURCE / name)
        if info['sha256'] != expected:
            raise ValueError('Frozen complete raw-event index or metadata changed: ' + name)
        evidence[str(SOURCE / name)] = info
    for info in manifest['source'].values():
        actual = file_info(info['path'])
        if actual != info:
            raise ValueError('Pinned original raw source changed: ' + info['path'])
        evidence[info['path']] = actual
    excluded = set(); users = {}; counts = {}
    for split in ('train', 'validation', 'test'):
        path = SOURCE / f'{split}.selection.jsonl'
        info = file_info(path)
        if info['sha256'] != manifest['splits'][split]['selection_sha256']:
            raise ValueError('Prior target selection changed: ' + split)
        evidence[str(path)] = info
        rows = [json.loads(line) for line in path.open()]
        ids = {row['source_row'] for row in rows}
        users[split] = {row['user_id'] for row in rows}; counts[split] = len(rows)
        if len(ids) != len(rows) or excluded.intersection(ids):
            raise ValueError('Prior targets are not unique across splits')
        if any(old.user_split(uid, 42) != split for uid in users[split]):
            raise ValueError('Prior user partition is not the original seed42 split')
        excluded.update(ids)
    if any(users['train'].intersection(users[s]) for s in ('validation', 'test')):
        raise ValueError('Original train/holdout users overlap')
    return manifest, evidence, excluded, users, counts


def scan(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'CAPACITY.json').exists():
        capacity = read(args.out / 'CAPACITY.json')
        if capacity['seed'] != args.seed or capacity['pool_per_class'] != args.pool_per_class:
            raise ValueError('Existing candidate pool has different selection parameters')
        verify_scan(args.out, capacity)
        return capacity
    if any(args.out.iterdir()):
        raise FileExistsError('Unknown nonempty output; use a fresh component directory')
    manifest, evidence, excluded, users, old_counts = frozen_sources()
    events = np.memmap(SOURCE / 'events_by_user_time.bin', dtype=old.EVENT_DTYPE, mode='r')
    user_ids = np.load(SOURCE / 'user_ids.npy', mmap_mode='r')
    offsets = np.load(SOURCE / 'user_offsets.npy', mmap_mode='r')
    if len(events) != 32000204 or len(user_ids) != 200948 or int(offsets[-1]) != len(events):
        raise ValueError('Unexpected full raw source dimensions')
    prohibited = np.zeros(len(events), dtype=bool)
    prohibited[list(excluded)] = True
    import pyarrow.parquet as pq
    enriched = pq.read_table(manifest['source']['movies_enriched.parquet']['path'], columns=['movie_id', 'title']).to_pylist()
    allowed_ids = [int(row['movie_id']) for row in enriched if isinstance(row['title'], str) and row['title'].strip()]
    allowed = np.zeros(max(max(allowed_ids), int(events['movie_id'].max())) + 1, dtype=bool)
    allowed[allowed_ids] = True
    capacity = np.zeros(10, dtype=np.int64); user_capacity = np.zeros(10, dtype=np.int64)
    heaps = [[] for _ in range(10)]; train_users = 0; holdout_users = 0
    began = time.monotonic()
    for u, uid_value in enumerate(user_ids):
        uid = int(uid_value)
        if old.user_split(uid, 42) != 'train':
            holdout_users += 1
            continue
        train_users += 1
        begin, end = map(int, offsets[u:u + 2]); rows = events[begin:end]
        eligible = (old.strict_history_counts(rows) >= 51) & allowed[rows['movie_id']]
        eligible &= ~prohibited[rows['source_row']]
        counts = np.bincount(rows['label'][eligible], minlength=10)
        capacity += counts; user_capacity += counts > 0
        # Exactly one latest unused event per user/rating is offered to the pool.
        # Selection across users is a deterministic label-specific hash, never score-based.
        for label in np.flatnonzero(counts):
            pos = int(np.flatnonzero(eligible & (rows['label'] == label))[-1])
            event = rows[pos]
            priority = old.identity_hash(args.seed, 'new-movielens-hist51', int(label), uid)
            entry = (-priority, -int(event['source_row']), begin + pos, begin, end)
            heap = heaps[int(label)]
            if len(heap) < args.pool_per_class:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
        if train_users % 25000 == 0:
            print(old.dump({'stage': 'scan_new_raw_targets', 'train_users': train_users,
                            'elapsed_s': round(time.monotonic() - began, 1)}), flush=True)
    if min(user_capacity) < args.pool_per_class:
        raise ValueError('Insufficient distinct-user/rating capacity: ' + str(user_capacity.tolist()))
    candidates = []
    for label, heap in enumerate(heaps):
        for entry in sorted(heap, reverse=True):
            _, _, index, begin, end = entry; event = events[index]
            candidates.append({'id': f"movielens32m:{int(event['source_row'])}", 'split': 'train',
                'user_id': int(event['user_id']), 'event_index': index, 'source_row': int(event['source_row']),
                'movie_id': int(event['movie_id']), 'timestamp': int(event['timestamp']), 'label': label,
                'rating': old.RATING_VALUES[label], 'user_begin': begin, 'user_end': end,
                'source_history_count': int(old.strict_history_counts(events[begin:end])[index - begin]),
                'is_user_last_event': index == end - 1})
    path = args.out / 'candidate_pool.jsonl'
    path.write_text(''.join(old.dump(row) + '\n' for row in candidates))
    result = {'status': 'PASS_RAW_CAPACITY_PENDING_NATIVE', 'created_at': datetime.now(timezone.utc).isoformat(),
        'seed': args.seed, 'pool_per_class': args.pool_per_class, 'source': str(SOURCE),
        'source_events': len(events), 'source_train_partition_users': train_users,
        'excluded_all_original_holdout_partition_users': holdout_users,
        'old_target_exclusion_counts': old_counts, 'excluded_unique_old_targets': len(excluded),
        'raw_history51_unused_target_capacity_per_rating': capacity.tolist(),
        'distinct_user_rating_capacity': user_capacity.tolist(), 'candidate_pool_size': len(candidates),
        'candidate_pool_sha256': old.sha(path), 'raw_minimum_history': 51, 'actual_visible_minimum_history_required': 51,
        'selection': 'Within each original seed42 train user/rating choose latest unused raw event, then seed-based hash across users; complete enriched targets only; no model predictions.',
        'sample_unit': 'One new raw target event; users may recur for different ratings; raw target events are unique.',
        'excluded_target_policy': 'All 120000 previous Stage2 train/validation/test targets excluded; old Stage3 MovieLens targets are subsets and therefore excluded.',
        'cancelled_distillation_note': 'Cancelled mixed component token/row files were pruned; its untrained supplemental targets are not a previous training set and are not additionally excluded.',
        'source_files': evidence, 'builder_sha256': old.sha(__file__),
        'renderer_sha256': old.sha(ROOT / 'scripts/prepare_decider_movielens_stage2.py'),
        'scope': 'Full frozen raw-event index, not a subset or re-encoding of previous selected training rows'}
    write(args.out / 'CAPACITY.json', result)
    print(old.dump({'stage': 'raw_capacity_complete', 'target_counts': capacity.tolist(),
                    'distinct_user_rating_counts': user_capacity.tolist(), 'pool': len(candidates)}), flush=True)
    return result


def verify_scan(directory, capacity):
    if old.sha(directory / 'candidate_pool.jsonl') != capacity['candidate_pool_sha256']:
        raise ValueError('Frozen new candidate pool changed')
    for info in capacity['source_files'].values():
        if Path(info['path']).stat().st_size != info['bytes'] or old.sha(info['path']) != info['sha256']:
            raise ValueError('Raw/exclusion evidence changed: ' + info['path'])
    if capacity['renderer_sha256'] != old.sha(ROOT / 'scripts/prepare_decider_movielens_stage2.py'):
        raise ValueError('Frozen historical renderer changed')


def initialize_worker(tokenizer_path):
    from transformers import AutoTokenizer
    WORKER.update(events=np.memmap(SOURCE / 'events_by_user_time.bin', dtype=old.EVENT_DTYPE, mode='r'),
                  movies={int(k): v for k, v in read(SOURCE / 'movies.json').items()},
                  tokenizer=AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True))


def pack_batch(candidates):
    result = []
    for selection in candidates:
        try:
            item, record, prompt = old.render_packed(selection, **WORKER, max_length=10000, min_history=51, rich_budget=1500)
        except ValueError as error:
            if 'Fewer than 51 whole history rows fit' not in str(error):
                raise
            result.append((selection, None)); continue
        item['metadata'].update(history_count=item['metadata']['source_history_count'],
                                new_raw_target=True, old_stage2_target_reused=False)
        result.append((selection, (item, record, prompt)))
    return result


def encoded_batches(candidates, args):
    if args.workers == 1:
        initialize_worker(str(args.tokenizer))
        for start in range(0, len(candidates), 8):
            yield pack_batch(candidates[start:start + 8])
        return
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_worker, initargs=(str(args.tokenizer),)) as pool:
        pending = deque()
        for start in range(0, len(candidates), 8):
            pending.append(pool.submit(pack_batch, candidates[start:start + 8]))
            if len(pending) >= args.workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def verify_selected_against_raw(candidates, raw_path):
    """Check the new targets directly against the original CSV, not only the index."""
    import pandas as pd
    selected = {row['source_row']: row for row in candidates}
    wanted = np.asarray(sorted(selected), dtype=np.int64)
    offset = 0; checked = 0
    for chunk in pd.read_csv(raw_path, chunksize=250000):
        local = wanted[(wanted >= offset) & (wanted < offset + len(chunk))]
        for source_row, row in zip(local, chunk.iloc[local - offset].to_dict('records')):
            expected = selected[int(source_row)]
            if (int(row['userId']), int(row['movieId']), int(row['timestamp']), float(row['rating'])) != (
                    expected['user_id'], expected['movie_id'], expected['timestamp'], expected['rating']):
                raise ValueError('Selected target differs from original ratings CSV')
            checked += 1
        offset += len(chunk)
    if checked != len(candidates):
        raise ValueError('Raw selected-target coverage mismatch')
    return checked


def build(args, capacity):
    if (args.out / 'COMPLETE').exists():
        raise FileExistsError('Completed component is immutable')
    if args.count % 10 or args.count < 10 or args.count // 10 > args.pool_per_class:
        raise ValueError('Count must be divisible by ten and fit the candidate reserve')
    candidates = [json.loads(line) for line in (args.out / 'candidate_pool.jsonl').open()]
    # All candidate histories are encoded; per-class reserves replace any genuine packing rejection.
    quota = args.count // 10; counts = Counter(); rejected = Counter(); selected = []
    names = {key: f'train.{key}.npy' for key in ('token_offsets', 'lengths', 'slots', 'golds', 'nopts', 'metadata_offsets')}
    names.update(tokens='train.tokens.bin', metadata='train.metadata.jsonl')
    arrays = {key: [] for key in names if key not in ('tokens', 'metadata')}; arrays['token_offsets'] = [0]
    original_history, kept_history, target_ids, selected_users = [], [], set(), set()
    began = time.monotonic()
    with (args.out / names['tokens']).open('wb') as tokens, (args.out / names['metadata']).open('wb') as metadata, \
         (args.out / 'train.records.jsonl').open('w') as records, (args.out / 'train.prompts.jsonl').open('w') as prompts, \
         (args.out / 'train.selection.jsonl').open('w') as selections:
        for batch in encoded_batches(candidates, args):
            for selection, packed in batch:
                label = selection['label']
                if packed is None:
                    rejected[label] += 1; continue
                if counts[label] == quota:
                    continue
                item, record, prompt = packed; meta = item['metadata']
                if (selection['source_row'] in target_ids or old.user_split(meta['user_id'], 42) != 'train'
                        or meta['history_kept_count'] < 51 or len(item['ids']) > 10000
                        or meta['latest_history_timestamp'] >= meta['target_timestamp']
                        or meta['label'] != label or item['nopts'] != [10]):
                    raise ValueError('New training row violates target/history/native contract')
                target_ids.add(selection['source_row']); selected_users.add(meta['user_id'])
                ids = np.asarray(item['ids'], dtype='<u4'); tokens.write(ids.tobytes())
                arrays['token_offsets'].append(arrays['token_offsets'][-1] + len(ids))
                for key, value in (('lengths', len(ids)), ('slots', item['slots'][0]), ('golds', label),
                                   ('nopts', 10), ('metadata_offsets', metadata.tell())):
                    arrays[key].append(value)
                metadata.write((old.dump({key: item[key] for key in ('task', 'ex_id', 'metadata')}) + '\n').encode())
                records.write(old.dump(record) + '\n'); prompts.write(old.dump(prompt) + '\n')
                selections.write(old.dump(selection) + '\n'); selected.append(selection)
                counts[label] += 1; original_history.append(meta['source_history_count']); kept_history.append(meta['history_kept_count'])
            if len(selected) and len(selected) % 1000 < 8:
                print(old.dump({'stage': 'encode_new_targets', 'selected': len(selected), 'count': args.count,
                                'elapsed_s': round(time.monotonic() - began, 1)}), flush=True)
    if [counts[i] for i in range(10)] != [quota] * 10 or len(selected) != args.count:
        raise ValueError('Insufficient actual-visible-history capacity: ' + str(counts))
    for key, values in arrays.items():
        dtype = '<i2' if key == 'golds' else '<u2' if key == 'nopts' else '<u4' if key in ('lengths', 'slots') else '<u8'
        np.save(args.out / names[key], np.asarray(values, dtype=dtype))
    raw_path = read(SOURCE / 'manifest.json')['source']['ml-32m/ratings.csv']['path']
    raw_checked = verify_selected_against_raw(selected, raw_path)
    excluded = set(); holdout = set()
    for split in ('train', 'validation', 'test'):
        for line in (SOURCE / f'{split}.selection.jsonl').open():
            row = json.loads(line); excluded.add(row['source_row'])
            if split != 'train': holdout.add(row['user_id'])
    if target_ids & excluded or selected_users & holdout:
        raise ValueError('Prior target or holdout user leaked into new data')
    source_manifest = read(SOURCE / 'manifest.json')
    audit = {'status': 'PASS', 'n_questions': len(selected), 'counts_per_rating': [counts[i] for i in range(10)],
        'actual_visible_history_minimum': min(kept_history), 'full_source_history': statistics(original_history),
        'actual_visible_history': statistics(kept_history), 'sequence_length': statistics(arrays['lengths']),
        'prior_train_validation_test_target_overlap': 0, 'prior_holdout_user_overlap': 0,
        'all_selected_users_in_original_seed42_train_partition': True, 'unique_target_events': len(target_ids),
        'unique_users': len(selected_users), 'all_selected_targets_verified_against_original_raw_csv': raw_checked,
        'all_history_strictly_prior_and_target_movie_absent': True,
        'actual_packing_rejections_by_class': dict(rejected), 'raw_capacity_proof': 'CAPACITY.json',
        'old_selected_native_rows_reused': 0, 'target_ratings_rendered_in_prompt': False,
        'source_limit': 'New target examples from the full raw source; historical interactions and users can overlap prior training histories.'}
    write(args.out / 'data_audit.json', audit)
    info = {'n_questions': len(selected), 'n_records': len(selected), 'n_tokens': arrays['token_offsets'][-1],
            'records_by_domain': {'movielens': len(selected)}, 'records_by_task': {'rating': len(selected)},
            'labels': {'rating': {'valid': len(selected), 'class_counts': [quota] * 10}},
            'sequence_length': audit['sequence_length'], 'context': {'source_history': audit['full_source_history'],
                'retained_history': audit['actual_visible_history']},
            'files': {key: {'file': name, 'bytes': (args.out / name).stat().st_size, 'sha256': old.sha(args.out / name)}
                      for key, name in names.items()}}
    manifest = {'dataset': 'New unused MovieLens-32M raw targets for Stage3 continuation', 'version': args.out.name,
        'domain': 'movielens', 'rating_values': old.RATING_VALUES, 'max_length': 10000, 'minimum_history': 51,
        'actual_visible_history_minimum': min(kept_history), 'layout': 'plain', 'prompt_order': 'state_first',
        'pad_token_id': source_manifest['pad_token_id'], 'tokenizer_files_sha256': source_manifest['tokenizer_files_sha256'],
        'splits': {'train': info}, 'data_audit_sha256': old.sha(args.out / 'data_audit.json'),
        'capacity_sha256': old.sha(args.out / 'CAPACITY.json'), 'source': capacity['source_files'],
        'selection': capacity['selection'], 'source_user_partition_seed': 42,
        'context_policy': source_manifest['truncation'], 'metadata_temporality': source_manifest['metadata_temporality'],
        'audit_files': {name: file_info(args.out / name) for name in
                        ('train.selection.jsonl', 'train.records.jsonl', 'train.prompts.jsonl')},
        'code_sha256': {str(Path(__file__).relative_to(ROOT)): old.sha(__file__),
                       'scripts/prepare_decider_movielens_stage2.py': old.sha(ROOT / 'scripts/prepare_decider_movielens_stage2.py')}}
    write(args.out / 'manifest.json', manifest)
    write(args.out / 'COMPLETE', {'manifest_sha256': old.sha(args.out / 'manifest.json'),
                                 'n_questions': len(selected), 'finished_at': datetime.now(timezone.utc).isoformat()})
    print(old.dump({'stage': 'complete', 'n_questions': len(selected), 'counts': [counts[i] for i in range(10)],
                    'visible_minimum': min(kept_history), 'maximum_tokens': max(arrays['lengths'])}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--tokenizer', type=Path, default=MODEL)
    parser.add_argument('--count', type=int, default=25000)
    parser.add_argument('--pool-per-class', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=20261006)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--scan-only', action='store_true')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error("CPU-only builder requires CUDA_VISIBLE_DEVICES=''")
    os.environ.update(TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1')
    args.out = args.out.resolve(); args.tokenizer = args.tokenizer.resolve()
    if args.out == SOURCE or SOURCE in args.out.parents or args.workers < 1:
        parser.error('Choose a separate new output and positive worker count')
    capacity = scan(args)
    if not args.scan_only:
        for name, expected in read(SOURCE / 'manifest.json')['tokenizer_files_sha256'].items():
            if old.sha(args.tokenizer / name) != expected:
                raise ValueError('Native tokenizer differs from frozen source protocol')
        build(args, capacity)


if __name__ == '__main__':
    main()
