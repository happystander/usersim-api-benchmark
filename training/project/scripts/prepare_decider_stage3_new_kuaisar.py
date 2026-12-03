#!/usr/bin/env python3
"""Build new, unused KuaiSAR training targets with 51 complete visible histories.

Only original temporal-train events are eligible. All target events in either
Stage1 training cache and the previous Stage3 selection are excluded, across
actions. Raw recommendation and item CSVs independently verify every selected
target and visible history event before publishing COMPLETE.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider'), str(ROOT / 'scripts')]
from kev_usersim.data import KuaiSARSource, ITEM_FIELDS, FEEDBACK_FIELDS
from decider.systemone import render_question
from decider_usersim.data import TokenizedQuestions
from decider_usersim.stage3_data import KUAI_ACTIONS, input_sha256
import prepare_decider_mixed_hist20_distill as native
import prepare_kuaisar_training as raw

SOURCE = ROOT / 'data/processed/kuaisar_temporal_v1'
DEFAULT_OUT = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006/kuaisar'
WORKER = {}
MIN_HISTORY = 51
MAX_LENGTH = 10000
HISTORY_COLUMNS = (*ITEM_FIELDS, 'past_response')
RESPONSE_COLUMNS = tuple(sorted(FEEDBACK_FIELDS))


def compact_object(value, columns):
    require(set(value) <= set(columns), 'Unknown history field would be lost')
    return [sum(1 << index for index, key in enumerate(columns) if key in value),
            *[value.get(key) for key in columns]]


def expand_object(values, columns):
    require(len(values) == len(columns) + 1, 'Compact history row has wrong width')
    return {key: values[index + 1] for index, key in enumerate(columns) if values[0] & (1 << index)}


def compact_history(lines):
    """Losslessly remove repeated field names; every original value is retained."""
    compact = []
    for line in lines:
        original = json.loads(line); transformed = dict(original)
        transformed['past_response'] = compact_object(original['past_response'], RESPONSE_COLUMNS)
        values = compact_object(transformed, HISTORY_COLUMNS)
        restored = expand_object(values, HISTORY_COLUMNS)
        restored['past_response'] = expand_object(restored['past_response'], RESPONSE_COLUMNS)
        require(restored == original, 'Compact history is not lossless')
        compact.append(json.dumps(values, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    schema = ('Past exposures, most recent first. Each complete row is an array in this fixed order: '
              + json.dumps(['original_field_presence_bitmask', *HISTORY_COLUMNS], separators=(',', ':'))
              + '. past_response is another array in this order: '
              + json.dumps(['original_field_presence_bitmask', *RESPONSE_COLUMNS], separators=(',', ':'))
              + '. Null means unknown or absent. A presence bitmask has bit i set iff field i was present '
                'in the original object, counting columns after the mask from zero; it is formatting metadata, '
                'not a user feature. Each response belongs ONLY to that past video.')
    return schema, compact


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(event, **values):
    print(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'event': event, **values}), flush=True)


def frozen_exclusions():
    excluded, proof = set(), {}
    for version in ('v1', 'v2_uniform'):
        directory = ROOT / f'data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_{version}'
        manifest = json.loads((directory / 'manifest.json').read_text())
        require(json.loads((directory / 'COMPLETE').read_text())['manifest_sha256'] == native.sha(directory / 'manifest.json'),
                'Stage1 source seal changed')
        metadata = directory / manifest['splits']['train']['files']['metadata']['file']
        require(native.sha(metadata) == manifest['splits']['train']['files']['metadata']['sha256'], 'Stage1 metadata changed')
        events = {int(row['metadata']['event_id']) for row in map(json.loads, metadata.open())
                  if row['metadata']['domain'] == 'kuaisar'}
        excluded.update(events)
        proof[str(metadata)] = {'sha256': native.sha(metadata), 'target_events': len(events),
                               'policy': 'Conservatively exclude every target in the full training cache, across all actions'}
    selection = ROOT / 'data/processed/decider_stage3_mixed20k_balanced_v1/train_selection.jsonl'
    events = {int(row['event_id']) for row in map(json.loads, selection.open()) if row['domain'] == 'kuaisar'}
    excluded.update(events)
    proof[str(selection)] = {'sha256': native.sha(selection), 'target_events': len(events)}
    return excluded, proof


def capacity(output):
    manifest = json.loads((SOURCE / 'manifest.json').read_text())
    require(manifest['splits']['train']['date_start_inclusive'] == 20230524
            and manifest['splits']['train']['date_stop_exclusive'] == 20230607, 'Original temporal training cutoff changed')
    targets = np.load(SOURCE / 'train_targets.npy', mmap_mode='r')
    require(native.sha(SOURCE / 'train_targets.npy') == manifest['splits']['train']['targets_sha256'], 'Frozen target index changed')
    labels = np.load(SOURCE / 'labels.npy', mmap_mode='r')
    excluded, evidence = frozen_exclusions()
    valid = targets[:, 2] - targets[:, 1] >= MIN_HISTORY
    original_count = int(valid.sum())
    valid &= ~np.isin(targets[:, 0], np.asarray(sorted(excluded), dtype=np.int64))
    events = targets[valid, 0]
    pools = {}
    for key in KUAI_ACTIONS:
        column = labels[events, manifest['action_keys'].index(key)]
        pools[key] = np.bincount(column[column >= 0], minlength=6 if key.startswith('watch_') else 2).tolist()
    proof = {'status': 'PASS', 'stage': 'raw-history capacity; visible-token acceptance measured during build',
             'raw_train_targets': len(targets), 'history51_before_exclusions': original_count,
             'fresh_history51_exposures': len(events), 'excluded_target_events': len(excluded),
             'historical_exclusion_evidence': evidence, 'per_action_class_capacity': pools,
             'source_manifest_sha256': native.sha(SOURCE / 'manifest.json'),
             'train_targets_sha256': native.sha(SOURCE / 'train_targets.npy'),
             'temporal_train_start_inclusive': 20230524, 'temporal_train_stop_exclusive': 20230607,
             'new_target_events_not_old_train_subsample': True,
             'cancelled_mixed_hist20_not_excluded': 'No student training occurred; unused raw events remain eligible'}
    output.mkdir(parents=True, exist_ok=True); native.write_json(output / 'capacity.json', proof)
    log('source_capacity', fresh_exposures=len(events), excluded_events=len(excluded), rare_share_positive=pools['share'][1])
    return valid, excluded, proof


def pack(selection):
    index, key = selection
    source, tokenizer = WORKER['source'], WORKER['tokenizer']
    request = source.request('train', int(index))
    spec = request['questions'][key]
    rendered = render_question({name: spec[name] for name in ('type', 'instructions', 'criteria') if name in spec})
    lines = request['state'].splitlines(); histories = lines[5:]
    require(len(histories) >= MIN_HISTORY and all(line.startswith('{') for line in histories), 'Incomplete source history rows')
    prefix = lines[:5]
    if WORKER.get('history_format') == 'compact_lossless':
        schema, histories = compact_history(histories)
        prefix = [*lines[:4], schema]
    def encode_count(count):
        state = '\n'.join(prefix + histories[:count])
        meta = {**request['_meta'], 'domain': 'kuaisar', 'label': int(spec['label']), 'question_key': key,
            'option_names': list(range(len(rendered['options']))), 'source_history_count': len(histories),
            'history_kept_count': count, 'visible_history_count': count,
            'visible_history_start_event': request['_meta']['history_end_event_exclusive'] - count,
            'context_truncated': len(histories) > count, 'target_unused_in_stage1_and_stage3': True}
        meta['history_format'] = WORKER.get('history_format', 'original')
        sample_id = f"KuaiSAR/train/{meta['event_id']}/question/{key}"
        item = native.make_native(state, rendered['question'], rendered['options'], int(spec['label']), key,
                                  sample_id, meta, tokenizer, MAX_LENGTH)
        return item, state
    try:
        item, state = encode_count(MIN_HISTORY)
    except ValueError as error:
        if 'exceeds budget' in str(error):
            return None
        raise
    low, high = MIN_HISTORY + 1, len(histories)
    while low <= high:
        count = (low + high) // 2
        try:
            candidate, candidate_state = encode_count(count)
        except ValueError as error:
            if 'exceeds budget' not in str(error):
                raise
            high = count - 1
        else:
            item, state = candidate, candidate_state; low = count + 1
    meta = item['metadata']; sample_id = item['ex_id']
    alternative = native.make_native(state, rendered['question'], rendered['options'],
        (int(spec['label']) + 1) % len(rendered['options']), key, sample_id, meta, tokenizer, MAX_LENGTH)
    require(alternative['ids'] == item['ids'], 'Target GT entered the native input')
    decoded = tokenizer.decode(item['ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    require(state in decoded, 'Tokenized native context does not preserve every rendered history value')
    meta['gold_perturbation_input_invariant'] = True
    meta['decoded_context_exact'] = True
    row = {'sample_id': sample_id, 'domain': 'kuaisar', 'action': key, 'correct_index': int(spec['label']),
           'source_event_id': meta['event_id'], 'source_index': int(index), 'user_id': meta['user_id'],
           'target_time_ms': meta['target_time_ms'], 'history_start_event': meta['visible_history_start_event'],
           'history_end_event_exclusive': meta['history_end_event_exclusive'], 'source_history_count': len(histories),
           'visible_history_count': meta['history_kept_count'], 'options': rendered['options'], 'state': state,
           'question': rendered['question'], 'student_input_sha256': input_sha256(item['ids']),
           'target_raw_key': [meta['user_id'], int(source.arrays['video_id'][meta['event_id']]), meta['target_time_ms']]}
    meta['student_input_sha256'] = row['student_input_sha256']
    return item, row


class Writer(native.Writer):
    """The frozen native writer format, allowing only existing preflight files."""
    def __init__(self, directory):
        self.path = Path(directory)
        require(not any(self.path.glob('train*')) and not (self.path / 'COMPLETE').exists(), 'Refusing to overwrite native training artifacts')
        self.tokens = (self.path / 'train.tokens.bin').open('wb')
        self.metadata = (self.path / 'train.metadata.jsonl').open('wb')
        self.rows = (self.path / 'train_rows.jsonl').open('wb')
        self.arrays = {key: [] for key in ('lengths', 'slots', 'golds', 'nopts', 'metadata_offsets', 'row_offsets')}
        self.arrays['token_offsets'] = [0]
        self.seen = set(); self.counts = Counter(); self.histories = []

    def finish(self, provenance):
        """Serialize without a COMPLETE marker: raw and native audits must finish first."""
        for stream in (self.tokens, self.metadata, self.rows):
            stream.close()
        for key, values in self.arrays.items():
            dtype = '<i2' if key == 'golds' else '<u2' if key == 'nopts' else '<u4' if key in ('lengths', 'slots') else '<u8'
            name = 'train_rows.offsets.npy' if key == 'row_offsets' else f'train.{key}.npy'
            np.save(self.path / name, np.asarray(values, dtype=dtype))
        names = {key: f'train.{key}.npy' for key in self.arrays if key != 'row_offsets'}
        names.update(tokens='train.tokens.bin', metadata='train.metadata.jsonl')
        files = {key: {'file': name, 'sha256': native.sha(self.path / name), 'bytes': (self.path / name).stat().st_size}
                 for key, name in names.items()}
        info = {'n_questions': len(self.seen), 'n_records': len(self.seen), 'n_tokens': self.arrays['token_offsets'][-1],
                'sequence_length': {'min': min(self.arrays['lengths']), 'max': max(self.arrays['lengths']),
                                    'mean': float(np.mean(self.arrays['lengths']))}, 'files': files}
        manifest = {'splits': {'train': info}, 'counts': {'/'.join(map(str, key)): count for key, count in sorted(self.counts.items())},
                    'actual_visible_history_min': min(self.histories), 'actual_visible_history_max': max(self.histories),
                    'visible_history_distribution': dict(sorted(Counter(self.histories).items())),
                    'rows': {'file': 'train_rows.jsonl', 'sha256': native.sha(self.path / 'train_rows.jsonl')},
                    'row_offsets_sha256': native.sha(self.path / 'train_rows.offsets.npy'), **provenance}
        native.write_json(self.path / 'manifest.json', manifest)
        return manifest


class DraftQuestions(TokenizedQuestions):
    """Use the frozen read-only native reader to inspect this unpublished cache."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        self.info = self.manifest['splits']['train']
        self._arrays = None; self._metadata_file = None; self._pid = None


def reencode_saved_row(row):
    return native.make_native(row['state'], row['question'], row['options'], row['correct_index'],
                              row['action'], row['sample_id'], {}, WORKER['tokenizer'], MAX_LENGTH)


def recover_unsealed(output, workers):
    """Reconstruct missing ragged indices while preserving all selected bytes."""
    names = ('train.tokens.bin', 'train.metadata.jsonl', 'train_rows.jsonl')
    hashes = {name: native.sha(output / name) for name in names}
    writer = Writer.__new__(Writer); writer.path = output
    writer.tokens = (output / names[0]).open('rb')
    writer.metadata = (output / names[1]).open('rb'); writer.rows = (output / names[2]).open('rb')
    writer.arrays = {key: [] for key in ('lengths', 'slots', 'golds', 'nopts', 'metadata_offsets', 'row_offsets')}
    writer.arrays['token_offsets'] = [0]
    writer.seen = set(); writer.counts = Counter(); writer.histories = []
    selected = []
    while True:
        offset = writer.rows.tell(); line = writer.rows.readline()
        if not line:
            break
        require(line.endswith(b'\n'), 'Unsealed selected row is torn')
        selected.append(json.loads(line)); writer.arrays['row_offsets'].append(offset)
    tokens = np.memmap(output / names[0], dtype='<u4', mode='r')
    cursor = 0
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for row, item in zip(selected, pool.map(reencode_saved_row, selected, chunksize=8), strict=True):
            ids = item['ids']; require(np.array_equal(tokens[cursor:cursor + len(ids)], ids), 'Recovery native token bytes differ')
            require(input_sha256(ids) == row['student_input_sha256'], 'Recovery input SHA differs')
            offset = writer.metadata.tell(); line = writer.metadata.readline()
            require(line.endswith(b'\n'), 'Unsealed native metadata is torn')
            metadata = json.loads(line)
            require(metadata['ex_id'] == row['sample_id'] and metadata['task'] == row['action']
                    and metadata['metadata']['label'] == row['correct_index'], 'Recovery native metadata differs')
            require(row['sample_id'] not in writer.seen, 'Duplicate recovered selection')
            writer.seen.add(row['sample_id']); writer.counts[('kuaisar', row['action'], row['correct_index'])] += 1
            writer.histories.append(row['visible_history_count']); cursor += len(ids)
            writer.arrays['token_offsets'].append(cursor)
            for key, value in [('lengths', len(ids)), ('slots', item['slots'][0]), ('golds', item['golds'][0]),
                               ('nopts', item['nopts'][0]), ('metadata_offsets', offset)]:
                writer.arrays[key].append(value)
    require(cursor == len(tokens) and not writer.metadata.readline(), 'Unsealed native coverage differs')
    proof = {'status': 'PASS', 'selection_not_resampled': True, 'n_questions': len(selected),
             'original_files_sha256': hashes, 'all_existing_token_bytes_reencoded_exactly': True,
             'original_build_source_sha256': native.sha(output / 'prepare_source_snapshot.py'),
             'original_capacity_log_sha256': native.sha(output / 'build_before_raw_audit_fix.log'),
             'reason': 'pandas read-only duration view in raw audit; copy before normalization'}
    native.write_json(output / 'unsealed_recovery_audit.json', proof)
    tested = Counter()
    for line in (output / 'build_before_raw_audit_fix.log').read_text().splitlines():
        if line.startswith('{'):
            entry = json.loads(line)
            if entry.get('event') == 'native_capacity_progress':
                tested[(entry['action'], entry['label'])] = entry['tested']
    accepted = Counter((row['action'], row['correct_index']) for row in selected)
    log('unsealed_selection_recovered', n_questions=len(selected), same_token_bytes=True)
    return writer, selected, accepted, tested, proof


def verify_selected_raw(source, selected, output):
    """Re-read raw CSVs for every used target and visible complete history row."""
    import pandas as pd
    needed = set()
    for row in selected:
        needed.add(row['source_event_id'])
        needed.update(range(row['history_start_event'], row['history_end_event_exclusive']))
    needed = np.asarray(sorted(needed), dtype=np.int64)
    a = source.arrays
    keys = np.rec.fromarrays([a['user_id'][needed], a['time_ms'][needed], a['video_id'][needed]], names='user,time,item')
    # Canonical event IDs are sorted by user, timestamp, video; searchsorted is exact on all three fields.
    order = np.argsort(keys, kind='stable'); keys = keys[order]; needed = needed[order]
    matches = np.zeros(len(needed), dtype=np.uint8)
    raw_dir = Path(source.manifest['source_directory'])
    raw_hashes = {}
    for name in ('rec_inter.csv', 'item_features.csv'):
        path = raw_dir / name
        require(path.stat().st_size == source.manifest['source_files'][name]['bytes'], 'Raw file size changed: ' + name)
        raw_hashes[name] = native.sha(path)
        require(raw_hashes[name] == source.manifest['source_files'][name]['sha256'], 'Raw file SHA changed: ' + name)
    columns = raw.BASE_COLUMNS + ['search_photo_related']
    scanned = 0
    for chunk in pd.read_csv(raw_dir / 'rec_inter.csv', usecols=columns, chunksize=250000):
        lookup = np.rec.fromarrays([chunk.user_id.to_numpy(dtype=np.int64), chunk.timestamp.to_numpy(dtype=np.int64),
                                    chunk.item_id.to_numpy(dtype=np.int64)], names='user,time,item')
        positions = np.searchsorted(keys, lookup)
        within = positions < len(keys)
        where = np.flatnonzero(within)
        where = where[keys[positions[where]] == lookup[where]]
        if len(where):
            pos = positions[where]; events = needed[pos]
            require(len(np.unique(pos)) == len(pos) and not np.any(matches[pos]), 'Duplicate raw selected event key')
            actual = chunk.iloc[where].copy().rename(columns={'item_id': 'video_id', 'timestamp': 'time_ms'})
            feedback, labels = raw.derive_feedback(actual)
            require(np.array_equal(labels, a['labels'][events]), 'Raw target/history GT differs from canonical labels')
            require(np.allclose(feedback, a['feedback'][events], rtol=0, atol=0, equal_nan=True), 'Raw history feedback differs')
            durations = actual.duration_ms.to_numpy(dtype=np.float64).copy()
            durations[(~np.isfinite(durations)) | (durations <= 0)] = np.nan
            require(np.allclose(durations, a['duration_ms'][events], rtol=0, atol=0, equal_nan=True), 'Raw duration differs')
            matches[pos] = 1
        scanned += len(chunk)
        if scanned % 2000000 == 0:
            log('raw_feedback_audit', scanned=scanned, matched=int(matches.sum()), required=len(needed))
    require(np.all(matches == 1), 'Selected raw target/history event missing')
    item_ids = set(map(int, a['video_id'][needed])); seen = set(); scanned_items = 0
    for chunk in pd.read_csv(raw_dir / 'item_features.csv', chunksize=200000):
        for row in chunk.loc[chunk.item_id.isin(item_ids)].to_dict('records'):
            item = raw.item_record(row); iid = item['video_id']
            require(iid not in seen and source.items[str(iid)] == item, 'Raw static item metadata differs/duplicates')
            seen.add(iid)
        scanned_items += len(chunk)
        if scanned_items % 1000000 == 0:
            log('raw_item_audit', scanned=scanned_items, matched=len(seen), required=len(item_ids))
    for iid in item_ids - seen:
        require(source.items[str(iid)] == {'video_id': iid, 'metadata_missing': True}, 'Invented missing item metadata')
    proof = {'status': 'PASS', 'all_selected_targets_and_visible_history_raw_verified': True,
             'selected_targets': len(selected), 'distinct_target_and_history_events': len(needed),
             'raw_recommendation_rows_scanned': scanned, 'raw_item_rows_scanned': scanned_items,
             'selected_item_ids': len(item_ids), 'selected_missing_item_metadata': len(item_ids - seen),
             'raw_files_sha256': raw_hashes, 'all_raw_feedback_and_labels_exact': True,
             'all_raw_duration_and_static_items_exact': True}
    native.write_json(output / 'raw_audit.json', proof)
    return proof


def verify_native(output, source, selected, excluded, rebuilt_rows):
    dataset = DraftQuestions(output)
    target_ids = set(); samples = set(); counts = Counter(); used_users = set()
    for i, row in enumerate(selected):
        item = dataset[i]; meta = item['metadata']; event = row['source_event_id']; action = row['action']
        begin, end = row['history_start_event'], row['history_end_event_exclusive']
        require(event not in target_ids and event not in excluded and row['sample_id'] not in samples, 'Repeated/old training target')
        target_ids.add(event); samples.add(row['sample_id']); used_users.add(row['user_id'])
        require(20230524 <= int(source.arrays['date'][event]) < 20230607, 'Target crosses original temporal train cutoff')
        require(end - begin == row['visible_history_count'] >= MIN_HISTORY and np.all(source.arrays['user_id'][begin:end] == row['user_id'])
                and np.all(source.arrays['time_ms'][begin:end] < row['target_time_ms']), 'Invalid target/history chronology or identity')
        qid = source.keys.index(action); expected = int(source.arrays['labels'][event, qid])
        n = 6 if action.startswith('watch_') else 2
        require(expected == row['correct_index'] == meta['label'] == item['golds'][0]
                and item['nopts'] == [n] and meta['option_names'] == list(range(n)), 'Task/option/GT mismatch')
        require(item['ex_id'] == row['sample_id'] and item['task'] == action and meta['event_id'] == event
                and meta['history_kept_count'] == row['visible_history_count'] and len(item['ids']) <= MAX_LENGTH
                and input_sha256(item['ids']) == row['student_input_sha256'], 'Native token/identity mismatch')
        # Rebuild the complete input once after serialization; this also checks prompt/options against the source formatter.
        rebuilt = next(rebuilt_rows)
        require(rebuilt is not None and rebuilt[0]['ids'] == item['ids'] and rebuilt[1] == row
                and rebuilt[0]['metadata'] == item['metadata'], 'Native source re-encoding differs')
        counts[(action, expected)] += 1
    for split in ('validation', 'calibration', 'test'):
        heldout = source.targets[split][:, 0]
        require(not np.any(np.isin(heldout, np.asarray(sorted(target_ids), dtype=np.int64))), 'Target overlaps preserved heldout')
    return {'status': 'PASS', 'n_questions': len(selected), 'unique_target_events': len(target_ids),
            'unique_sample_ids': len(samples), 'unique_users': len(used_users), 'old_train_target_overlap': 0,
            'heldout_target_overlap': 0, 'all_native_inputs_reencoded': True,
            'actual_visible_history_min': min(row['visible_history_count'] for row in selected),
            'actual_visible_history_max': max(row['visible_history_count'] for row in selected),
            'actual_visible_history_distribution': dict(sorted(Counter(row['visible_history_count'] for row in selected).items())),
            'all_targets_temporal_train': True, 'all_histories_same_user_strictly_before_target': True,
            'all_gt_labels_exact': True, 'all_gt_perturbations_input_invariant': True,
            'all_token_decoded_contexts_exact': True,
            'option_counts': {f'{k}/{c}': n for (k, c), n in sorted(counts.items())}}


def build(args):
    output = args.out.resolve(); valid, excluded, capacity_proof = capacity(output)
    require(args.count % 60 == 0, 'Exact ten-task/two-class/six-class balance requires total divisible by60')
    require(not (output / 'COMPLETE').exists(), 'Dataset already complete')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    log('loading_cpu_source_and_tokenizer')
    source = KuaiSARSource(SOURCE)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    WORKER.update(source=source, tokenizer=tokenizer, history_format=args.history_format)
    targets = source.targets['train']; labels = source.arrays['labels']
    quota = {key: args.count // 10 // (6 if key.startswith('watch_') else 2) for key in KUAI_ACTIONS}
    groups = sorted([(key, label) for key in KUAI_ACTIONS for label in range(6 if key.startswith('watch_') else 2)],
                    key=lambda pair: capacity_proof['per_action_class_capacity'][pair[0]][pair[1]])
    recovery_proof = None
    if args.resume_unsealed:
        writer, selected, accepted, tested, recovery_proof = recover_unsealed(output, args.workers)
        rejected = Counter()
        require(all(accepted[(key, label)] == quota[key] for key, label in groups), 'Recovered option quotas differ')
    else:
        writer = Writer(output); selected = []; used = set(); accepted = Counter(); tested = Counter(); rejected = Counter()
        log('native_build_start', total=args.count, workers=args.workers, per_task=args.count // 10)
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
            for group_index, (key, label) in enumerate(groups):
                column = labels[targets[:, 0], source.keys.index(key)]
                candidates = np.flatnonzero(valid & (column == label))
                candidates = np.random.default_rng(args.seed + group_index).permutation(candidates)
                cursor = 0
                while accepted[(key, label)] < quota[key] and cursor < len(candidates):
                    count = min(1024, max(128, 2 * (quota[key] - accepted[(key, label)])))
                    batch = candidates[cursor:cursor + count]; cursor += len(batch)
                    batch = [int(index) for index in batch if int(targets[index, 0]) not in used]
                    for result in pool.map(pack, [(index, key) for index in batch], chunksize=8):
                        tested[(key, label)] += 1
                        if result is None:
                            rejected[(key, label)] += 1; continue
                        if accepted[(key, label)] >= quota[key]:
                            continue
                        item, row = result; event = row['source_event_id']
                        require(event not in used, 'Duplicate selected target event')
                        writer.add(item, row); selected.append(row); used.add(event); accepted[(key, label)] += 1
                    log('native_capacity_progress', action=key, label=label, selected=accepted[(key, label)],
                        required=quota[key], tested=tested[(key, label)], total_selected=len(selected))
                require(accepted[(key, label)] == quota[key], f'Insufficient genuinely new visible51 capacity: {key}/{label}')
    require(len(selected) == args.count, 'Final selected count differs')
    raw_proof = verify_selected_raw(source, selected, output)
    tokenizer_hashes = {name: native.sha(args.tokenizer / name) for name in
                       ('tokenizer.json', 'tokenizer_config.json', 'decider_config.json')}
    provenance = {'dataset': 'New KuaiSAR raw temporal-train targets, 51 whole visible histories',
        'schema': 'kuaisar_new_target_hist51_native_v1', 'created_at': datetime.now(timezone.utc).isoformat(),
        'max_length': MAX_LENGTH, 'layout': 'plain', 'prompt_order': 'state_first',
        'pad_token_id': tokenizer.pad_token_id, 'tokenizer_files_sha256': tokenizer_hashes,
        'source_manifest_sha256': capacity_proof['source_manifest_sha256'],
        'historical_exclusion_evidence': capacity_proof['historical_exclusion_evidence'],
        'raw_audit_sha256': native.sha(output / 'raw_audit.json'), 'seed': args.seed,
        'unsealed_recovery': recovery_proof,
        'source_capacity': capacity_proof, 'option_order': 'canonical; no shuffle or synthetic labels',
        'native_capacity': {f'{key}/{label}': {'tested': tested[(key, label)], 'overlength_rejected': None if recovery_proof else rejected[(key, label)],
                          'selected': accepted[(key, label)]} for key, label in groups},
        'selection_policy': 'Stable seeded fresh candidates; rarer task-label cells first; no target event reused across tasks',
        'history_policy': 'At least51; maximize retained most-recent complete interactions under10000 tokens, at most original64',
        'history_format': args.history_format,
        'compact_lossless_schema': {'history_columns': HISTORY_COLUMNS, 'response_columns': RESPONSE_COLUMNS,
                                    'roundtrip_verified_for_every_original_history': args.history_format == 'compact_lossless'},
        'limitations': ['Original temporal split retains known users across train/heldout.',
                       'Dispatch timestamps are known; feedback completion timestamps are unavailable.',
                       'Static item metadata is unversioned; anonymized caption IDs are not readable text.'],
        'source_sha256': {str(path.relative_to(ROOT)): native.sha(path) for path in
            (Path(__file__), ROOT / 'scripts/prepare_kuaisar_training.py', ROOT / 'scripts/prepare_decider_mixed_hist20_distill.py',
             ROOT / 'src/kev_usersim/data.py', ROOT / 'src/laya_usersim/kuaisar_schema.py',
             ROOT / 'vendor/decider/decider/prompt.py', ROOT / 'vendor/decider/decider/systemone.py')}}
    manifest = writer.finish(provenance)
    log('native_full_reencoding_audit_start', rows=len(selected))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        rebuilt = pool.map(pack, [(row['source_index'], row['action']) for row in selected], chunksize=8)
        audit = verify_native(output, source, selected, excluded, iter(rebuilt))
    audit['raw_provenance'] = raw_proof
    native.write_json(output / 'data_audit.json', audit)
    manifest['data_audit_sha256'] = native.sha(output / 'data_audit.json')
    native.write_json(output / 'manifest.json', manifest)
    native.write_json(output / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': native.sha(output / 'manifest.json'),
                                          'n_questions': len(selected), 'raw_and_native_audit': 'PASS'})
    log('complete', out=str(output), n_questions=len(selected), manifest_sha256=native.sha(output / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'data/models/decider_2b_v8')
    parser.add_argument('--count', type=int, default=22500)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261006)
    parser.add_argument('--history-format', choices=('original', 'compact_lossless'), default='original')
    parser.add_argument('--capacity-only', action='store_true')
    parser.add_argument('--resume-unsealed', action='store_true', help='Continue audits after a fully selected but unpublished draft')
    args = parser.parse_args()
    require(args.workers > 0, 'Positive worker count required')
    if args.capacity_only:
        capacity(args.out.resolve())
    else:
        build(args)


if __name__ == '__main__':
    main()
