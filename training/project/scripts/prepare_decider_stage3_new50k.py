#!/usr/bin/env python3
"""Seal the new 50k mixture while retaining exactly the prior validation cohort."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import numpy as np
from decider_usersim.data import TokenizedQuestions, sha256_file
from decider_usersim.stage3_data import (KUAI_ACTIONS, distribution, inspect_source, source_records,
                                       input_sha256, priority, verify_native_row, write_json)
from decider_usersim.stage3_new50k_data import SCHEMA, verify_fresh_row, verify_stage3_fresh_dataset

COMPONENTS = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006'
OLD = ROOT / 'data/processed/decider_stage3_mixed20k_balanced_v1'
OUT = COMPONENTS / 'native'


def read(path):
    return json.loads(path.read_text())


def load_rows(path):
    return [json.loads(line) for line in path.open()]


def summarize_lengths(values):
    array = np.asarray(values)
    return {'min': int(array.min()), 'max': int(array.max()), 'mean': float(array.mean()),
            'median': float(np.median(array))}


def prepare(out=OUT, seed=20261006):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh merged dataset directory')
    previous = read(OLD / 'manifest.json')
    if read(OLD / 'COMPLETE')['manifest_sha256'] != sha256_file(OLD / 'manifest.json'):
        raise ValueError('Previous validation manifest changed')
    val_path = OLD / previous['splits']['validation']['file']
    if sha256_file(val_path) != previous['splits']['validation']['sha256']:
        raise ValueError('Previous fixed validation changed')
    validation = load_rows(val_path)
    if len(validation) != 4000:
        raise ValueError('Expected the fixed previous 4000 heldout rows')
    used_sources = {(r['source_cache'], r['source_split']) for r in validation}
    sources = {name: src for name, src in previous['sources'].items()
               if (src['path'], src['split']) in used_sources}
    component_counts = {'kuaisar': 22500, 'movielens': 22500, 'mmlu': 5000}
    train = []
    for domain, expected in component_counts.items():
        path = COMPONENTS / domain
        src = inspect_source(path, 'train', full_hashes=True)
        selected = source_records(src)
        if len(selected) != expected or {r['domain'] for r in selected} != {domain}:
            raise ValueError('Fresh component has wrong domain/size: ' + domain)
        sources['new_' + domain] = src; train.extend(selected)
        print(json.dumps({'event': 'component_verified', 'domain': domain, 'rows': len(selected)}), flush=True)
    first = next(iter(sources.values()))
    for source in sources.values():
        if inspect_source(source['path'], source['split'], full_hashes=True) != source:
            raise ValueError('Source evidence changed')
        if source['tokenizer_files_sha256'] != first['tokenizer_files_sha256'] or source['pad_token_id'] != first['pad_token_id']:
            raise ValueError('Tokenizer differs across mixture components')
    train.sort(key=lambda row: priority(seed, 'fresh50k/mixed-order', row['sample_id']))
    for index, row in enumerate(train): row['index'] = index
    if len({r['sample_id'] for r in train + validation}) != 54000:
        raise ValueError('Repeated sample or cross-split identity')
    exclusions = {'kuaisar': set(), 'movielens': set(), 'mmlu': set()}; evidence = {}
    for version in ('v1', 'v2_uniform'):
        path = ROOT / f'data/processed/kuaisar_kev_balanced_questions_100k_{version}/train_unique_event_ids.npy'
        exclusions['kuaisar'].update(str(int(i)) for i in np.load(path))
        evidence[str(path)] = sha256_file(path)
    ml = ROOT / 'data/processed/decider_movielens32m_enriched_balanced100k_10k_v1'
    ml_heldout_users = set()
    for split in ('train', 'validation', 'test'):
        path = ml / f'{split}.selection.jsonl'; original = load_rows(path)
        exclusions['movielens'].update(str(r['source_row']) for r in original)
        if split != 'train': ml_heldout_users.update(str(r['user_id']) for r in original)
        evidence[str(path)] = sha256_file(path)
    # Include all previous Stage3 training targets directly as a second independent check.
    for row in load_rows(OLD / 'train_selection.jsonl'):
        exclusions[row['domain']].add(str(row['event_id']))
    evidence[str(OLD / 'train_selection.jsonl')] = sha256_file(OLD / 'train_selection.jsonl')
    old_mmlu = ROOT / 'data/processed/mmlu_auxiliary_10k_v1/records.jsonl'
    old_mmlu_indices = {r['source_row_index'] for r in load_rows(old_mmlu)}
    evidence[str(old_mmlu)] = sha256_file(old_mmlu)
    evidence[str(val_path)] = sha256_file(val_path)
    target_overlap = {d: sorted({str(r['event_id']) for r in train if r['domain'] == d} & ids)
                      for d, ids in exclusions.items()}
    if any(target_overlap.values()): raise ValueError('Previous trained targets admitted into new data')
    train_targets = {(r['domain'], str(r['event_id'])) for r in train}
    val_targets = {(r['domain'], str(r['event_id'])) for r in validation}
    if len(train_targets) != 50000 or train_targets & val_targets:
        raise ValueError('New target reuse or validation target overlap')
    if {str(r['user_id']) for r in train if r['domain'] == 'movielens'} & ml_heldout_users:
        raise ValueError('New MovieLens training contains old heldout users')
    kuai_train_times = [r['target_cutoff'] for r in train if r['domain'] == 'kuaisar']
    kuai_val_times = [r['target_cutoff'] for r in validation if r['domain'] == 'kuaisar']
    if max(kuai_train_times) >= min(kuai_val_times):
        raise ValueError('KuaiSAR original train/validation temporal boundary changed')
    caches = {(s['path'], s['split']): TokenizedQuestions(s['path'], s['split']) for s in sources.values()}
    histories = {'kuaisar': [], 'movielens': []}
    out.mkdir(parents=True)
    with (out / 'train_selection.jsonl').open('w') as handle:
        for row in train:
            item = caches[(row['source_cache'], row['source_split'])][row['source_index']]
            row['student_input_sha256'] = input_sha256(item['ids'])
            verify_fresh_row(row, item)
            if row['domain'] == 'mmlu':
                if item['metadata']['source_row_index'] in old_mmlu_indices:
                    raise ValueError('Previous MMLU raw training row reused')
                if item['metadata']['split'] != 'auxiliary_train':
                    raise ValueError('New MMLU must come from auxiliary_train')
            else: histories[row['domain']].append(row['history_kept_count'])
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    for row in validation:
        verify_native_row(row, caches[(row['source_cache'], row['source_split'])][row['source_index']])
    shutil.copyfile(val_path, out / 'validation_selection.jsonl')
    splits = {}
    for split, selected in (('train', train), ('validation', validation)):
        path = out / f'{split}_selection.jsonl'
        splits[split] = {'file': path.name, 'sha256': sha256_file(path), 'n_questions': len(selected),
                         'distribution': distribution(selected),
                         'sequence_length': summarize_lengths([r['sequence_length'] for r in selected])}
    component_proofs = {}
    for domain in component_counts:
        path = COMPONENTS / domain
        for proof in path.iterdir():
            if proof.is_file() and (proof.name in ('manifest.json', 'COMPLETE', 'CAPACITY.json')
                                    or 'audit' in proof.name.lower() and proof.suffix == '.json'):
                component_proofs[str(proof)] = sha256_file(proof)
    for domain in ('kuaisar', 'mmlu'):
        independent = ROOT / f'results/stage3_new50k_{domain}_independent_audit.json'
        if read(independent).get('status') != 'PASS':
            raise ValueError('Independent fresh content/native audit did not pass: ' + domain)
        component_proofs[str(independent)] = sha256_file(independent)
    audit = {'status': 'PASS', 'fresh_targets_excluded_from_prior_training': True,
             'strict_history_gt50': True, 'target_exclusion_overlap': 0, 'no_replacement': True,
             'validation_target_overlap': 0, 'unique_train_targets': len(train_targets),
             'previous_excluded_target_counts': {d: len(v) for d, v in exclusions.items()},
             'old_mmlu_raw_indices_excluded': len(old_mmlu_indices),
             'original_validation_selection_byte_identical': sha256_file(out / 'validation_selection.jsonl') == sha256_file(val_path),
             'movielens_prior_heldout_user_overlap': 0, 'kuaisar_all_train_targets_before_validation': True,
             'kuaisar_train_max_timestamp': max(kuai_train_times),
             'kuaisar_validation_min_timestamp': min(kuai_val_times),
             'all_native_input_hashes_verified': 54000,
             'actual_visible_training_history': {d: summarize_lengths(v) for d, v in histories.items()},
             'exclusion_evidence_sha256': evidence, 'component_proofs_sha256': component_proofs,
             'history_requirement_applies_to': 'new recommendation training rows; MMLU N/A; fixed validation unchanged'}
    write_json(out / 'data_audit.json', audit)
    manifest = {'schema': SCHEMA, 'created_at': datetime.now(timezone.utc).isoformat(), 'seed': seed,
                'max_length': 10000, 'layout': 'plain', 'pad_token_id': first['pad_token_id'],
                'tokenizer_files_sha256': first['tokenizer_files_sha256'], 'domain_counts': component_counts,
                'training_quotas': {**{'kuaisar/' + a: 2250 for a in KUAI_ACTIONS},
                                    'movielens/rating': 22500, 'mmlu/mmlu_answer': 5000},
                'validation_quotas': {**{'kuaisar/' + a: 300 for a in KUAI_ACTIONS}, 'movielens/rating': 1000},
                'sources': sources, 'splits': splits, 'data_audit_sha256': sha256_file(out / 'data_audit.json'),
                'validation_policy': 'Exactly the previous 4000 heldout questions and token inputs: KuaiSAR3000+MovieLens1000; no additional history filter',
                'mmlu_policy': '5000 new official auxiliary_train questions; old10k and known official evaluation exact stems/MCQs excluded; A/B/C/D1250 each; no MMLU validation in RL monitor',
                'fresh_selection': 'New raw recommendation targets; previously trained target events excluded; visible history>=51; fixed hashed mixture then epoch shuffle',
                'reward_semantics': previous['reward_semantics'],
                'code_sha256': {'scripts/prepare_decider_stage3_new50k.py': sha256_file(__file__)}}
    write_json(out / 'manifest.json', manifest)
    write_json(out / 'COMPLETE', {'manifest_sha256': sha256_file(out / 'manifest.json')})
    print(json.dumps(verify_stage3_fresh_dataset(out, full_hashes=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT); parser.add_argument('--seed', type=int, default=20261006)
    parser.add_argument('--verify-only', action='store_true'); args = parser.parse_args()
    if args.verify_only: print(json.dumps(verify_stage3_fresh_dataset(args.out, full_hashes=True)))
    else: prepare(args.out, args.seed)
