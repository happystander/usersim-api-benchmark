#!/usr/bin/env python3
"""Preserve and mix every original Stage1/Stage2 training question for fresh SFT."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.data import TokenizedQuestions, sha256_file
from decider_usersim.stage3_data import inspect_source, source_records, priority, input_sha256, verify_native_row, distribution, write_json

OUT = ROOT / 'data/processed/decider_joint_stage1_stage2_210k_20261007'
RL = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006/native'
ORIGINAL = {
    'stage1_train': ROOT / 'data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v2_uniform',
    'stage2_train': ROOT / 'data/processed/decider_movielens32m_enriched_balanced100k_10k_v1',
}


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def prepare():
    if OUT.exists():
        raise FileExistsError('Refusing to overwrite an existing mixture')
    previous = read(RL / 'manifest.json')
    if read(RL / 'COMPLETE')['manifest_sha256'] != sha256_file(RL / 'manifest.json'):
        raise ValueError('RL data seal changed')
    val_path = RL / previous['splits']['validation']['file']
    if sha256_file(val_path) != previous['splits']['validation']['sha256']:
        raise ValueError('Validation selection changed')
    validation = rows(val_path)
    if len(validation) != 4000:
        raise ValueError('Expected original fixed 4000 validation questions')
    used = {(r['source_cache'], r['source_split']) for r in validation}
    sources = {name: value for name, value in previous['sources'].items()
               if (value['path'], value['split']) in used}
    train = []
    for name, path in ORIGINAL.items():
        source = inspect_source(path, 'train', full_hashes=True)
        source_rows = source_records(source)
        if len(source_rows) != (110000 if name == 'stage1_train' else 100000):
            raise ValueError('Original training source count changed')
        sources[name] = source
        train.extend(source_rows)
        print(json.dumps({'event': 'original_source_verified', 'name': name, 'n': len(source_rows)}), flush=True)
    domain_counts = dict(Counter(r['domain'] for r in train))
    if domain_counts != {'kuaisar': 100000, 'mmlu': 10000, 'movielens': 100000}:
        raise ValueError('Original domain counts differ')
    first = next(iter(sources.values()))
    for source in sources.values():
        if inspect_source(source['path'], source['split'], full_hashes=True) != source:
            raise ValueError('Source changed')
        if source['tokenizer_files_sha256'] != first['tokenizer_files_sha256'] or source['pad_token_id'] != first['pad_token_id']:
            raise ValueError('Tokenizer identity mismatch')
    train.sort(key=lambda r: priority(20261007, 'joint210k/mixed_order', r['sample_id']))
    for index, row in enumerate(train):
        row['index'] = index
    train_ids = {r['sample_id'] for r in train}
    val_ids = {r['sample_id'] for r in validation}
    if len(train_ids) != 210000 or train_ids & val_ids:
        raise ValueError('Duplicate question or validation overlap')
    train_targets = {(r['domain'], str(r['event_id'])) for r in train}
    val_targets = {(r['domain'], str(r['event_id'])) for r in validation}
    if train_targets & val_targets:
        raise ValueError('Validation target admitted into SFT training')
    rl_file = RL / previous['splits']['train']['file']
    if sha256_file(rl_file) != previous['splits']['train']['sha256']:
        raise ValueError('Fixed new50k RL selection changed')
    rl_rows = rows(rl_file)
    if train_targets & {(r['domain'], str(r['event_id'])) for r in rl_rows}:
        raise ValueError('New50k RL targets overlap original SFT targets')
    caches = {(s['path'], s['split']): TokenizedQuestions(s['path'], s['split']) for s in sources.values()}
    OUT.mkdir(parents=True)
    with (OUT / 'train_selection.jsonl').open('w') as handle:
        for index, row in enumerate(train):
            item = caches[(row['source_cache'], row['source_split'])][row['source_index']]
            row['student_input_sha256'] = input_sha256(item['ids'])
            verify_native_row(row, item)
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
            if (index + 1) % 50000 == 0:
                print(json.dumps({'event': 'native_row_verified', 'n': index + 1}), flush=True)
    for row in validation:
        verify_native_row(row, caches[(row['source_cache'], row['source_split'])][row['source_index']])
    shutil.copyfile(val_path, OUT / 'validation_selection.jsonl')
    splits = {}
    for split, selected in (('train', train), ('validation', validation)):
        path = OUT / f'{split}_selection.jsonl'
        lengths = [r['sequence_length'] for r in selected]
        splits[split] = {'file': path.name, 'sha256': sha256_file(path), 'n_questions': len(selected),
                         'distribution': distribution(selected),
                         'sequence_length': {'min': min(lengths), 'max': max(lengths), 'mean': sum(lengths) / len(lengths)}}
    evidence = {str(p): sha256_file(p) for p in (RL / 'manifest.json', RL / 'COMPLETE', val_path, rl_file)}
    audit = {'status': 'PASS', 'all_original_training_rows_preserved': True,
             'original_validation_selection_byte_identical': sha256_file(val_path) == sha256_file(OUT / 'validation_selection.jsonl'),
             'train_validation_sample_overlap': 0, 'train_validation_target_overlap': 0,
             'rl_training_target_overlap': 0, 'all_selected_native_tokens_verified': 214000,
             'source_file_hashes_verified': True, 'no_oversampling_or_filtering': True,
             'original_train_source_counts': {key: sources[key]['n_questions'] for key in ORIGINAL},
             'evidence_sha256': evidence}
    write_json(OUT / 'data_audit.json', audit)
    manifest = {'schema': 'joint_sft_stage1_stage2_native_v1', 'created_at': datetime.now(timezone.utc).isoformat(),
                'seed': 20261007, 'max_length': 10000, 'layout': 'plain', 'sources': sources,
                'pad_token_id': first['pad_token_id'], 'tokenizer_files_sha256': first['tokenizer_files_sha256'],
                'domain_counts': domain_counts, 'splits': splits, 'data_audit_sha256': sha256_file(OUT / 'data_audit.json'),
                'validation_policy': previous['validation_policy'],
                'history_policy': 'Preserve all original Stage1 native8k and Stage2 native10k inputs; no new SFT history filter. Only later fixed50k RL has visible history>=51.',
                'mmlu_policy': 'Preserve original Stage1 auxiliary_train 10000 questions; no official test added.',
                'mixing_policy': 'All210000 original questions exactly once per epoch; global deterministic shuffle, then fresh epoch shuffle.',
                'code_sha256': {'scripts/prepare_decider_joint_sft.py': sha256_file(__file__)}}
    write_json(OUT / 'manifest.json', manifest)
    write_json(OUT / 'COMPLETE', {'manifest_sha256': sha256_file(OUT / 'manifest.json')})
    print(json.dumps({'status': 'PASS', 'out': str(OUT), 'n_train': 210000, 'n_validation': 4000,
                      'manifest_sha256': sha256_file(OUT / 'manifest.json')}), flush=True)


if __name__ == '__main__':
    prepare()
