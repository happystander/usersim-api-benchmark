#!/usr/bin/env python3
"""Select 5,000 new balanced auxiliary MMLU questions, excluding prior exposure."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from prepare_mmlu_auxiliary_subset import content_key, normalize, validate
from prepare_decider_mixed_hist20_distill import mmlu_sources
from decider_usersim.data import sha256_file, write_tokenized_split

OUT = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006/mmlu'


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def strong_key(row):
    return json.dumps([norm(row['question']), sorted(norm(c) for c in row['choices'])], ensure_ascii=False)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def mmlu_request(row, revision):
    """Original Stage1 request format, validated by the native Decider encoder."""
    if validate(row):
        raise ValueError('Invalid original four-option MMLU row')
    question, choices, answer = row['question'], row['choices'], row['answer']
    index = row['source_row_index']
    content_hash = hashlib.sha256(json.dumps([question, choices], ensure_ascii=False,
                                          separators=(',', ':')).encode()).hexdigest()
    return {'state': 'Answer the following multiple-choice question.\n\n' + question,
            'questions': {'mmlu_answer': {'type': 'choice',
                'instructions': 'Which option correctly answers the question?',
                'criteria': dict(zip('ABCD', choices)), 'label': 'ABCD'[answer],
                'src': 'MMLU/auxiliary_train/answer'}},
            '_meta': {'source': 'MMLU', 'source_family': 'mmlu', 'repo': 'cais/mmlu',
                'revision': revision, 'split': 'auxiliary_train', 'source_row_index': index,
                'example_index': index, 'id': f'MMLU/auxiliary_train/{index}',
                'group_id': f'MMLU/question/{content_hash}', 'question_ids': {'mmlu_answer': 12},
                'record_unit': 'one selected action question', 'subject': row.get('subject'),
                'content_sha256': content_hash}}


def build(out=OUT, seed=20261006):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a new immutable MMLU component directory')
    sources = mmlu_sources(ROOT / 'data/processed/decider_mixed_kuaisar100k_movielens100k_mmluall_hist20_v1/source_mmlu')
    old = ROOT / 'data/processed/mmlu_auxiliary_10k_v1'
    old_complete = json.loads((old / 'COMPLETE').read_text())
    if sha256_file(old / 'records.jsonl') != old_complete['records_sha256']:
        raise ValueError('Prior MMLU training records changed')
    previous = [json.loads(line) for line in (old / 'records.jsonl').open()]
    excluded_questions = {norm(row['question']) for row in previous}
    excluded_content = {strong_key(row) for row in previous}
    previous_indices = {row['source_row_index'] for row in previous}
    evaluation_paths = sorted((ROOT / 'data/processed/decider_general_benchmarks_v1').glob('*.jsonl'))
    for path in evaluation_paths:
        for line in path.open():
            row = json.loads(line)
            excluded_questions.add(norm(row['question']))
            excluded_content.add(strong_key({'question': row['question'], 'choices': row['options']}))
    for split in ('dev', 'validation', 'test'):
        for row in pq.read_table(sources[split]['path']).to_pylist():
            excluded_questions.add(norm(row['question'])); excluded_content.add(strong_key(row))
    raw = pq.read_table(sources['auxiliary_train']['path']).to_pylist()
    groups = defaultdict(list); rejected = Counter()
    for index, row in enumerate(raw):
        reason = validate(row)
        if reason:
            rejected[reason] += 1; continue
        groups[content_key(row)].append(index)
    pools = defaultdict(list); unique_strong = set()
    for key, indices in sorted(groups.items()):
        if len({normalize(raw[i]['choices'][raw[i]['answer']]) for i in indices}) != 1:
            rejected['conflicting_answer_rows'] += len(indices); continue
        index = indices[0]; row = raw[index]; strong = strong_key(row)
        if any(i in previous_indices for i in indices) or norm(row['question']) in excluded_questions or strong in excluded_content:
            rejected['previous_training_or_eval_content'] += len(indices); continue
        if strong in unique_strong:
            rejected['strong_normalized_duplicate'] += len(indices); continue
        unique_strong.add(strong)
        pools[row['answer']].append({'source_row_index': index, **row, 'content_sha256': key,
                                    'duplicate_source_row_indices': indices})
        rejected['redundant_source_copies'] += len(indices) - 1
    chosen = []
    for gold in range(4):
        ordered = sorted(pools[gold], key=lambda row: hashlib.sha256(
            f"{seed}|new-stage3-mmlu|{row['content_sha256']}".encode()).hexdigest())
        if len(ordered) < 1250:
            raise ValueError('Insufficient new MMLU class capacity')
        chosen.extend(ordered[:1250])
    chosen.sort(key=lambda row: hashlib.sha256(f"{seed}|shuffle|{row['content_sha256']}".encode()).hexdigest())
    if len({strong_key(row) for row in chosen}) != 5000:
        raise ValueError('New MMLU content duplicates')
    revision = 'c30699e8356da336a370243923dbaf21066bb9fe'
    out.mkdir(parents=True)
    for row in chosen:
        row.update(source_dataset='cais/mmlu', source_config='all', source_split='auxiliary_train', source_revision=revision)
    with (out / 'records.jsonl').open('w') as handle:
        for row in chosen:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    tokpath = ROOT / 'data/models/decider_2b_v8'
    tokenizer = AutoTokenizer.from_pretrained(tokpath, local_files_only=True)
    requests = [mmlu_request(row, revision) for row in chosen]
    split = write_tokenized_split(requests, out, 'train', tokenizer, max_length=10000,
                batch_size=64, single_question=True, expected_records=5000, expected_questions=5000)
    if split['context']['rows_truncated']:
        raise ValueError('MMLU must never be truncated')
    audit = {'status': 'PASS', 'source': 'official auxiliary_train only', 'n_selected': 5000,
             'class_counts': [1250] * 4, 'candidate_class_counts': [len(pools[i]) for i in range(4)],
             'selected_raw_indices': [r['source_row_index'] for r in chosen], 'rejected_rows': dict(rejected),
             'new_relative_to_prior_auxiliary10k': True, 'prior_training_exact_content_overlap': 0,
             'eval_question_stem_overlap': 0, 'eval_normalized_mcq_overlap': 0,
             'fresh_targets_excluded_from_prior_training': True, 'no_replacement': True,
             'original_option_order_preserved': True, 'mmlu_official_test_in_training': False,
             'history_requirement': 'not applicable to knowledge MCQs',
             'sources': sources, 'previous_training_records_sha256': sha256_file(old / 'records.jsonl'),
             'evaluation_files_sha256': {str(p): sha256_file(p) for p in evaluation_paths},
             'normalization': 'NFKC, casefold, whitespace; exclude identical stems and sorted-option MCQs',
             'limitations': ['No semantic near-duplicate or upstream pretraining-exposure guarantee',
                            'Auxiliary subject fields are empty; no invented 57-subject labels'],
             'builder_sha256': sha256_file(__file__)}
    write(out / 'data_audit.json', audit)
    old_native = json.loads((ROOT / 'data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v2_uniform/manifest.json').read_text())
    manifest = {'dataset': 'Fresh additional MMLU auxiliary 5k, balanced canonical options',
                'created_at': datetime.now(timezone.utc).isoformat(), 'max_length': 10000, 'layout': 'plain',
                'pad_token_id': tokenizer.pad_token_id, 'tokenizer_files_sha256': old_native['tokenizer_files_sha256'],
                'splits': {'train': split}, 'source_records_sha256': sha256_file(out / 'records.jsonl'),
                'data_audit_sha256': sha256_file(out / 'data_audit.json'), 'seed': seed,
                'code_sha256': {n: sha256_file(ROOT / n) for n in ['scripts/prepare_decider_stage3_new_mmlu.py',
                    'scripts/prepare_mmlu_auxiliary_subset.py', 'src/decider_usersim/data.py']}}
    for name, expected in manifest['tokenizer_files_sha256'].items():
        if sha256_file(tokpath / name) != expected:
            raise ValueError('Tokenizer provenance mismatch')
    write(out / 'manifest.json', manifest)
    write(out / 'COMPLETE', {'manifest_sha256': sha256_file(out / 'manifest.json')})
    print(json.dumps({'status': 'PASS', 'n': 5000, 'counts': [1250] * 4,
                      'new_candidate_counts': audit['candidate_class_counts'], 'manifest_sha256': sha256_file(out / 'manifest.json')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT); p.add_argument('--seed', type=int, default=20261006)
    args = p.parse_args(); build(args.out, args.seed)
