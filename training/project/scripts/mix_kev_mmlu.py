#!/usr/bin/env python3
"""Combine immutable balanced KuaiSAR questions and MMLU auxiliary training MCQs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/kev')]
from kev_usersim.data import iter_jsonl, materialize_request, sha256_file


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def mmlu_request(row, revision):
    question, choices, answer = row['question'], row['choices'], row['answer']
    if (not isinstance(question, str) or not question.strip() or not isinstance(choices, list)
            or len(choices) != 4 or any(not isinstance(c, str) or not c.strip() for c in choices)
            or type(answer) is not int or not 0 <= answer < 4):
        raise ValueError('Invalid four-option MMLU question')
    letters = 'ABCD'
    criteria = dict(zip(letters, choices))
    content_hash = hashlib.sha256(json.dumps([question, choices], ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    index = int(row['source_row_index'])
    state = 'Answer the following multiple-choice question.\n\n' + question
    request = {'state': state, 'questions': {'mmlu_answer': {
        'type': 'choice', 'instructions': 'Which option correctly answers the question?',
        'criteria': criteria, 'label': letters[answer], 'src': 'MMLU/auxiliary_train/answer'}},
        '_meta': {'source': 'MMLU', 'source_family': 'mmlu', 'repo': 'cais/mmlu', 'revision': revision,
                  'split': 'auxiliary_train', 'source_row_index': index, 'example_index': index,
                  'id': f'MMLU/auxiliary_train/{index}', 'group_id': f'MMLU/question/{content_hash}',
                  'question_ids': {'mmlu_answer': 12}, 'record_unit': 'one selected action question',
                  'subject': row.get('subject'), 'content_sha256': content_hash}}
    materialized = materialize_request(request)
    q = materialized['questions'][0]
    if q['label'] != answer or q['keys'] != list(letters):
        raise ValueError('Choice conversion changed correct answer position')
    return request


def validate_mmlu_source(directory):
    directory = Path(directory)
    selection = json.loads((directory / 'selection.json').read_text())
    complete = json.loads((directory / 'COMPLETE').read_text())
    if complete['selection_sha256'] != sha256_file(directory / 'selection.json'):
        raise ValueError('Changed MMLU selection metadata')
    if (selection.get('repo'), selection.get('config'), selection.get('split')) != ('cais/mmlu', 'all', 'auxiliary_train'):
        raise ValueError('MMLU component must come from the official auxiliary training split')
    revision = selection['revision']
    if not revision or sha256_file(directory / 'records.jsonl') != selection['records_sha256']:
        raise ValueError('Missing MMLU revision or changed selected records')
    rows = list(iter_jsonl(directory / 'records.jsonl'))
    for row in rows:
        if (row.get('source_dataset'), row.get('source_config'), row.get('source_split'), row.get('source_revision')) != ('cais/mmlu', 'all', 'auxiliary_train', revision):
            raise ValueError('MMLU row provenance disagrees with pinned auxiliary training source')
    return selection, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kuaisar', type=Path, default=ROOT / 'data/processed/kuaisar_kev_balanced_questions_100k_v1')
    parser.add_argument('--mmlu', type=Path, default=ROOT / 'data/processed/mmlu_auxiliary_10k_v1')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/kev_kuaisar_balanced100k_mmlu10k_v1')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Use a fresh mixture directory')
    for source in (args.kuaisar, args.mmlu):
        if not (source / 'COMPLETE').exists():
            raise ValueError(f'Incomplete component: {source}')
    kuai = json.loads((args.kuaisar / 'manifest.json').read_text())
    if json.loads((args.kuaisar / 'COMPLETE').read_text())['manifest_sha256'] != sha256_file(args.kuaisar / 'manifest.json'):
        raise ValueError('Changed KuaiSAR manifest')
    mmlu, mmlu_rows = validate_mmlu_source(args.mmlu)
    revision = mmlu['revision']
    if len(mmlu_rows) != 10000:
        raise ValueError('Expected exactly 10000 MMLU training questions')
    mmlu_requests = [mmlu_request(row, revision) for row in mmlu_rows]
    answer_counts = Counter(row['answer'] for row in mmlu_rows)
    if {str(i): answer_counts[i] for i in range(4)} != mmlu['selected_answer_counts']:
        raise ValueError('MMLU answer counts disagree with audited selection')
    if len({r['_meta']['content_sha256'] for r in mmlu_requests}) != 10000:
        raise ValueError('Duplicate MMLU question content')
    if len({r['_meta']['source_row_index'] for r in mmlu_requests}) != 10000:
        raise ValueError('Duplicate MMLU source row')
    train_path = args.kuaisar / 'train.jsonl'
    if sha256_file(train_path) != kuai['splits']['train']['sha256']:
        raise ValueError('Changed KuaiSAR training file')
    args.out.mkdir(parents=True)
    write_json(args.out / 'PREPARING.json', {'created_at': datetime.now(timezone.utc).isoformat()})
    offsets, source_rows = [], []
    counts, families = Counter(), Counter()
    digest = hashlib.sha256()
    mmlu_index = 0
    def emit(stream, request, family, source_index):
        if len(request['questions']) != 1 or {'search', 'search_item_related'}.intersection(request['questions']):
            raise ValueError('Mixture expects one non-search question per training record')
        key, question = next(iter(request['questions'].items()))
        counts[(key, str(question['label']))] += 1
        families[family] += 1
        offsets.append(stream.tell())
        source_rows.append((0 if family == 'kuaisar' else 1, source_index))
        payload = (json.dumps(request, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
        stream.write(payload)
        digest.update(payload)
    # Even interleaving makes the file usable without an initial source-only phase.
    # The future trainer should still shuffle question records each epoch.
    total_kuai = kuai['splits']['train']['n_records']
    with (args.out / 'train.jsonl.tmp').open('wb') as stream:
        for index, request in enumerate(iter_jsonl(train_path)):
            emit(stream, request, 'kuaisar', index)
            target_mmlu = (index + 1) * len(mmlu_requests) // total_kuai
            while mmlu_index < target_mmlu:
                emit(stream, mmlu_requests[mmlu_index], 'mmlu', mmlu_index)
                mmlu_index += 1
        if families['kuaisar'] != total_kuai or mmlu_index != 10000:
            raise ValueError('Mixture source counts differ from component manifests')
    (args.out / 'train.jsonl.tmp').replace(args.out / 'train.jsonl')
    np.save(args.out / 'train.offsets.npy', np.asarray(offsets, dtype=np.uint64))
    np.save(args.out / 'train_source_rows.npy', np.asarray(source_rows, dtype=np.int64))
    for key, info in kuai['splits']['train']['labels'].items():
        values = [counts[(key, str(bool(i)))] if key in json.loads((args.kuaisar / 'schema.json').read_text())['binary']
                  else counts[(key, str(i))] for i in range(len(info['class_counts']))]
        if values != info['class_counts']:
            raise ValueError(f'Mixing changed KuaiSAR class counts: {key}')
    heldout = {}
    for split in ('validation', 'calibration', 'test'):
        heldout[split] = kuai['splits'][split]
        for suffix in ('.jsonl', '.offsets.npy', '_indices.npy', '_event_ids.npy', '_unique_event_ids.npy'):
            shutil.copyfile(args.kuaisar / f'{split}{suffix}', args.out / f'{split}{suffix}')
        if sha256_file(args.out / f'{split}.jsonl') != heldout[split]['sha256']:
            raise ValueError('Held-out copy differs from original')
    shutil.copyfile(args.kuaisar / 'natural_priors.json', args.out / 'natural_priors.json')
    shutil.copyfile(args.mmlu / 'selection.json', args.out / 'mmlu_selection.json')
    mmlu_counts = [counts[('mmlu_answer', letter)] for letter in 'ABCD']
    manifest = {'dataset': 'KuaiSAR balanced action questions + MMLU auxiliary_train',
        'version': args.out.name, 'created_at': datetime.now(timezone.utc).isoformat(),
        'components': {'kuaisar': {'directory': str(args.kuaisar.resolve()), 'manifest_sha256': sha256_file(args.kuaisar / 'manifest.json')},
                       'mmlu': {'directory': str(args.mmlu.resolve()), 'selection_sha256': sha256_file(args.mmlu / 'selection.json'),
                                'records_sha256': sha256_file(args.mmlu / 'records.jsonl'), 'repo': 'cais/mmlu', 'revision': revision, 'split': 'auxiliary_train'}},
        'action_keys': kuai['action_keys'] + ['mmlu_answer'], 'excluded_question_keys': kuai['excluded_question_keys'],
        'source_question_ids': {**kuai['source_question_ids'], 'mmlu_answer': 12},
        'ordinal_distribution': kuai.get('ordinal_distribution', 'natural'),
        'kuaisar_selection_policy': kuai['selection_policy'],
        'splits': {'train': {'file': 'train.jsonl', 'sha256': digest.hexdigest(), 'n_records': len(offsets), 'n_questions': len(offsets),
                             'records_by_source': dict(families), 'labels': {**kuai['splits']['train']['labels'],
                                 'mmlu_answer': {'valid': 10000, 'class_counts': mmlu_counts, 'option_keys': list('ABCD')}}}, **heldout},
        'mixing': {'unit': 'one question per training record', 'question_weight': 'equal',
                   'file_order': 'deterministically interleaved in component size ratio',
                   'epoch_order': 'shuffle all question records together at training time',
                   'kuaisar_fraction': families['kuaisar'] / len(offsets), 'mmlu_fraction': 10000 / len(offsets)},
        'training_integration': 'Dataset prepared, not launched. Adapt batching/update counts for single-question records. Use natural_priors.json for KuaiSAR population baselines, not the balanced sample. Evaluate KuaiSAR and MMLU separately; this package adds no MMLU evaluation set.',
        'authorization': 'User explicitly requested 10000 MMLU training questions in this custom run; upstream Kev benchmark MMLU test loader is not used.',
        'code_sha256': {str(Path(__file__).relative_to(ROOT)): sha256_file(__file__)}}
    write_json(args.out / 'manifest.json', manifest)
    lines = ['# Kev：均衡 KuaiSAR + MMLU 训练数据', '',
             f"共 {len(offsets):,} 个训练问题：KuaiSAR {families['kuaisar']:,}，MMLU auxiliary_train 10,000。", '',
             '| 任务 | 问题数 | 分布 |', '|---|---:|---|']
    for key, info in kuai['splits']['train']['labels'].items():
        ordinal_description = ('各档均匀整数配额：' if kuai.get('ordinal_distribution', 'natural') == 'uniform'
                               else '各档保持原训练池自然比例：')
        distribution = (f"正例 {info['class_counts'][1]} / 负例 {info['class_counts'][0]}" if len(info['class_counts']) == 2 else ordinal_description + ', '.join(map(str, info['class_counts'])))
        lines.append(f"| {key} | {info['valid']:,} | {distribution} |")
    lines += [f"| MMLU 四选一 | 10,000 | A/B/C/D 正确答案计数：{', '.join(map(str, mmlu_counts))} |", '',
              '搜索及相关搜索预测题已删除。MMLU保留原问题、四个选项和正确答案，转成 Kev Choice 监督格式；只来自官方 auxiliary_train，不使用 MMLU test/dev/validation 凑数。', '',
              f"按问题数 KuaiSAR 占 {families['kuaisar']/len(offsets):.2%}，MMLU 占 {10000/len(offsets):.2%}；每条训练记录一个问题，可用相同 CE 权重。推荐下一轮跨来源统一打乱。", '',
              'KuaiSAR 验证、校准、测试沿用均衡组件中保留真实分布的版本，只去掉搜索题；本包没有添加MMLU评测集。', '',
              '当前训练没有切换。新一轮需按问题记录重新设置批次/步数，并读取自然先验做概率校准与基线评测。', '',
              '[完整配置与校验信息](manifest.json) · [MMLU 来源与选样](mmlu_selection.json)', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(args.out / 'COMPLETE', {'finished_at': datetime.now(timezone.utc).isoformat(), 'manifest_sha256': sha256_file(args.out / 'manifest.json')})
    (args.out / 'PREPARING.json').unlink()
    print(json.dumps({'event': 'complete', 'out': str(args.out), 'records': len(offsets), 'sources': dict(families), 'mmlu_answer_counts': mmlu_counts}), flush=True)


if __name__ == '__main__':
    main()
