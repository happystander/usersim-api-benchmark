#!/usr/bin/env python3
"""Prepare a separate question-balanced KuaiSAR export without changing a run."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from kev_usersim.balancing import proportional_quotas, stratified_select, uniform_quotas
from kev_usersim.data import KuaiSARSource, iter_jsonl, sha256_file

EXCLUDED = {'search', 'search_item_related'}
ACTIVITY_EDGES = [5, 10, 20, 50, 100, 200, 500]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')


def user_summary(users):
    _, counts = np.unique(users, return_counts=True)
    return {'n_users': len(counts), 'max_questions_per_user': int(counts.max()) if len(counts) else 0,
            'max_user_share': float(counts.max() / counts.sum()) if len(counts) else None,
            'top10_user_share': float(np.sort(counts)[-10:].sum() / counts.sum()) if len(counts) else None}


def filter_request(request, keys, single=False):
    """Preserve source identities/history and expose only selected valid questions."""
    keys = list(keys)
    if not keys or EXCLUDED.intersection(keys) or any(k not in request['questions'] for k in keys):
        raise ValueError('Requested question is excluded, missing or empty')
    meta = dict(request['_meta'])
    meta['question_ids'] = {k: meta['question_ids'][k] for k in keys}
    if single:
        if len(keys) != 1:
            raise ValueError('Balanced training records contain exactly one question')
        meta['id'] += '/question/' + keys[0]
        meta['record_unit'] = 'one selected action question'
    return {'state': request['state'], 'questions': {k: request['questions'][k] for k in keys}, '_meta': meta}


def export_requests(rows, out, split, questions):
    offsets, indices, events, histories = [], [], [], []
    counts = {key: Counter() for key in questions}
    users, identities = set(), set()
    path = out / f'{split}.jsonl'
    digest = hashlib.sha256()
    with path.with_suffix('.jsonl.tmp').open('wb') as stream:
        for request in rows:
            meta = request['_meta']
            offsets.append(stream.tell())
            indices.append(meta['example_index'])
            events.append(meta['event_id'])
            histories.append(meta['history_count'])
            users.add(meta['user_id'])
            for key, question in request['questions'].items():
                identity = (meta['event_id'], key)
                if identity in identities:
                    raise ValueError(f'Duplicate exposure/action question: {identity}')
                identities.add(identity)
                counts[key][int(question['label'])] += 1
            payload = (json.dumps(request, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
            stream.write(payload)
            digest.update(payload)
            if len(offsets) % 5000 == 0:
                print(json.dumps({'event': 'export_progress', 'split': split, 'records': len(offsets)}), flush=True)
    if not offsets:
        raise ValueError('Empty split')
    path.with_suffix('.jsonl.tmp').replace(path)
    np.save(out / f'{split}.offsets.npy', np.asarray(offsets, dtype=np.uint64))
    np.save(out / f'{split}_indices.npy', np.asarray(indices, dtype=np.int64))
    np.save(out / f'{split}_event_ids.npy', np.asarray(events, dtype=np.int64))
    unique_events = np.unique(events)
    np.save(out / f'{split}_unique_event_ids.npy', unique_events)
    labels = {}
    for key, question in questions.items():
        size = 2 if question['type'] == 'noul' else len(question['criteria'])
        labels[key] = {'valid': sum(counts[key].values()),
                       'class_counts': [counts[key][i] for i in range(size)]}
    return {'file': path.name, 'sha256': digest.hexdigest(), 'bytes': path.stat().st_size,
            'n_records': len(offsets), 'n_exposures': len(unique_events), 'n_questions': len(identities),
            'n_users': len(users), 'labels': labels,
            'indices_sha256': sha256_file(out / f'{split}_indices.npy'),
            'event_ids_sha256': sha256_file(out / f'{split}_event_ids.npy'),
            'history_count_min': min(histories), 'history_count_max': max(histories),
            'history_count_mean_per_record': float(np.mean(histories))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/processed/kuaisar_temporal_v1')
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/processed/kuaisar_kev_10k_v1')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/kuaisar_kev_balanced_questions_100k_v1')
    parser.add_argument('--binary-per-action', type=int, default=10000)
    parser.add_argument('--ordinal-per-action', type=int, default=10000)
    parser.add_argument('--ordinal-distribution', choices=('natural', 'uniform'), default='natural',
                        help='Ordinal class quotas; uniform differs by at most one and never resamples')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.binary_per_action <= 0 or args.binary_per_action % 2 or args.ordinal_per_action < 0:
        parser.error('Binary count must be positive and even; ordinal count must be nonnegative')
    if args.out.exists():
        raise FileExistsError('Use a new version directory; existing data is never replaced')
    source_manifest = json.loads((args.source / 'manifest.json').read_text())
    reference_manifest = json.loads((args.reference / 'manifest.json').read_text())
    source_hash = sha256_file(args.source / 'manifest.json')
    if reference_manifest['source_manifest_sha256'] != source_hash:
        raise ValueError('Held-out reference and training source differ')
    schema = json.loads((args.source / 'schema.json').read_text())
    questions = json.loads((args.source / 'questions.json').read_text())
    keys = [k for k in source_manifest['action_keys'] if k not in EXCLUDED]
    if args.ordinal_per_action == 0:
        keys = [k for k in keys if k in schema['binary']]
    questions = {k: questions[k] for k in keys}
    args.out.mkdir(parents=True)
    write_json(args.out / 'PREPARING.json', {'created_at': datetime.now(timezone.utc).isoformat(),
                                            'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
    selection_dir = args.out / 'selection'
    selection_dir.mkdir()
    targets = np.load(args.source / 'train_targets.npy', mmap_mode='r')
    if sha256_file(args.source / 'train_targets.npy') != source_manifest['splits']['train']['targets_sha256']:
        raise ValueError('Changed training target file')
    events = np.asarray(targets[:, 0])
    labels = np.load(args.source / 'labels.npy', mmap_mode='r')[events]
    dates = np.load(args.source / 'date.npy', mmap_mode='r')[events]
    users = np.load(args.source / 'user_id.npy', mmap_mode='r')[events]
    unique_dates, date_ids = np.unique(dates, return_inverse=True)
    _, user_ids, user_counts = np.unique(users, return_inverse=True, return_counts=True)
    activity = np.searchsorted(ACTIVITY_EDGES, user_counts[user_ids], side='right')
    strata = date_ids * (len(ACTIVITY_EDGES) + 1) + activity
    del user_ids, activity, date_ids
    by_event = defaultdict(list)
    selections, priors = {}, {}
    for key in keys:
        qid = source_manifest['action_keys'].index(key)
        column = labels[:, qid]
        nclasses = 2 if key in schema['binary'] else len(questions[key]['criteria'])
        pool_counts = np.bincount(column[column >= 0], minlength=nclasses)
        if key in schema['binary']:
            quotas = np.array([args.binary_per_action // 2] * 2)
        else:
            quota_function = uniform_quotas if args.ordinal_distribution == 'uniform' else proportional_quotas
            quotas = quota_function(pool_counts, args.ordinal_per_action)
        parts, audits = [], []
        for label, count in enumerate(quotas):
            pool = np.flatnonzero(column == label)
            chosen, audit = stratified_select(pool, strata[pool], events[pool], int(count),
                                              seed=args.seed + 97 * qid + label)
            assert np.all(column[chosen] == label)
            audit.update(label=label, pool_users=user_summary(users[pool]), selected_users=user_summary(users[chosen]))
            parts.append(chosen)
            audits.append(audit)
        selected = np.sort(np.concatenate(parts))
        assert len(np.unique(selected)) == int(quotas.sum())
        np.save(selection_dir / f'{key}_indices.npy', selected)
        np.save(selection_dir / f'{key}_event_ids.npy', events[selected])
        for index in selected:
            by_event[int(index)].append(key)
        selections[key] = {'pool_class_counts': pool_counts.tolist(), 'selected_class_counts': quotas.tolist(),
                           'missing_in_pool': int(np.count_nonzero(column < 0)),
                           'indices_sha256': sha256_file(selection_dir / f'{key}_indices.npy'),
                           'selected_users': user_summary(users[selected]), 'classes': audits}
        priors[key] = {'natural_class_counts': pool_counts.tolist(),
                      'natural_class_probabilities': (pool_counts / pool_counts.sum()).tolist(),
                      'sampled_class_probabilities': (quotas / quotas.sum()).tolist()}
        print(json.dumps({'event': 'selected_action', 'action': key, 'class_counts': quotas.tolist(),
                          'users': selections[key]['selected_users']['n_users']}), flush=True)
    write_json(args.out / 'selection.json', {'method': 'per-action/class deterministic date/activity stratified selection',
               'source_manifest_sha256': source_hash, 'seed': args.seed, 'uses_rng': False,
               'without_replacement_within_action': True, 'date_values': unique_dates.tolist(),
               'activity_edges': ACTIVITY_EDGES, 'stratum_encoding': 'date_index * 8 + activity_bin',
               'ordinal_distribution': args.ordinal_distribution,
               'actions': selections})
    write_json(args.out / 'natural_priors.json', priors)
    print(json.dumps({'event': 'loading_source_history', 'unique_train_exposures': len(by_event)}), flush=True)
    source = KuaiSARSource(args.source)
    def training_rows():
        for index in sorted(by_event):
            request = source.request('train', index)
            for key in by_event[index]:
                yield filter_request(request, [key], single=True)
    splits = {'train': export_requests(training_rows(), args.out, 'train', questions)}
    for key in keys:
        assert splits['train']['labels'][key]['class_counts'] == selections[key]['selected_class_counts']
    seen = set(map(int, np.load(args.out / 'train_unique_event_ids.npy')))
    heldout_reference = {}
    for split in ('validation', 'calibration', 'test'):
        path = args.reference / f'{split}.jsonl'
        if sha256_file(path) != reference_manifest['splits'][split]['sha256']:
            raise ValueError(f'Changed held-out reference: {split}')
        rows = (filter_request(row, [k for k in row['questions'] if k in keys]) for row in iter_jsonl(path))
        info = export_requests(rows, args.out, split, questions)
        old = reference_manifest['splits'][split]
        assert info['n_exposures'] == old['n_exposures']
        for key in keys:
            assert info['labels'][key]['class_counts'] == old['labels'][key]['class_counts']
        selected_events = set(map(int, np.load(args.out / f'{split}_unique_event_ids.npy')))
        if seen.intersection(selected_events):
            raise ValueError('Target-event overlap across temporal splits')
        seen.update(selected_events)
        splits[split] = info
        heldout_reference[split] = {'path': str(path.resolve()), 'sha256': old['sha256'],
                                   'same_exposures_states_and_retained_labels': True}
    filtered_schema = {**schema, 'binary': {k: v for k, v in schema['binary'].items() if k in keys},
                       'ordinal': {k: v for k, v in schema['ordinal'].items() if k in keys}}
    write_json(args.out / 'schema.json', filtered_schema)
    write_json(args.out / 'questions.json', questions)
    manifest = {'dataset': 'KuaiSAR', 'version': args.out.name, 'created_at': datetime.now(timezone.utc).isoformat(),
                'source_directory': str(args.source.resolve()), 'source_manifest_sha256': source_hash,
                'action_keys': keys, 'excluded_question_keys': sorted(EXCLUDED),
                'source_question_ids': {k: source_manifest['action_keys'].index(k) for k in keys},
                'splits': splits, 'heldout_reference': heldout_reference, 'history_max': 64,
                'record_policy': 'Train: one selected question per record, equal question loss; heldout: retained questions grouped by original exposure.',
                'ordinal_distribution': args.ordinal_distribution,
                'selection_policy': 'Each binary action has 50% positives; preserve class-conditional date/activity strata with integer quotas. ' +
                                    ('Ordinal classes have uniform integer quotas; remainder goes to earlier class indices, with no replacement.'
                                     if args.ordinal_distribution == 'uniform' else 'Ordinal classes retain natural training proportions.'),
                'state_policy': 'Original strictly-past history and candidate renderer; historical search feedback retained as observed context, search prediction questions excluded.',
                'training_integration': 'Data prepared only; no running training changed. A future trainer must batch question records efficiently and use natural_priors.json for population baselines/calibration instead of inferring priors from the resampled event list. Existing launcher still points to the old dataset.',
                'limitations': ['Balanced raw probabilities are not natural event probabilities; assess prior correction/calibration on the unchanged calibration split.',
                               'Class-conditional strata are preserved approximately to integer rounding; full joint label distribution is deliberately not preserved.',
                               'Same exposure may contribute different action questions, never duplicate the same event/action pair.',
                               'No hard per-user cap; user concentration is audited per action/class.',
                               'Source tab is a constant placeholder and is not a meaningful sampling dimension.',
                               'Missing labels never become negative samples.'],
                'leakage_checks': source_manifest['leakage_checks'],
                'code_sha256': {str(Path(__file__).relative_to(ROOT)): sha256_file(__file__),
                                'src/kev_usersim/balancing.py': sha256_file(ROOT / 'src/kev_usersim/balancing.py'),
                                'src/kev_usersim/data.py': sha256_file(ROOT / 'src/kev_usersim/data.py')}}
    write_json(args.out / 'manifest.json', manifest)
    lines = ['# KuaiSAR 按动作均衡的问题数据集', '',
             f"训练集：{splits['train']['n_questions']:,} 个问题，来自 {splits['train']['n_exposures']:,} 个不同曝光、{splits['train']['n_users']:,} 位用户。每条训练记录只有一个问题，避免曝光内问题数改变各题损失权重。", '',
             '| 动作 | 全训练池正例 | 新训练正例 | 新训练负例 | 正例比例 |', '|---|---:|---:|---:|---:|']
    for key in keys:
        if key in schema['binary']:
            a = selections[key]
            lines.append(f"| {key} | {a['pool_class_counts'][1]:,} | {a['selected_class_counts'][1]:,} | {a['selected_class_counts'][0]:,} | 50% |")
    ordinal_description = ('两个观看分档任务按类别均匀分配整数配额，余数依原类别顺序分配，任意两档最多差1条；各类别内仍匹配原始日期与用户活跃度分布。'
                           if args.ordinal_distribution == 'uniform' else '两个观看分档任务按原训练池各档比例分别选择，未改成六档均匀。')
    for key in keys:
        if key in schema['ordinal']:
            lines += ['', f'## {key}', '', '| 类别 | 原训练池数量 | 新训练数量 | 新训练比例 |', '|---|---:|---:|---:|']
            selected_counts = selections[key]['selected_class_counts']
            for label, count in enumerate(selected_counts):
                lines.append(f"| {label}: {questions[key]['criteria'][label]} | {selections[key]['pool_class_counts'][label]:,} | {count:,} | {count / sum(selected_counts):.2%} |")
    lines += ['', '搜索和相关搜索预测题已从所有 split 去掉；历史中真实发生过的搜索记录仍是上下文。' + ordinal_description, '',
              '从完整 temporal train 池选取，不在原 1 万曝光内反复复制稀有正例。各动作、各类别内按日期和用户训练活跃度联合层定配额，再按稳定事件哈希选取；每个 event/action 只出现一次，不使用验证、校准、测试标签选训练数据。', '',
              '验证、校准、测试保留原曝光、历史和保留动作的真实标签分布，只删除搜索相关问题。均衡后的原始 softmax 不直接代表自然发生概率；自然先验见 natural_priors.json，后续在独立 calibration 上校准并选阈值。', '',
              '数据已准备，当前训练不切换。下一轮需按问题数量设置批次/更新步数，并使用自然先验计算基线；不能直接沿用旧“每步 8 条多问题曝光”的训练规模。', '',
              '| Split | 记录数 | 不同曝光 | 问题数 |', '|---|---:|---:|---:|']
    for split, info in splits.items():
        lines.append(f"| {split} | {info['n_records']:,} | {info['n_exposures']:,} | {info['n_questions']:,} |")
    lines += ['', '详细类条件分层配额、用户覆盖/集中度、文件哈希见 selection.json 和 manifest.json。', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    write_json(args.out / 'COMPLETE', {'finished_at': datetime.now(timezone.utc).isoformat(),
                                     'manifest_sha256': sha256_file(args.out / 'manifest.json')})
    (args.out / 'PREPARING.json').unlink()
    print(json.dumps({'event': 'complete', 'out': str(args.out), 'splits': {k: {m: v[m] for m in ('n_records', 'n_exposures', 'n_questions')} for k, v in splits.items()}}), flush=True)


if __name__ == '__main__':
    main()
