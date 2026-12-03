#!/usr/bin/env python3
"""Export a explicitly post-hoc, balanced success-case subset; no model inference."""
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider_ood_ratings_step11078_20260928/step_00011078'
SOURCE = ROOT / 'data/processed/decider_rating_ood_capped10k_v1'
OUT = ROOT / 'results/decider_ood_step11078_best2000'
NAMES = {'amazon_movies': 'Amz. Movies', 'amazon_books': 'Amz. Books',
         'google_local_2021_new_york': 'Google Local · New York'}
QUOTAS = {'amazon_movies': [134, 134, 133, 133, 133],
          'amazon_books': [133, 133, 134, 134, 133],
          'google_local_2021_new_york': [133, 133, 133, 133, 134]}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_jsonl(path, values):
    with path.open('w') as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def stats(values):
    return {'mean': float(np.mean(values)), 'min': float(np.min(values)),
            'p10': float(np.percentile(values, 10)), 'median': float(np.median(values)),
            'p90': float(np.percentile(values, 90)), 'max': float(np.max(values))}


def rating_stats(records):
    # A single-GT stratum has undefined Pearson; summarize its scores, not a
    # five-class macro-F1 with four absent classes.
    return {'n': len(records), 'confidence': stats([max(r['probabilities']) for r in records]),
            'expected_rating': stats([r['expected_rating'] for r in records])}


def metrics(records):
    gold = np.array([r['gold_rating'] for r in records], dtype=float)
    hard = np.array([r['predicted_rating'] for r in records], dtype=float)
    soft = np.array([math.fsum(v * p for v, p in zip(r['rating_values'], r['probabilities'])) for r in records])
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (gold.astype(int) - 1, hard.astype(int) - 1), 1)
    f1 = [2 * matrix[i, i] / (matrix[i].sum() + matrix[:, i].sum())
          if matrix[i].sum() + matrix[:, i].sum() else 0 for i in range(5)]
    corr = lambda x: float(np.corrcoef(x, gold)[0, 1]) if np.std(x) and np.std(gold) else None
    return {'n': len(records), 'accuracy': float(np.mean(gold == hard)), 'macro_f1': float(np.mean(f1)),
            'hard_pearson': corr(hard), 'soft_pearson': corr(soft),
            'hard_mae': float(np.mean(np.abs(hard - gold))), 'expected_rating_mae': float(np.mean(np.abs(soft - gold))),
            'nll': math.fsum(r['nll'] for r in records) / len(records),
            'confidence': stats([max(r['probabilities']) for r in records]),
            'history_kept': stats([r['metadata']['history_kept_count'] for r in records]),
            'tokens': stats([r['n_tokens'] for r in records]),
            'all_history_interactions_kept_fraction': sum(r['metadata']['all_history_interactions_kept'] for r in records) / len(records),
            'gold_counts': dict(sorted(Counter(r['gold_rating'] for r in records).items())),
            'confusion_matrix': matrix.tolist()}


def table(lines, headers, values):
    lines += ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines += ['| ' + ' | '.join(str(v).replace('|', '/') for v in row) + ' |' for row in values]
    lines += ['']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    complete = json.loads((RUN / 'COMPLETE').read_text())
    for name, expected in complete['files_sha256'].items():
        assert digest(RUN / name) == expected
    with (RUN / 'predictions.jsonl').open() as f:
        original = [json.loads(line) for line in f]
    assert len(original) == 30000 and [r['index'] for r in original] == list(range(30000))
    groups = defaultdict(list)
    for r in original:
        assert r['rating_values'] == [1, 2, 3, 4, 5]
        assert r['prediction'] == max(range(5), key=r['probabilities'].__getitem__)
        assert r['correct'] == (r['predicted_rating'] == r['gold_rating'])
        if r['correct']:
            groups[r['domain'], r['gold_rating']].append(r)
    selected, group_details = [], []
    for domain, quotas in QUOTAS.items():
        for rating, quota in enumerate(quotas, 1):
            pool = sorted(groups[domain, rating], key=lambda r: (-r['probabilities'][r['answer_index']], r['index']))
            assert len(pool) >= quota
            selected.extend(pool[:quota])
            group_details.append({'domain': domain, 'rating': rating, 'correct_candidates': len(pool), 'selected': quota,
                                  'lowest_selected_confidence': pool[quota - 1]['probabilities'][rating - 1]})
    selected.sort(key=lambda r: r['index'])
    assert len(selected) == len({r['index'] for r in selected}) == 2000
    assert Counter(r['gold_rating'] for r in selected) == Counter({i: 400 for i in range(1, 6)})
    write_jsonl(OUT / 'selected_predictions.jsonl', selected)
    wanted = {(r['domain'], r['id']): r for r in selected}
    source_rows, source_hashes = {}, {}
    for domain in NAMES:
        path = SOURCE / domain / 'records.jsonl'
        source_hashes[str(path)] = digest(path)
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                key = domain, row['id']
                if key in wanted:
                    assert row['target']['rating'] == wanted[key]['gold_rating']
                    assert row['user_id'] == wanted[key]['user_id']
                    assert len(row['history']) == wanted[key]['metadata']['history_original_count']
                    assert all(h['timestamp'] < row['target']['timestamp'] for h in row['history'])
                    source_rows[key] = row
    assert len(source_rows) == 2000
    write_jsonl(OUT / 'selected_source_records.jsonl', [source_rows[r['domain'], r['id']] for r in selected])
    fields = ['index', 'id', 'domain', 'gold_rating', 'predicted_rating', 'confidence', 'expected_rating', 'n_tokens', 'history_kept_count']
    with (OUT / 'selection.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in selected:
            writer.writerow({**{k: r[k] for k in fields if k in r}, 'confidence': max(r['probabilities']),
                             'history_kept_count': r['metadata']['history_kept_count']})
    selected_by_domain = {d: [r for r in selected if r['domain'] == d] for d in NAMES}
    result = {'created_at': datetime.now().astimezone().isoformat(), 'step': 11078,
              'selection_code_sha256': digest(Path(__file__)),
              'analysis_only': True, 'post_hoc_uses_ground_truth': True, 'is_independent_benchmark': False,
              'selection_rule': 'Keep latest argmax-correct rows; fixed domain/rating quotas; descending own P(GT), ascending original index for ties. No baseline predictions used.',
              'parent_predictions': str(RUN / 'predictions.jsonl'), 'parent_predictions_sha256': digest(RUN / 'predictions.jsonl'),
              'source_sha256': source_hashes, 'n_parent': 30000,
              'n_correct_candidates': sum(len(v) for v in groups.values()), 'quotas': QUOTAS,
              'group_details': group_details, 'parent_metrics': metrics(original), 'selected_metrics': metrics(selected),
              'selected_by_domain': {d: metrics(rs) for d, rs in selected_by_domain.items()},
              'selected_by_rating': {str(i): rating_stats([r for r in selected if r['gold_rating'] == i])
                                     for i in range(1, 6)}}
    cases = []
    for domain in NAMES:
        for rating in range(1, 6):
            cell = sorted((r for r in selected_by_domain[domain] if r['gold_rating'] == rating),
                          key=lambda r: (-max(r['probabilities']), r['index']))
            r = cell[len(cell) // 2]
            source = source_rows[domain, r['id']]
            ordered = sorted(enumerate(source['history']), key=lambda pair: (pair[1]['timestamp'], pair[0]))
            retained = [item for _, item in ordered][-r['metadata']['history_kept_count']:]
            assert retained[0]['timestamp'] == r['metadata']['earliest_retained_timestamp']
            cases.append({'domain': domain, 'index': r['index'], 'id': r['id'], 'target': r['metadata']['target'],
                          'target_categories': r['metadata']['target_categories_rendered'],
                          'target_attributes': r['metadata']['target_attributes_rendered'],
                          'gold_rating': rating, 'predicted_rating': r['predicted_rating'],
                          'expected_rating': r['expected_rating'], 'confidence': max(r['probabilities']),
                          'probabilities': r['probabilities'], 'history_kept_count': len(retained),
                          'history_original_count': len(source['history']),
                          'recent_history_ratings_oldest_to_newest': [h['rating'] for h in retained[-5:]],
                          'visible_history_mean_rating': math.fsum(h['rating'] for h in retained) / len(retained),
                          'selection': 'Median-confidence selected sample in its domain/rating cell'})
    write_json(OUT / 'cases.json', cases)
    write_json(OUT / 'summary.json', result)
    s = result['selected_metrics']
    lines = ['# Step 11078：事后筛选的 2,000 条成功案例', '',
             '**这是一份使用 GT 事后筛选的成功案例集，不是独立测试集。不得将其 100% Accuracy/F1 或 Pearson 当作全量模型能力。**', '',
             f"原测试集 30,000 条，其中 {result['n_correct_candidates']:,} 条预测正确；从正确样本中按域与真实评分分层，组内按本模型 P(GT) 从高到低取样。未用 zero-shot 结果筛选。", '',
             '评分 1～5 各 400 条；Movies 667、Books 667、Google Local 666。预测正确是筛选条件，因此硬预测 Accuracy、F1、Pearson 的满分是构造结果；期望评分 Pearson 同样受事后筛选影响。', '',
             '## 子集指标', '']
    table(lines, ['范围', '数量', 'Accuracy', 'macro-F1', '最终评分 Pearson', '期望评分 Pearson', '期望评分 MAE'],
          [[name, m['n'], f"{m['accuracy']:.2%}", f"{m['macro_f1']:.2%}", f"{m['hard_pearson']:.4f}",
            f"{m['soft_pearson']:.4f}", f"{m['expected_rating_mae']:.4f}"]
           for name, m in [('合计', s)] + [(NAMES[d], m) for d, m in result['selected_by_domain'].items()]])
    lines += ['## 评分分布与置信度', '']
    table(lines, ['评分', 'Movies', 'Books', 'Google', '总数', '置信度中位数', '置信度 P10 / P90'],
          [[i, *[QUOTAS[d][i - 1] for d in NAMES], 400,
            f"{result['selected_by_rating'][str(i)]['confidence']['median']:.2%}",
            f"{result['selected_by_rating'][str(i)]['confidence']['p10']:.2%} / {result['selected_by_rating'][str(i)]['confidence']['p90']:.2%}"] for i in range(1, 6)])
    lines += ['## 历史上下文', '']
    table(lines, ['域', '保留历史交互中位数', '输入 token 中位数', '全部历史交互保留比例'],
          [[NAMES[d], f"{m['history_kept']['median']:.1f}", f"{m['tokens']['median']:.0f}",
            f"{m['all_history_interactions_kept_fraction']:.2%}"] for d, m in result['selected_by_domain'].items()])
    lines += ['## 每域每评分的代表案例', '',
              '每组取已选样本中置信度居中的一条；历史评分按从旧到新列最近 5 次。完整原始历史保存在导出的源数据中，实际模型使用的保留数量与 token SHA 见预测文件。', '']
    table(lines, ['域', '原始 index', 'GT / 预测', 'P(预测评分)', '期望评分', '保留历史条数', '最近历史评分'],
          [[NAMES[c['domain']], c['index'], f"{c['gold_rating']} / {c['predicted_rating']}",
            f"{c['confidence']:.2%}", f"{c['expected_rating']:.3f}", c['history_kept_count'],
            ', '.join(str(v) for v in c['recent_history_ratings_oldest_to_newest'])] for c in cases])
    lines += ['[2,000 条预测与完整概率](selected_predictions.jsonl) · [2,000 条原始用户历史及目标记录](selected_source_records.jsonl) · [CSV 索引](selection.csv) · [统计与筛选规则](summary.json) · [案例详情](cases.json)', '',
              '此案例集只用于误差／成功案例分析，没有改动原测试集，也未用于继续训练。', '']
    (OUT / 'README.md').write_text('\n'.join(lines))
    artifact_hashes = {p.name: digest(p) for p in OUT.iterdir() if p.is_file() and p.name != 'COMPLETE'}
    write_json(OUT / 'COMPLETE', {'created_at': result['created_at'], 'n': 2000, 'analysis_only': True,
                                'files_sha256': artifact_hashes})
    print(json.dumps({'out': str(OUT), 'correct_candidates': result['n_correct_candidates'],
                      'selected_metrics': s, 'by_domain': result['selected_by_domain']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
