#!/usr/bin/env python3
"""Pearson correlations on the completed step-3554 balanced rating tests."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider_ood_ratings_20260926/step_00003554'
OUT = ROOT / 'results/decider_capability_visuals'
DOMAINS = [('amazon_movies', 'Movies'), ('amazon_books', 'Books'),
           ('google_local_2021_new_york', 'Google Local · New York')]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlations(name, gold, argmax, expected):
    assert np.std(gold) > 0 and np.std(argmax) > 0 and np.std(expected) > 0
    return {'domain': name, 'n': len(gold),
            'argmax_rating_vs_gt_pearson_r': float(np.corrcoef(argmax, gold)[0, 1]),
            'expected_rating_vs_gt_pearson_r': float(np.corrcoef(expected, gold)[0, 1]),
            'mean_gt': float(np.mean(gold)), 'mean_argmax_rating': float(np.mean(argmax)),
            'mean_expected_rating': float(np.mean(expected))}


def main():
    sources, results, arrays = {}, [], []
    for domain, name in DOMAINS:
        directory = RUN / 'domains'
        pp = directory / f'{domain}.predictions.jsonl'
        mp = directory / f'{domain}.metrics.json'
        cp = directory / f'{domain}.COMPLETE'
        complete, metrics = read(cp), read(mp)
        assert complete['predictions_sha256'] == digest(pp)
        assert complete['metrics_sha256'] == digest(mp)
        rows = [json.loads(line) for line in pp.open()]
        assert len(rows) == complete['n_questions'] == metrics['n_questions'] == 10000
        assert len(set(r['index'] for r in rows)) == 10000
        assert len(set(r['user_id'] for r in rows)) == 10000
        gold = np.array([r['gold_rating'] for r in rows], dtype=np.float64)
        argmax = np.array([r['predicted_rating'] for r in rows], dtype=np.float64)
        expected = np.array([sum(p * v for p, v in zip(r['probabilities'], r['rating_values']))
                             for r in rows], dtype=np.float64)
        for r, exp in zip(rows, expected):
            assert r['domain'] == domain and r['rating_values'] == [1, 2, 3, 4, 5]
            assert r['predicted_rating'] == r['rating_values'][np.argmax(r['probabilities'])]
            assert r['gold_rating'] == r['rating_values'][r['answer_index']]
            assert abs(exp - r['expected_rating']) < 1e-6
        assert np.array_equal(np.unique(gold, return_counts=True)[1], [2000]*5)
        matrix = np.zeros((5, 5), dtype=int)
        np.add.at(matrix, (gold.astype(int)-1, argmax.astype(int)-1), 1)
        assert np.array_equal(matrix, metrics['confusion_matrix'])
        results.append(correlations(name, gold, argmax, expected))
        arrays.append((gold, argmax, expected))
        sources[domain] = {str(p): digest(p) for p in (pp, mp, cp)}
    combined = [np.concatenate([a[j] for a in arrays]) for j in range(3)]
    results.append(correlations('三域合并（逐样本）', *combined))
    output = {'created_at': datetime.now().astimezone().isoformat(), 'step': 3554,
              'protocol': 'Pearson correlation with numeric GT rating; no calibration or baseline. Each domain: 10000 users, 2000 per rating. Pooled result concatenates 30000 rows, not mean of correlations.',
              'expected_rating_definition': 'sum(rating * probability) across native T=1 options',
              'sources_sha256': sources, 'results': results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'rating_pearson.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    with (OUT / 'rating_pearson.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    lines = ['# Step 3554：预测评分与 GT 的 Pearson 相关系数', '',
             '每域完整 10,000 题，GT 1～5 分各 2,000 题。argmax 评分沿用 Accuracy/F1 的最终决策；期望评分为所有选项评分乘其概率之和。', '',
             '| 数据域 | 样本数 | 最终评分（argmax）r | 期望评分 r |',
             '|---|---:|---:|---:|']
    for row in results:
        lines.append(f"| {row['domain']} | {row['n']:,} | {row['argmax_rating_vs_gt_pearson_r']:.6f} | {row['expected_rating_vs_gt_pearson_r']:.6f} |")
    lines += ['', '三域合并值从全部 30,000 个样本直接计算，不是三个相关系数的平均。', '',
              'Pearson 衡量评分的线性共同变化，不是准确率；整体偏高的评分仍可能具有正相关。当前结果来自人工均衡测试分布。', '',
              '[原始统计与来源 SHA](rating_pearson.json) · [CSV](rating_pearson.csv)', '']
    (OUT / 'rating_pearson.md').write_text('\n'.join(lines))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
