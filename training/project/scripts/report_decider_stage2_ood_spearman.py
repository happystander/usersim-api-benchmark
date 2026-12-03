#!/usr/bin/env python3
"""Compute paired Spearman correlations from sealed OOD predictions, on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import io
import itertools
import json
import math
from pathlib import Path

import scipy
from scipy.stats import spearmanr

from report_decider_stage2_rating_ood import (
    ROOT, DOMAINS, NAMES, IDENTITY, atomic, digest, read, require, rows, table,
)


def coefficient(gold, prediction):
    # scipy uses average ranks for ties; constant predictions have undefined rho.
    if len(set(gold)) < 2 or len(set(prediction)) < 2:
        return None
    rho = float(spearmanr(gold, prediction, nan_policy='raise').statistic)
    require(math.isfinite(rho), 'Nonfinite Spearman coefficient')
    return rho


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path,
                        default=ROOT / 'runs/decider_stage2_rating_ood_20260929')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    comparison = read(campaign / 'comparison.json')
    audit = read(campaign / 'paired_audit.json')
    require(comparison['audit'] == audit and audit['status'] == 'PASS'
            and audit['all_available_models_complete'] and audit['stage2_evaluation_complete']
            and not comparison['self_check_only'] and audit['n_questions'] == 30000,
            'Requires a completed, paired and audited formal OOD comparison')
    require(comparison['models']['base_zero_shot']['adapter'] is None,
            'Zero-shot reference must use the unadapted base model')
    require(comparison['models']['candidate']['adapter']['progress']['update']
            == comparison['candidate_step'], 'Candidate checkpoint differs')
    source_hashes = {str(campaign / name): digest(campaign / name)
                     for name in ('comparison.json', 'paired_audit.json')}
    cache_manifest = Path(audit['cache']['path']) / 'manifest.json'
    require(digest(cache_manifest) == audit['cache']['manifest_sha256'], 'Cache manifest changed')
    source_hashes[str(cache_manifest)] = digest(cache_manifest)
    models = ('base_zero_shot', 'candidate')
    directories = {}
    for model in models:
        evidence = audit['models'][model]
        directory = Path(evidence['directory'])
        for name, expected in {
            'COMPLETE': evidence['complete_sha256'],
            'run_config.json': evidence['run_config_sha256'],
            **evidence['result_files_sha256'],
        }.items():
            actual = digest(directory / name)
            require(actual == expected, f'Previously audited result changed: {model}/{name}')
            source_hashes[str(directory / name)] = actual
        directories[model] = directory
    vectors = {model: {domain: {'gold': [], 'hard': [], 'expected': []}
                       for domain in DOMAINS} for model in models}
    identities = set()
    for index, pair in enumerate(itertools.zip_longest(
            *(rows(directories[model] / 'predictions.jsonl') for model in models))):
        baseline, candidate = pair
        require(baseline is not None and candidate is not None, 'Unpaired prediction coverage')
        require(all(baseline[key] == candidate[key]
                    for key in (*IDENTITY, 'input_ids_sha256', 'n_tokens')),
                'Paired sample identity, GT or native input differs')
        require(baseline['index'] == index and baseline['domain'] in DOMAINS,
                'Invalid sample order/domain')
        identity = (baseline['domain'], baseline['id'])
        require(identity not in identities, 'Duplicate sample identity')
        identities.add(identity)
        for model, prediction in zip(models, pair):
            ratings = prediction['rating_values']
            require(ratings == [1, 2, 3, 4, 5], 'Unexpected rating values')
            expected = math.fsum(r * p for r, p in zip(ratings, prediction['probabilities']))
            require(abs(expected - prediction['expected_rating']) < 1e-6,
                    'Saved expected rating differs from the option probabilities')
            gold, hard = ratings[prediction['answer_index']], ratings[prediction['prediction']]
            require(gold == prediction['gold_rating'] and hard == prediction['predicted_rating'],
                    'Rating and option index differ')
            values = vectors[model][prediction['domain']]
            for key, value in (('gold', gold), ('hard', hard), ('expected', expected)):
                values[key].append(value)
    require(len(identities) == 30000, 'Incomplete prediction coverage')
    results = {}
    for model in models:
        results[model] = {}
        for domain, values in vectors[model].items():
            require(len(values['gold']) == 10000
                    and Counter(values['gold']) == {r: 2000 for r in range(1, 6)},
                    'Expected 10,000 equally balanced ratings per domain')
            results[model][domain] = {
                'n': 10000,
                'hard_spearman': coefficient(values['gold'], values['hard']),
                'expected_spearman': coefficient(values['gold'], values['expected']),
                'unique_gold_values': len(set(values['gold'])),
                'unique_hard_values': len(set(values['hard'])),
                'unique_expected_values': len(set(values['expected'])),
            }
    delta = {domain: {metric: (results['candidate'][domain][metric]
                              - results['base_zero_shot'][domain][metric]
                              if all(results[m][domain][metric] is not None for m in models) else None)
                      for metric in ('hard_spearman', 'expected_spearman')} for domain in DOMAINS}
    payload = {
        'status': 'PASS', 'created_at': datetime.now().astimezone().isoformat(),
        'candidate_step': comparison['candidate_step'], 'n_paired_questions': 30000,
        'method': 'scipy.stats.spearmanr; Pearson correlation of average ranks, with ties averaged',
        'hard_definition': 'Spearman(gold rating, argmax option rating)',
        'expected_definition': 'Spearman(gold rating, sum(rating * native option probability)); T=1',
        'constant_vector': 'undefined, exported as null', 'scipy_version': scipy.__version__,
        'models': results, 'candidate_minus_zero_shot': delta,
        'source_files_sha256': source_hashes, 'script_sha256': digest(Path(__file__)),
    }
    fmt = lambda value: 'NA' if value is None else f'{value:.4f}'
    signed = lambda value: 'NA' if value is None else f'{value:+.4f}'
    lines = ['# Stage 2 三域 Spearman 与 zero-shot 对比', '',
             f"模型：MovieLens stage2 step {comparison['candidate_step']}；对照：原始 Decider v8 zero-shot。",
             '', '沿用同一固定三域测试集，每域10,000条、1～5分各2,000条。只读取已完成预测，无新推理，不中断训练。', '',
             'Spearman 衡量评分的排序一致性；对 GT 和预测中的并列值使用平均秩。它不等同于准确率，也不是按同一用户的多个候选电影计算的推荐排序指标。', '',
             '## 最终预测评分与 GT', '']
    table(lines, ['域', 'Zero-shot ρ', 'Stage 2 ρ', '变化 Δρ'],
          [[NAMES[d], fmt(results['base_zero_shot'][d]['hard_spearman']),
            fmt(results['candidate'][d]['hard_spearman']), signed(delta[d]['hard_spearman'])] for d in DOMAINS])
    lines += ['## 概率期望评分与 GT', '', '期望评分为 Σ(评分×该选项概率)，直接使用 T=1 的已保存概率。', '']
    table(lines, ['域', 'Zero-shot ρ', 'Stage 2 ρ', '变化 Δρ'],
          [[NAMES[d], fmt(results['base_zero_shot'][d]['expected_spearman']),
            fmt(results['candidate'][d]['expected_spearman']), signed(delta[d]['expected_spearman'])] for d in DOMAINS])
    lines += ['核验：两模型60,000条记录来自此前封存且通过审核的预测，文件 SHA 不变；30,000组样本的ID、GT、历史元数据与原生输入SHA逐条一致。', '',
              '变化是固定样本上的观测差值，未进行统计显著性检验。结果与来源SHA保存在同名JSON中。', '']
    stem = ROOT / 'results/decider_stage2_ood_spearman'
    atomic(stem.with_suffix('.json'), json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(stem.with_suffix('.md'), '\n'.join(lines))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=['domain', 'model', 'n', 'hard_spearman', 'expected_spearman'])
    writer.writeheader()
    for domain in DOMAINS:
        for model in models:
            writer.writerow({'domain': domain, 'model': model,
                             **{k: results[model][domain][k] for k in ('n', 'hard_spearman', 'expected_spearman')}})
    atomic(stem.with_suffix('.csv'), stream.getvalue())
    print(json.dumps({'status': 'PASS', 'models': results, 'delta': delta, 'report': str(stem.with_suffix('.md'))}))


if __name__ == '__main__':
    main()
