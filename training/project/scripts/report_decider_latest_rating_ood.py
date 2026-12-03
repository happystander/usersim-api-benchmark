#!/usr/bin/env python3
"""Audit the latest three-domain rating evaluation and compare saved step 3554."""
import argparse
import csv
from datetime import datetime
import itertools
import json
import math
from pathlib import Path

from report_decider_rating_ood import ROOT, NAMES, read, digest, atomic, rows, audit_model, table

REFERENCE = ROOT / 'runs/decider_ood_ratings_20260926/step_00003554'


def pearson(x, y):
    mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
    xx = math.fsum((v - mx) ** 2 for v in x)
    yy = math.fsum((v - my) ** 2 for v in y)
    if not xx or not yy:
        return None
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(xx * yy)


def number(x):
    return 'NA' if x is None else f'{x:.4f}'


def signed(x):
    return 'NA' if x is None else f'{x:+.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    config = read(campaign / 'campaign.json')
    assert len(config['queue']) == 1
    spec = config['queue'][0]
    latest = campaign / spec['label']
    cache_dir = Path(config['cache'])
    cache_sha = digest(cache_dir / 'manifest.json')
    assert cache_sha == config['cache_manifest_sha256'] == read(cache_dir / 'COMPLETE')['manifest_sha256']
    cache = read(cache_dir / 'manifest.json')
    assert cache['n_questions'] == 30000
    assert set(cache['domains']) == {'amazon_books', 'amazon_movies', 'google_local_2021_new_york'}
    for name, info in cache['files'].items():
        assert digest(cache_dir / name) == info['sha256']
    cache['_path'] = str(cache_dir)
    results, audits = {}, []
    for label, directory in [('previous', REFERENCE), ('latest', latest)]:
        result, audit = audit_model(directory, cache, cache_sha)
        results[label] = result
        audits.append(audit)
        print(json.dumps({'event': 'independent_audit_pass', 'label': label, 'questions': result['n_questions']}), flush=True)
    adapter = results['latest']['adapter']
    assert adapter['progress']['update'] == spec['step'] == config['paused']['progress']['update']
    assert Path(adapter['path']).resolve() == Path(spec['adapter']).resolve()
    assert adapter['files_sha256']['adapter_model.safetensors'] == digest(Path(spec['adapter']) / 'adapter_model.safetensors')
    assert results['previous']['adapter']['progress']['update'] == 3554
    assert results['latest']['base'] == results['previous']['base']
    paired = {}
    identity_fields = ('index', 'id', 'domain', 'user_id', 'answer_index', 'gold_rating',
                       'rating_values', 'metadata', 'input_ids_sha256', 'n_tokens')
    for domain, domain_spec in cache['domains'].items():
        assert domain_spec['n_questions'] == 10000
        assert domain_spec['rating_values'] == [1, 2, 3, 4, 5]
        assert domain_spec['class_counts'] == [2000] * 5
        before = list(rows(REFERENCE / 'domains' / (domain + '.predictions.jsonl')))
        after = list(rows(latest / 'domains' / (domain + '.predictions.jsonl')))
        assert len(before) == len(after) == 10000
        for left, right in itertools.zip_longest(before, after):
            assert all(left[k] == right[k] for k in identity_fields)
        values = {}
        for label, records in [('previous', before), ('latest', after)]:
            gold = [r['gold_rating'] for r in records]
            hard = [r['predicted_rating'] for r in records]
            soft = [math.fsum(v * p for v, p in zip(r['rating_values'], r['probabilities'])) for r in records]
            m = results[label]['domains'][domain]
            values[label] = {k: m[k] for k in ('accuracy', 'macro_f1', 'mae', 'nll')}
            values[label].update(hard_pearson=pearson(hard, gold), soft_pearson=pearson(soft, gold),
                                 mean_predicted_rating=math.fsum(hard) / len(hard),
                                 mean_expected_rating=math.fsum(soft) / len(soft))
        deltas = {k: values['latest'][k] - values['previous'][k]
                  if values['latest'][k] is not None and values['previous'][k] is not None else None
                  for k in values['latest']}
        paired[domain] = {'n_questions': 10000, **values, 'delta': deltas,
                          'changed_predictions': sum(a['prediction'] != b['prediction'] for a, b in zip(before, after)),
                          'previous_wrong_latest_correct': sum(not a['correct'] and b['correct'] for a, b in zip(before, after)),
                          'previous_correct_latest_wrong': sum(a['correct'] and not b['correct'] for a, b in zip(before, after))}
    created = datetime.now().astimezone().isoformat()
    audit = {'status': 'PASS', 'created_at': created, 'all_available_models_complete': True,
             'n_questions': 30000, 'latest_step': spec['step'], 'reference_step': 3554,
             'cache_manifest_sha256': cache_sha, 'models': audits,
             'paired_identity_fields': identity_fields, 'all_paired_identities_equal': True}
    atomic(campaign / 'paired_audit.json', json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    payload = {'created_at': created, 'campaign': str(campaign), 'latest_step': spec['step'],
               'reference_step': 3554, 'n_questions': 30000, 'audit': audit, 'domains': paired,
               'protocol': 'Same frozen balanced last-interaction tests; argmax rating Accuracy, macro-F1; Pearson on argmax rating and expected rating. No new baseline inference.'}
    stem = ROOT / 'results/decider_rating_ood_latest'
    atomic(stem.with_suffix('.json'), json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    atomic(campaign / 'comparison.json', json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    flat = [{'domain': d, 'step': 3554 if label == 'previous' else spec['step'], **r[label]}
            for d, r in paired.items() for label in ('previous', 'latest')]
    with stem.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = [f"# 最新 checkpoint {spec['step']}：三域评分测试", '',
             f'结果时间：{created}。每域 10,000 个用户，评分 1～5 各 2,000 条，总计 30,000 条。', '',
             '复用上次完全相同的测试样本和 8k 输入缓存：以前序历史预测用户最后一次交互评分，最后一条评分作为 GT，不进入输入。Google Local 使用 New York 子集。', '',
             'Accuracy 是精确命中评分的比例；F1 为五类 macro-F1。硬预测 Pearson 使用 argmax 评分，概率 Pearson 使用期望评分 Σ(评分×概率)。', '',
             '## 最新结果与 step 3554 对比', '']
    table(lines, ['域', 'Step', 'Accuracy', 'macro-F1', '硬预测 Pearson', '概率 Pearson', 'MAE ↓', 'NLL ↓'],
          [[NAMES[d], 3554 if label == 'previous' else spec['step'],
            f"{r[label]['accuracy']:.2%}", f"{r[label]['macro_f1']:.2%}",
            number(r[label]['hard_pearson']), number(r[label]['soft_pearson']),
            number(r[label]['mae']), number(r[label]['nll'])]
           for d, r in paired.items() for label in ('previous', 'latest')])
    table(lines, ['域', 'Accuracy 变化（百分点）', 'F1 变化（百分点）', '硬预测 r 变化', '概率 r 变化'],
          [[NAMES[d], f"{100*r['delta']['accuracy']:+.2f}", f"{100*r['delta']['macro_f1']:+.2f}",
            signed(r['delta']['hard_pearson']), signed(r['delta']['soft_pearson'])] for d, r in paired.items()])
    lines += ['## 各评分档位明细', '', '每档 GT 固定 2,000 题。Recall 表示该真实评分被正确识别的比例。', '']
    for domain in cache['domains']:
        lines += ['### ' + NAMES[domain], '']
        old = results['previous']['domains'][domain]['per_class']
        new = results['latest']['domains'][domain]['per_class']
        table(lines, ['评分', '3554 F1', f"{spec['step']} F1", '3554 Recall', f"{spec['step']} Recall", '最新预测数量'],
              [[a['rating'], f"{a['f1']:.2%}", f"{b['f1']:.2%}", f"{a['recall']:.2%}",
                f"{b['recall']:.2%}", b['predicted_count']] for a, b in zip(old, new)])
    lines += ['## 配对审核', '',
              f'审核 PASS：两组结果各 30,000 题的身份、GT、历史元数据与输入 token SHA 完全一致；逐题概率、混淆矩阵、Accuracy、F1、MAE、NLL 均独立复算。缓存 SHA：`{cache_sha}`。', '',
              f"旧结果使用 {read(REFERENCE / 'run_config.json')['world_size']} 卡，新结果使用 {read(latest / 'run_config.json')['world_size']} 卡；输入和评分协议一致。", '',
              f'原始结果：`{latest}`。训练恢复状态见本次 campaign 的 `status.json`。', '',
              f'[CSV]({stem.name}.csv) · [JSON 与审核来源]({stem.name}.json)', '']
    atomic(stem.with_suffix('.md'), '\n'.join(lines))
    atomic(campaign / 'report.md', '\n'.join(lines))
    print(json.dumps({'status': 'PASS', 'step': spec['step'], 'n_questions': 30000,
                      'report': str(stem.with_suffix('.md')), 'domains': paired}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
