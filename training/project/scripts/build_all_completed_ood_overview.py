#!/usr/bin/env python3
"""Consolidate audited, completed OOD measurements without new inference."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ood_all_completed_20261011'
LONG = 'ratings_long_history_50_native8k'
FOUR = 'usersim_four_domains_long_history_51_native10k'
FIELDS = ('accuracy', 'macro_f1', 'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def number(v):
    return 'NA' if v is None else f'{v:.4f}'


def canonical(row):
    row = dict(row)
    if isinstance(row.get('notes'), list):
        row['notes'] = ' '.join(row['notes'])
    if isinstance(row.get('completion_proof'), dict):
        proof = row['completion_proof']
        assert proof.get('status') in ('PASS', 'complete')
        if proof['status'] == 'complete':
            assert digest(proof['independent_audit']) == proof['independent_audit_sha256']
            assert load(proof['independent_audit'])['status'] == 'PASS'
        if proof.get('sha256'):
            assert digest(proof['path']) == proof['sha256']
        row['completion_details'] = proof
        row['completion_proof'] = proof['path']
    elif isinstance(row.get('completion_proof'), list):
        paths = row['completion_proof']
        assert paths and all(Path(p).is_file() for p in paths)
        row['completion_details'] = {'paths': paths}
        row['completion_proof'] = paths[0]
    sha = row.get('cache_sha256', '')
    if sha == '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8':
        row['cohort'] = LONG
    elif sha == '1f92b3186a391e36edc56918a12a606e761136fb0140b0404037e9fe07e9a88a':
        row['cohort'] = FOUR
    elif sha and str(sha).startswith('ceae6a71'):
        row['cohort'] = 'ratings_standard_native8k'
    model = str(row['model'])
    row['model'] = {'qwen25_7b_instruct': 'Qwen2.5-7B-Instruct', 'qwen3_8b_base': 'Qwen3-8B-Base',
        'qwen35_9b_instruct': 'Qwen3.5-9B instruct', 'jev-1.13.0': 'Jev 1.13.0'}.get(model, model)
    if ('zero' in model.lower() or model.lower() in ('base', 'base_zero_shot')) and 'qwen' not in model.lower():
        row['model'] = 'Decider v8 zero-shot'
    return row


def make_plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    long_rows = [r for r in rows if r['cohort'] == LONG]
    models = list(dict.fromkeys(r['model'] for r in long_rows))
    domains = ['amazon_books', 'amazon_movies', 'google_local_2021_new_york']
    lookup = {(r['model'], r['domain']): r for r in long_rows}
    fig, axes = plt.subplots(1, 2, figsize=(13, max(6, .45 * len(models) + 1.8)), constrained_layout=True)
    for ax, field, title, lo, hi in zip(axes, ['accuracy', 'hard_pearson'],
            ['Exact rating accuracy', 'Pearson of chosen rating (hard prediction)'], [0, -.1], [.65, .8]):
        values = np.array([[lookup.get((m, d), {}).get(field, np.nan) for d in domains] for m in models], dtype=float)
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#eeeeee')
        im = ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi, aspect='auto')
        ax.set_xticks(range(3), ['Amz. Books\nN=2985', 'Amz. Movies\nN=3510', 'Google NY\nN=10000'])
        ax.set_yticks(range(len(models)), models)
        ax.set_title(title, fontsize=11)
        for y in range(len(models)):
            for x in range(3):
                v = values[y, x]
                label = 'NA' if not np.isfinite(v) else (f'{100*v:.2f}%' if field == 'accuracy' else f'{v:.3f}')
                color = '#555555' if not np.isfinite(v) else ('black' if (v-lo)/(hi-lo) > .62 else 'white')
                ax.text(x, y, label, ha='center', va='center', color=color, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=.75)
    fig.suptitle('Completed long-history OOD evaluations: same users and GT; model prompts differ', fontsize=12)
    fig.savefig(OUT / 'long_history_comparison.png', dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [OUT / name for name in ('current_campaign.json', 'historical_decider.json', 'external_baselines.json')]
    evidence = {}
    unique = {}
    for path in inputs:
        source = load(path)
        assert source['status'] == 'PASS', path
        evidence[str(path)] = digest(path)
        for filename, expected in source.get('evidence_sha256', {}).items():
            assert digest(filename) == expected, filename
            evidence[filename] = expected
        for item in source.get('verification', {}).get('checks', []):
            assert digest(item['path']) == item['sha256'], item['path']
            evidence[item['path']] = item['sha256']
        for item in source.get('completion_audit', []):
            folder = Path(item['model_run'])
            for filename, key in [('COMPLETE', 'marker_sha256'), ('metrics.json', 'metrics_sha256'),
                                  ('predictions.jsonl', 'predictions_sha256')]:
                assert digest(folder / filename) == item[key], (folder, filename)
                evidence[str(folder / filename)] = item[key]
            assert digest(item['cache_manifest']) == item['cache_sha256']
            evidence[item['cache_manifest']] = item['cache_sha256']
        for raw in source['records']:
            row = canonical(raw)
            assert row['n'] > 0 and 0 <= row['accuracy'] <= 1 and 0 <= row['macro_f1'] <= 1
            for field in FIELDS:
                v = row.get(field)
                assert v is None or math.isfinite(v), (row, field)
            for field in ('source_metric', 'completion_proof'):
                p = Path(row[field])
                assert p.is_file(), p
                evidence[str(p)] = digest(p)
            if row.get('source_report'):
                p = Path(row['source_report'])
                assert p.is_file(), p
                # Canonical exp_res is a mutable index; underlying sealed metrics are the evidence.
                if p.resolve() != ROOT / 'exp_res.md':
                    evidence[str(p)] = digest(p)
            key = (row['model'], row['cache_sha256'], row['domain'])
            if key in unique:
                prior = unique[key]
                assert prior['n'] == row['n'], key
                for field in FIELDS:
                    a, b = prior.get(field), row.get(field)
                    if a is not None and b is not None:
                        assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8), (key, field, a, b)
                    elif a is None and b is not None:
                        prior[field] = b
            else:
                unique[key] = row
    rows = list(unique.values())
    groups = defaultdict(list)
    for row in rows:
        groups[row['cohort']].append(row)
    summary = {'status': 'PASS', 'created_at': datetime.now().astimezone().isoformat(), 'records': rows,
        'n_records': len(rows), 'cohort_counts': dict(Counter(r['cohort'] for r in rows)),
        'evidence_sha256': evidence,
        'scope': 'Existing completed OOD evaluations only. No new inference; no validation, smoke or post-hoc best-case subsets.'}
    (OUT / 'all_completed.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    csv_fields = ['model', 'cohort', 'domain', 'n', *FIELDS, 'cache_sha256', 'notes', 'source_metric', 'source_report', 'completion_proof']
    with (OUT / 'all_completed.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    make_plot(rows)
    lines = ['# 所有已完成域外测评：截至 2026-10-11', '',
        '本表从已完成且有来源凭据的结果汇总，不启动新测评。验证集、smoke、事后筛出的“表现最好2000条”不计入正式域外结果。', '',
        f"共 {len(rows)} 条模型×数据集/任务记录，{len(groups)} 个测试集版本。重复引用的同一原始模型结果已去重。", '',
        'Acc 是精确选项命中率；Macro-F1 对该任务所有选项等权。硬相关用 argmax/生成的评分，期望相关用完整概率加权评分。二元任务期望值=P(Yes)，六档观看任务使用编号0–5，不能解释为原始连续观看比例。', '',
        'Qwen2.5和Qwen3生成式测评没有完整选项概率，仅报告硬评分相关；NA不代表0。Jev仅完成Amazon两域。外部模型与Decider的用户和GT相同，但提示词、token化与推理方式不同。', '',
        'Google Local只覆盖2021 New York；均衡长历史人群不能代表平台自然分布。KuaiRec/KuaiRand与KuaiSAR同属快手；Tenrec为部分研究镜像，时间顺序依据发布声明而非可独立验证的时间戳。', '',
        '当前联合实验在Books、Movies、Google NY上，SFT第1epoch的Acc、Macro-F1、期望Pearson均高于SFT第2epoch和两轮RL；RL相对SFT第2epoch只有小幅分类改善。新四域目前仅覆盖原始v8和联合SFT第1epoch，最终SFT/RL尚未补测。', '',
        '![同一长历史测试人群的历史对比](long_history_comparison.png)', '',
        '[完整CSV](all_completed.csv) · [带来源和hash的完整JSON](all_completed.json)', '']
    labels = {LONG: '三域长历史评分（Books 2,985 / Movies 3,510 / Google NY 10,000）',
        FOUR: '新四域长历史行为测试（任务内均衡，原始v8 vs 联合SFT step4375）',
        'ratings_standard_native8k': '早期三域评分（每域10,000，未要求实际可见历史≥50）'}
    for cohort in (LONG, FOUR, 'ratings_standard_native8k'):
        if cohort not in groups:
            continue
        lines += ['## ' + labels[cohort], '',
            '| 模型 | 域/任务 | N | Acc | Macro-F1 | 硬Pearson | 期望Pearson | 硬Spearman | 期望Spearman |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in groups[cohort]:
            lines.append(f"| {row['model']} | {row['domain']} | {row['n']} | {row['accuracy']:.2%} | " + ' | '.join(number(row.get(k)) for k in FIELDS[1:]) + ' |')
        lines += ['', '来源（每条模型/域的对应关系见CSV/JSON）：', '']
        for source in dict.fromkeys(r.get('source_report') or r['source_metric'] for r in groups[cohort]):
            p = Path(source)
            lines.append(f'- [{p.parent.name}/{p.name}]({p})')
        notes = list(dict.fromkeys(r.get('notes', '') for r in groups[cohort] if r.get('notes')))
        if notes:
            lines += ['', '口径补充：', ''] + ['- ' + note for note in notes]
        lines.append('')
    (OUT / 'overview.md').write_text('\n'.join(lines) + '\n')
    from append_mixed_experiment_report import append_immutable_report
    for name in ('all_completed.csv', 'all_completed.json', 'long_history_comparison.png'):
        evidence[str(OUT / name)] = digest(OUT / name)
    result = append_immutable_report(OUT / 'overview.md', 'all-completed-ood-overview-20261011',
        '所有已完成域外评测：历史 checkpoint 与外部基线总览', evidence, OUT / 'append')
    (OUT / 'append_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'COMPLETE').write_text(json.dumps({'status': 'PASS', 'n_records': len(rows), 'cohort_counts': summary['cohort_counts'],
        'files_sha256': {name: digest(OUT / name) for name in ('overview.md', 'all_completed.csv', 'all_completed.json', 'long_history_comparison.png')},
        'exp_res_append': {'status': result['status'], 'anchor': result['anchor']}}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'n_records': len(rows), 'cohort_counts': summary['cohort_counts'], 'out': str(OUT)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
