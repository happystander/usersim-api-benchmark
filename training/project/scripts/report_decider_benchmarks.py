#!/usr/bin/env python3
"""Render completed paired benchmark results without changing evaluation inputs."""
import argparse
import csv
import json
from pathlib import Path
import re


TASK_NAMES = {
    'mmlu': 'MMLU', 'arc_challenge': 'ARC-Challenge', 'arc_easy': 'ARC-Easy',
    'hellaswag': 'HellaSwag', 'piqa': 'PIQA', 'winogrande': 'WinoGrande',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    for stage in ('trained', 'base'):
        if not (args.run / stage / 'COMPLETE').exists():
            raise RuntimeError('Wait for both complete evaluations before publishing the paired report')
    trained, base = [json.loads((args.run / stage / 'metrics.json').read_text())
                     for stage in ('trained', 'base')]
    if trained['protocol'] != base['protocol'] or trained['base'] != base['base']:
        raise ValueError('Different benchmark protocol or original model')
    t, b = trained['benchmarks'], base['benchmarks']
    if list(t) != list(b) or set(t) != set(TASK_NAMES):
        raise ValueError('Benchmark task coverage differs')
    update = trained['adapter']['progress']['update']
    lines = [
        '## 完整配对结果', '',
        f"训练后模型完成时间：{trained['completed_at']}；原始模型完成时间：{base['completed_at']}。",
        f"每个模型完整评测 {trained['n_questions']:,} 题，执行顺序为 step {update} 全套 → 原始 v8 全套。训练保持暂停。", '',
        '| 基准 | 题数 | 原始 v8 Accuracy | 微调后 Accuracy | 变化（百分点） |',
        '|---|---:|---:|---:|---:|',
    ]
    csv_rows = []
    for key, name in TASK_NAMES.items():
        if t[key]['n_questions'] != b[key]['n_questions']:
            raise ValueError('Different task sizes')
        delta = 100 * (t[key]['accuracy'] - b[key]['accuracy'])
        lines.append(f"| {name} | {t[key]['n_questions']:,} | {b[key]['accuracy']:.2%} | {t[key]['accuracy']:.2%} | {delta:+.2f} |")
        csv_rows.append({'benchmark': key, 'n_questions': t[key]['n_questions'],
                         'base_accuracy': b[key]['accuracy'], 'trained_accuracy': t[key]['accuracy'],
                         'delta_percentage_points': delta, 'base_nll': b[key]['nll'],
                         'trained_nll': t[key]['nll'], 'base_macro_f1': b[key]['macro_f1'],
                         'trained_macro_f1': t[key]['macro_f1']})
    lines += ['', 'MMLU 主表为总题数加权 Accuracy；57 个学科等权平均 Accuracy：'
              f"原始 **{b['mmlu']['subject_macro_accuracy']:.2%}** → 微调后 **{t['mmlu']['subject_macro_accuracy']:.2%}**。", '',
              '| 基准 | 原始 NLL ↓ | 微调后 NLL ↓ | 原始 macro-F1 | 微调后 macro-F1 |',
              '|---|---:|---:|---:|---:|']
    for key, name in TASK_NAMES.items():
        lines.append(f"| {name} | {b[key]['nll']:.4f} | {t[key]['nll']:.4f} | {b[key]['macro_f1']:.2%} | {t[key]['macro_f1']:.2%} |")
    lines += ['', '这里的 macro-F1 按正确选项的位置类别计算，是辅助指标；通用多选 benchmark 的主要比较使用 Accuracy。不同基准题量不同，不把它们简单合并后的总正确率解释为统一通用能力分数。', '']
    clean_t, clean_b = [x['arc_challenge']['known_auxiliary_train_nonoverlap'] for x in (t, b)]
    lines += [f"ARC-Challenge 保守排除 2 个相同题干后，共 {clean_t['n_questions']:,} 题：原始 Accuracy **{clean_b['accuracy']:.2%}**，微调后 **{clean_t['accuracy']:.2%}**，变化 **{100*(clean_t['accuracy']-clean_b['accuracy']):+.2f}** 个百分点。这两题的选项不同，题干重合不等于完整训练样例重合。", '',
              '### MMLU 57 学科明细', '',
              '| 学科 | 题数 | 原始 Accuracy | 微调后 Accuracy | 变化（百分点） |',
              '|---|---:|---:|---:|---:|']
    subject_rows = []
    for subject, tm in sorted(t['mmlu']['subjects'].items()):
        bm = b['mmlu']['subjects'][subject]
        delta = 100 * (tm['accuracy'] - bm['accuracy'])
        lines.append(f"| {subject} | {tm['n_questions']} | {bm['accuracy']:.2%} | {tm['accuracy']:.2%} | {delta:+.2f} |")
        subject_rows.append({'subject': subject, 'n_questions': tm['n_questions'],
                             'base_accuracy': bm['accuracy'], 'trained_accuracy': tm['accuracy'],
                             'delta_percentage_points': delta})
    lines += ['', '[训练后原始指标](../runs/' + args.run.name + '/trained/metrics.json) · '
              '[原始模型指标](../runs/' + args.run.name + '/base/metrics.json) · '
              '[逐题配对审计](decider_general_benchmark_paired_audit.json)', '']
    for filename, rows in [('decider_general_benchmark_comparison.csv', csv_rows),
                           ('decider_mmlu_subject_comparison.csv', subject_rows)]:
        with (args.report.parent / filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    original = args.report.read_text()
    prefix = original.split('## 完整配对结果')[0]
    prefix = re.sub(r'^当前：.*$', '当前：两个模型的完整配对评测均已完成，训练保持暂停；结果见下文。',
                    prefix, flags=re.MULTILINE)
    args.report.write_text(prefix.rstrip() + '\n\n' + '\n'.join(lines))
    print(json.dumps(csv_rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
