#!/usr/bin/env python3
"""Summarize completed KuaiSAR validation F1 histories using saved metrics only."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from report_decider_experiment import (
    ROOT, DEFAULT_RUN, ACTIONS, BINARY, ORDINAL, BIN_NAMES,
    read, sha256, class_stats, binary_totals, table,
)


def save_figure(fig, stem):
    for ext in ('png', 'svg'):
        fig.savefig(stem.with_suffix('.' + ext), dpi=180, facecolor='white')
    plt.close(fig)


def heatmap(values, labels, steps, title, footer, stem):
    fig, ax = plt.subplots(figsize=(max(12, len(steps) * .91 + 3.4), .47 * len(labels) + 2.1),
                           layout='constrained')
    matrix = np.asarray(values) * 100
    im = ax.imshow(matrix, cmap='YlGnBu', vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(len(steps)), ['0\n原始 v8' if s == 0 else str(s) for s in steps], fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=10)
    ax.set_xlabel('Checkpoint step')
    for i in range(len(labels)):
        for j in range(len(steps)):
            ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=8.5,
                    color='white' if matrix[i, j] >= 58 else '#17242d')
    fig.colorbar(im, ax=ax, shrink=.8, label='F1 (%)')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=14)
    fig.get_layout_engine().set(rect=(0, .065, 1, .93))
    fig.text(.5, .015, footer, ha='center', fontsize=9)
    save_figure(fig, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = args.run.resolve()
    with (run / 'training.jsonl').open() as f:
        events = [json.loads(line) for line in f]
    completed = {e['update'] for e in events if e['event'] == 'evaluation_complete'}
    config = read(run / 'run_config.json')
    metrics, sources, rows, bins = {}, {}, [], []
    for path in sorted((run / 'evaluations').glob('validation_step[0-9]*.json')):
        m = read(path)
        step = m['update']
        if step not in completed:
            continue
        assert not m['smoke'] and m['split'] == 'validation' and m['temperature'] == 1
        assert m['n_questions'] == m['evaluated_records'] == 19996
        assert m['validation_manifest_sha256'] == config['validation_sha256']
        assert set(m['actions']) == set(ACTIONS)
        assert path.with_name(path.stem + '_predictions.jsonl').is_file()
        for action, name in ACTIONS.items():
            a = m['actions'][action]
            if action in BINARY:
                assert (a['n'], a['positives'], a['negatives']) == (2000, 1000, 1000)
                c = a['confusion_at_05']
                assert c['tp'] + c['fn'] == c['tn'] + c['fp'] == 1000
                f1 = 2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn'])
                assert math.isclose(f1, a['f1_at_05'], abs_tol=1e-12)
                accuracy = (c['tp'] + c['tn']) / 2000
                assert math.isclose(accuracy, a['accuracy_at_05'], abs_tol=1e-12)
                kind = 'positive_class_f1'
            else:
                assert a['n'] == 1998 and a['bin_counts'] == [333] * 6
                matrix = a['confusion_matrix']
                assert [sum(row) for row in matrix] == [333] * 6
                per_class = [class_stats(matrix, i)['f1'] for i in range(6)]
                f1 = math.fsum(per_class) / 6
                assert math.isclose(f1, a['macro_f1_observed_classes'], abs_tol=1e-12)
                accuracy = sum(matrix[i][i] for i in range(6)) / 1998
                assert math.isclose(accuracy, a['accuracy'], abs_tol=1e-12)
                bins.extend({'step': step, 'action': action, 'bin': i,
                             'range': BIN_NAMES[action][i], 'support': 333, 'f1': per_class[i]}
                            for i in range(6))
                kind = 'six_class_macro_f1'
            rows.append({'step': step, 'action': action, 'name': name, 'n': a['n'],
                         'f1_kind': kind, 'f1': f1, 'accuracy': accuracy})
        assert math.isclose(binary_totals(m)['f1'],
                            m['classification_summary']['binary_positive_micro_f1_at_05'], abs_tol=1e-12)
        metrics[step] = m
        sources[str(step)] = {'path': str(path), 'sha256': sha256(path)}
    steps = sorted(metrics)
    assert 0 in steps and len(steps) > 1
    lookup = {(r['step'], r['action']): r for r in rows}
    bin_lookup = {(r['step'], r['action'], r['bin']): r for r in bins}
    latest = steps[-1]
    summary = {}
    for action in ACTIONS:
        best = max(steps, key=lambda s: lookup[s, action]['f1'])
        summary[action] = {'best_step': best, 'best_f1': lookup[best, action]['f1'],
                           'latest_f1': lookup[latest, action]['f1'],
                           'change_since_3438_pp': 100 * (lookup[latest, action]['f1'] - lookup[3438, action]['f1'])
                           if 3438 in steps else None}
    stem = ROOT / 'results/decider_kuaisar_f1_history'
    report = {'created_at': datetime.now().astimezone().isoformat(), 'run': str(run),
              'steps': steps, 'latest_completed_step': latest, 'sources': sources,
              'validation_manifest_sha256': config['validation_sha256'],
              'confusion_matrix_recomputation': 'PASS', 'inference_performed': False,
              'protocol': {'binary': 'positive class F1, P(yes)>=0.5',
                           'ordinal': 'macro mean over 6 classes, argmax',
                           'per_bin': 'one-vs-rest class F1', 'zero_denominator': 0},
              'summary': summary, 'actions': rows, 'ordinal_bins': bins}
    stem.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    for suffix, records in [('', rows), ('_bins', bins)]:
        with stem.with_name(stem.name + suffix).with_suffix('.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)

    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    heatmap([[lookup[s, a]['f1'] for s in steps] for a in ACTIONS], list(ACTIONS.values()), steps,
            'KuaiSAR：逐动作 F1 历史（%）',
            '同一份 19,996 题；前八项为正类 F1，后两项为六类 macro-F1。仅含已完成评测。', stem)
    trained = [s for s in steps if s > 0]
    panels = [('互动行为 · 正类 F1', BINARY[:4]), ('观看行为 · 正类 F1', BINARY[4:]),
              ('六档任务 · macro-F1', ORDINAL)]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), layout='constrained')
    for ax, (title, actions) in zip(axes, panels):
        for action in actions:
            ys = [100 * lookup[s, action]['f1'] for s in trained]
            ax.plot(trained, ys, 'o-', ms=4, lw=1.6,
                    label=ACTIONS[action].replace('／正向隐式反馈', ''))
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Checkpoint step'); ax.set_ylabel('F1 (%)')
        ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=9, loc='best')
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
    fig.suptitle('KuaiSAR：训练后各动作 F1 的变化', fontsize=17, fontweight='bold')
    fig.get_layout_engine().set(rect=(0, .075, 1, .92))
    fig.text(.5, .02, '为看清后期变化，曲线从 step 1000 开始；各面板纵轴范围不同。原始模型见完整历史表。',
             ha='center', fontsize=10)
    curve_stem = stem.with_name(stem.name + '_curves')
    save_figure(fig, curve_stem)
    labels = [ACTIONS[a].replace('六档', '') + '：' + BIN_NAMES[a][i] for a in ORDINAL for i in range(6)]
    bin_stem = stem.with_name(stem.name + '_bins')
    heatmap([[bin_lookup[s, a, i]['f1'] for s in steps] for a in ORDINAL for i in range(6)],
            labels, steps, 'KuaiSAR：六档任务的逐档 F1 历史（%）',
            '每任务六个档位，每档固定 333 题；逐档按 one-vs-rest 计算 F1。', bin_stem)

    lines = ['# KuaiSAR 逐动作 F1 历史', '',
             f"快照：{report['created_at']}。最新已完成评测为 step {latest}，各 checkpoint 为同一份 19,996 题。", '',
             '八项二分类：每动作 2,000 题，正负各 1,000；报告正类 F1，阈值 P(是)≥0.5。两个六档任务：每任务 1,998 题、每档 333，报告六类 macro-F1。', '',
             'Step 0 是已有原始 v8 结果；未新增模型推理。所有 F1 均由保存的混淆矩阵复算。', '',
             f'![逐动作 F1 完整历史]({stem.name}.png)', '',
             f'![训练后的 F1 曲线]({curve_stem.name}.png)', '', '## 全部 checkpoint', '']
    table(lines, ['动作／任务'] + [str(s) for s in steps],
          [[name] + [f"{lookup[s, a]['f1']:.2%}" for s in steps] for a, name in ACTIONS.items()])
    lines += ['## 各任务最佳值与后期变化', '', '逐项最高值可能来自不同 checkpoint；不能拼成某个单一模型的结果。', '']
    table(lines, ['动作／任务', '最佳 Step', '最佳 F1', '最新 F1', '相对 3438（百分点）'],
          [[ACTIONS[a], r['best_step'], f"{r['best_f1']:.2%}", f"{r['latest_f1']:.2%}",
            f"{r['change_since_3438_pp']:+.2f}" if r['change_since_3438_pp'] is not None else '—']
           for a, r in summary.items()])
    lines += ['## 六档任务逐档 F1', '', f'![逐档 F1 历史]({bin_stem.name}.png)', '']
    for action in ORDINAL:
        lines += ['### ' + ACTIONS[action], '']
        table(lines, ['档位范围'] + [str(s) for s in steps],
              [[BIN_NAMES[action][i]] + [f"{bin_lookup[s, action, i]['f1']:.2%}" for s in steps]
               for i in range(6)])
    lines += ['在正负均衡二分类中，全预测“是”的正类 F1 为 66.67%，但 Accuracy 仅 50%；因此正类 F1 应结合 Accuracy、Precision、Recall 解读。', '',
              f'[逐动作 CSV]({stem.name}.csv) · [逐档 CSV]({bin_stem.name}.csv) · [完整来源与数值]({stem.name}.json)', '']
    stem.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps({'steps': steps, 'summary': summary, 'report': str(stem.with_suffix('.md'))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
