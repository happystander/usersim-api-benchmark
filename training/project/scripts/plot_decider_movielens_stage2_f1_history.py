#!/usr/bin/env python3
"""Render completed MovieLens validation per-rating F1 snapshots on the CPU."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1'
OUT = ROOT / 'results/decider_movielens_stage2_f1_history'


def main():
    metrics = []
    for p in sorted((RUN / 'evaluations').glob('validation_step*.json')):
        m = json.loads(p.read_text())
        if m.get('evaluated_records') == 10000 and not m.get('smoke'):
            assert all(c['support'] == 1000 for c in m['per_class'])
            metrics.append(m)
    assert metrics and metrics[0]['update'] == 0
    assert len({m['validation_manifest_sha256'] for m in metrics}) == 1
    steps = [m['update'] for m in metrics]
    ratings = metrics[0]['rating_values']
    assert all(m['rating_values'] == ratings for m in metrics)
    with OUT.with_suffix('.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rating', 'step', 'support', 'precision', 'recall', 'f1', 'f1_percent'])
        for m in metrics:
            for c in m['per_class']:
                w.writerow([c['rating'], m['update'], c['support'], c['precision'], c['recall'], c['f1'], c['f1']*100])
    fig, axes = plt.subplots(2, 5, figsize=(16, 7), sharex=True, sharey=True)
    max_f1 = max(c['f1']*100 for m in metrics for c in m['per_class'])
    ymax = max(60, 10*(int(max_f1/10)+2))
    for i, ax in enumerate(axes.flat):
        ys = [m['per_class'][i]['f1']*100 for m in metrics]
        color = '#d97706' if ratings[i] == 4.0 else '#2563eb'
        ax.plot(steps, ys, 'o-', color=color, linewidth=2, markersize=6)
        for x, y in zip(steps, ys):
            ax.annotate(f'{y:.2f}', (x,y), xytext=(0,9), textcoords='offset points', ha='center', fontsize=10)
        ax.set_title(f'{ratings[i]:.1f} stars', fontsize=13, fontweight='bold')
        ax.set_ylim(0, ymax); ax.set_xticks(steps); ax.margins(x=.15)
        ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False)
        if i >= 5: ax.set_xlabel('Stage-2 step')
        if i % 5 == 0: ax.set_ylabel('F1 (%)')
    fig.suptitle('MovieLens: F1 by rating across completed validation checkpoints', fontsize=17, y=.99)
    fig.text(.5,.935,'Same 10,000 validation examples; 1,000 per rating. Step 0 = transferred KuaiSAR epoch-2 adapter, not base zero-shot.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,0,.995,.90))
    fig.savefig(OUT.with_suffix('.png'), dpi=170)
    fig.savefig(OUT.with_suffix('.svg'))
    plt.close(fig)
    header = ['评分'] + [('第二阶段训练前' if s == 0 else f'Step {s}') for s in steps] + ['相对训练前（百分点）', '相对上次（百分点）']
    lines = ['# MovieLens 各评分档 F1 历史', '',
             f'已完成验证步骤：{steps}。每次均为同一份10,000条验证集，每评分档1,000条。', '',
             '训练前起点为KuaiSAR完成2 epoch的step6876适配器，并非原始v8 zero-shot。表内F1以百分数显示，差值以百分点显示。', '',
             '| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---:']*len(header)) + '|']
    for i, rating in enumerate(ratings):
        ys = [m['per_class'][i]['f1']*100 for m in metrics]
        row = [f'{rating:.1f}'] + [f'{y:.2f}%' for y in ys] + [f'{ys[-1]-ys[0]:+.2f}', f'{ys[-1]-ys[-2]:+.2f}' if len(ys)>1 else '—']
        lines.append('| ' + ' | '.join(row) + ' |')
    ys = [m['macro_f1']*100 for m in metrics]
    row = ['Macro-F1'] + [f'{y:.2f}%' for y in ys] + [f'{ys[-1]-ys[0]:+.2f}', f'{ys[-1]-ys[-2]:+.2f}' if len(ys)>1 else '—']
    lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '![各档F1变化](decider_movielens_stage2_f1_history.png)', '',
              '[PNG](decider_movielens_stage2_f1_history.png) · [SVG](decider_movielens_stage2_f1_history.svg) · [CSV](decider_movielens_stage2_f1_history.csv)', '',
              '这是截至上述完成步骤的快照。可用 `CUDA_VISIBLE_DEVICES=\'\' .venv-decider/bin/python scripts/plot_decider_movielens_stage2_f1_history.py` 刷新，不触发模型推理或影响训练。']
    OUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'steps':steps,'outputs':[str(OUT.with_suffix(e)) for e in ['.png','.svg','.csv','.md']]}))


if __name__ == '__main__':
    main()
