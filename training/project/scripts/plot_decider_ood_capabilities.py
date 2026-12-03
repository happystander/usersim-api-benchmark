#!/usr/bin/env python3
"""CPU-only, reproducible diagnostics from completed OOD predictions."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider_ood_ratings_20260926'
OUT = ROOT / 'results/decider_capability_visuals'
DOMAINS = ['amazon_movies', 'amazon_books', 'google_local_2021_new_york']
NAMES = ['Movies', 'Books', 'Google Local · New York']
COLORS = ['#247ba0', '#e58b26', '#7a5195']
STEPS = [3438, 3506, 3554]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 10,
                         'axes.unicode_minus': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    manifest = {'created_at': datetime.now().astimezone().isoformat(), 'step': 3554,
                'scope': 'Fixed balanced OOD subsets. No base comparison or hidden-state inference.',
                'calibration': 'Top-label ECE, 10 equal-width bins [0,1], all bins count; plot bins with n>=30.',
                'sources': {}, 'domains': {}}
    metrics = {}
    for step in STEPS:
        directory = RUN / f'step_{step:08d}'
        complete = read(directory / 'COMPLETE')
        metric_path = directory / 'metrics.json'
        assert sha(metric_path) == complete['files_sha256']['metrics.json']
        metrics[step] = read(metric_path)['domains']
        manifest['sources'][str(metric_path)] = sha(metric_path)
    all_stats = []
    for domain in DOMAINS:
        d = RUN / 'step_00003554/domains'
        marker = read(d / f'{domain}.COMPLETE')
        path = d / f'{domain}.predictions.jsonl'
        assert sha(path) == marker['predictions_sha256']
        manifest['sources'][str(path)] = sha(path)
        rows = [json.loads(line) for line in path.open()]
        p = np.array([r['probabilities'] for r in rows], dtype=np.float64)
        gold = np.array([r['answer_index'] for r in rows])
        pred = np.argmax(p, axis=1)
        assert len(rows) == 10000 and np.array_equal(np.bincount(gold, minlength=5), [2000]*5)
        assert np.allclose(p.sum(axis=1), 1, atol=1e-6)
        assert all(r['prediction'] == int(v) for r, v in zip(rows, pred))
        matrix = np.zeros((5, 5), dtype=int)
        np.add.at(matrix, (gold, pred), 1)
        m = metrics[3554][domain]
        assert np.array_equal(matrix, m['confusion_matrix'])
        correct, confidence = pred == gold, p.max(axis=1)
        bin_id = np.minimum((confidence * 10).astype(int), 9)
        bins = []
        for b in range(10):
            mask = bin_id == b
            n = int(mask.sum())
            bins.append({'lo': b / 10, 'hi': (b+1) / 10, 'n': n,
                         'confidence': float(confidence[mask].mean()) if n else None,
                         'accuracy': float(correct[mask].mean()) if n else None})
        ece = sum(b['n'] / len(rows) * abs(b['confidence'] - b['accuracy']) for b in bins if b['n'])
        stats = {'n': len(rows), 'accuracy': float(correct.mean()),
                 'macro_f1': m['macro_f1'], 'mae': m['mae'],
                 'mean_confidence': float(confidence.mean()), 'ece_10': ece,
                 'high_score_prediction_rate': float((pred >= 3).mean()),
                 'confusion_matrix': matrix.tolist(), 'calibration_bins': bins,
                 'predicted_counts': matrix.sum(axis=0).tolist(),
                 'per_class_f1': [x['f1'] for x in m['per_class']]}
        assert abs(stats['accuracy'] - m['accuracy']) < 1e-10
        manifest['domains'][domain] = stats
        all_stats.append(stats)

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.1), layout='constrained')
    fig.suptitle('Decider 微调模型：跨域能力诊断', fontsize=21, fontweight='bold')
    ax = axes[0, 0]
    markers = ['s', '^', 'o']
    for d, name, color in zip(DOMAINS, NAMES, COLORS):
        x = [metrics[s][d]['accuracy'] * 100 for s in STEPS]
        y = [metrics[s][d]['macro_f1'] * 100 for s in STEPS]
        ax.plot(x, y, color=color, alpha=.35, lw=1.5)
        for k, (xx, yy) in enumerate(zip(x, y)):
            ax.scatter(xx, yy, color=color, marker=markers[k], s=55 if k<2 else 145,
                       edgecolors='white', linewidth=.6, zorder=3)
        offset = [(10, 12), (10, -25), (-25, 18)][DOMAINS.index(d)]
        ax.annotate(f'{name}\n{x[-1]:.2f}% / {y[-1]:.2f}%', (x[-1], y[-1]),
                    xytext=offset, textcoords='offset points', fontsize=10, color=color)
    for step, marker in zip(STEPS, markers):
        ax.scatter([], [], color='#555555', marker=marker, s=55, label=f'step {step}')
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    ax.set(xlim=(30.35, 34), ylim=(24, 30.9), xlabel='Accuracy (%) → 越高越好',
           ylabel='macro-F1 (%) → 越高越好', title='A · 正确率与各档均衡表现（坐标局部放大）')
    ax.grid(alpha=.16)

    ax = axes[0, 1]
    f1 = np.array([s['per_class_f1'] for s in all_stats]) * 100
    im = ax.imshow(f1, cmap='YlGnBu', vmin=0, vmax=60, aspect='auto')
    ax.set_xticks(range(5), [f'{r} 分' for r in range(1, 6)])
    ax.set_yticks(range(3), ['Movies', 'Books', 'Google Local'])
    for i in range(3):
        for j in range(5):
            ax.text(j, i, f'{f1[i,j]:.1f}%', ha='center', va='center',
                    color='white' if f1[i,j] > 35 else '#16283b', fontsize=12)
    ax.set_title('B · 每个评分档的 F1：step 3554')
    fig.colorbar(im, ax=ax, shrink=.78, label='F1 (%)')

    ax = axes[1, 0]
    ax.plot([20, 100], [20, 100], '--', color='#999999', lw=1.2, label='理想校准：置信度 = 正确率')
    for name, color, stats in zip(NAMES, COLORS, all_stats):
        bins = [b for b in stats['calibration_bins'] if b['n'] >= 30]
        x, y = [b['confidence']*100 for b in bins], [b['accuracy']*100 for b in bins]
        ax.plot(x, y, '.-', color=color, label=f'{name.split(" ·")[0]} · ECE {100*stats["ece_10"]:.1f}%')
    ax.set(xlim=(20, 100), ylim=(0, 100), xlabel='最高选项概率 / 置信度 (%)',
           ylabel='该置信度区间内的实际正确率 (%)', title='C · 置信度是否可靠：step 3554')
    ax.legend(frameon=False, fontsize=8.5, loc='upper left')
    ax.grid(alpha=.16)
    ax.text(.98, .03, '低于虚线表示过度自信\n10 个等宽分箱；仅绘制 n ≥ 30 的分箱',
            ha='right', transform=ax.transAxes, fontsize=8.5, color='#555555')

    ax = axes[1, 1]
    x = np.arange(5)
    for k, (name, color, stats) in enumerate(zip(NAMES, COLORS, all_stats)):
        vals = np.array(stats['predicted_counts']) / 100
        ax.bar(x+(k-1)*.23, vals, width=.22, color=color, label=name.split(' ·')[0])
    ax.axhline(20, ls='--', color='#555555', label='真实分布：每档 20%')
    ax.set_xticks(x, [f'{r} 分' for r in range(1, 6)])
    ax.set(ylim=(0, 65), ylabel='预测为该评分的比例 (%)', title='D · 是否偏爱某个答案：step 3554')
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=.16)
    fig.get_layout_engine().set(rect=(0, .06, 1, .95))
    fig.text(.5, .025, '每域 10,000 题；真实 1–5 分各 2,000 题。三域是本次 LoRA 的域外测试；本图不估计微调相对原始模型的增益。',
             ha='center', fontsize=10, color='#555555')
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'ood_capability_dashboard.{ext}', dpi=170)
    plt.close(fig)
    (OUT / 'ood_capability_stats.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({d: {k: v for k, v in s.items() if k in ['accuracy', 'mean_confidence', 'ece_10', 'high_score_prediction_rate']}
                      for d, s in manifest['domains'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
