#!/usr/bin/env python3
"""Audit and plot saved KuaiSAR validation correlations; no model inference."""
from collections import defaultdict
from datetime import datetime
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from compute_decider_validation_pearson import ROOT, RUN, NAMES, sha, corr


def fmt(value, digits=4):
    return 'NA' if value is None else f'{value:.{digits}f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    run = args.run.resolve()
    events = [json.loads(line) for line in (run / 'training.jsonl').read_text().splitlines()]
    completed = {r['update'] for r in events if r.get('event') == 'evaluation_complete'}
    config = json.loads((run / 'run_config.json').read_text())
    inherited = json.loads((run / 'inherited_history.json').read_text())['sha256']
    prior_audit = json.loads((ROOT / 'results/decider_epoch1_paired_audit.json').read_text())
    assert prior_audit['status'] == 'PASS'
    results, sources, identities = [], {}, None
    steps = []
    for mp in sorted((run / 'evaluations').glob('validation_step[0-9]*.json')):
        m = json.loads(mp.read_text())
        step = m['update']
        if step not in completed:
            continue
        pp = mp.with_name(mp.stem + '_predictions.jsonl')
        assert m['split'] == 'validation' and m['temperature'] == 1
        assert m['validation_manifest_sha256'] == config['validation_sha256']
        for path in (mp, pp):
            relative = str(path.relative_to(run))
            if relative in inherited:
                assert sha(path) == inherited[relative], f'Inherited file changed: {path}'
        if str(step) in prior_audit['sources']:
            spec = prior_audit['sources'][str(step)]
            assert sha(mp) == spec['metrics_sha256'] and sha(pp) == spec['predictions_sha256']
        rows = [json.loads(line) for line in pp.open()]
        assert len(rows) == m['n_questions'] == m['evaluated_records'] == 19996
        assert [r['index'] for r in rows] == list(range(19996))
        identity = [(r['index'], r['ex_id'], r['action'], r['label'], r['metadata']) for r in rows]
        if identities is None:
            identities = identity
        else:
            assert identity == identities, f'Question identity differs at step {step}'
        groups = defaultdict(list)
        for r in rows:
            assert r['domain'] == 'kuaisar' and r['label'] == r['metadata']['label']
            groups[r['action']].append(r)
        assert set(groups) == set(NAMES)
        total_correct = 0
        for action, title in NAMES.items():
            records = groups[action]
            y = np.array([r['label'] for r in records], dtype=int)
            p = np.array([r['probabilities'] for r in records], dtype=float)
            z = np.array([r['logits'] for r in records], dtype=float)
            z = np.exp(z - z.max(axis=1, keepdims=True)); reconstructed = z / z.sum(axis=1, keepdims=True)
            assert np.allclose(p, reconstructed, atol=2e-6, rtol=0)
            assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-6)
            ordinal = action in ('watch_time', 'watch_ratio')
            k = 6 if ordinal else 2
            assert p.shape == (1998 if ordinal else 2000, k)
            assert np.array_equal(np.bincount(y, minlength=k), [333]*6 if ordinal else [1000]*2)
            hard = np.argmax(p, axis=1) if ordinal else (p[:, 1] >= .5).astype(int)
            score = p @ np.arange(k) if ordinal else p[:, 1]
            cm = np.zeros((k, k), dtype=int); np.add.at(cm, (y, hard), 1)
            if ordinal:
                assert cm.tolist() == m['actions'][action]['confusion_matrix']
            else:
                actual = {'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]), 'fn': int(cm[1, 0]), 'tp': int(cm[1, 1])}
                assert actual == m['actions'][action]['confusion_at_05']
            total_correct += int(np.trace(cm))
            results.append({'step': step, 'action': action, 'title': title, 'n': len(y),
                            'kind': 'ordinal_bin' if ordinal else 'binary',
                            'hard_pearson': corr(hard, y), 'score_pearson': corr(score, y),
                            'constant_hard_prediction': bool(np.std(hard) == 0),
                            'constant_score': bool(np.std(score) == 0)})
        assert total_correct == m['classification_summary']['correct_questions']
        sources[str(step)] = {'predictions': str(pp), 'predictions_sha256': sha(pp),
                              'metrics': str(mp), 'metrics_sha256': sha(mp), 'n': len(rows)}
        steps.append(step)
    assert steps and len(results) == 10 * len(steps)
    lookup = {(r['step'], r['action']): r for r in results}
    stem = ROOT / 'results/decider_kuaisar_pearson_history'
    report = {'created_at': datetime.now().astimezone().isoformat(), 'run': str(run), 'steps': steps,
              'validation_manifest_sha256': config['validation_sha256'], 'sources': sources,
              'identity_and_confusion_audit': 'PASS',
              'protocol': {'binary_hard': 'P(yes)>=0.5', 'binary_score': 'P(yes)',
                           'ordinal_hard': 'argmax bin index', 'ordinal_score': 'sum(index*probability), index=0..5',
                           'constant_prediction': 'undefined Pearson -> null/NA, never zero',
                           'pooled_mixed_tasks': 'not computed', 'inference_performed': False},
              'results': results}
    stem.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    with stem.with_suffix('.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    lines = ['# KuaiSAR 历史验证 Pearson', '',
             f"结果快照：{report['created_at']}。只使用有完成事件的现成验证预测；各 step 是相同的 19,996 题。Step 0 为已有原始 v8 基线，没有新增任何模型推理。", '',
             '二分类每动作 2,000 题，GT 正负各半；六档每任务 1,998 题，每档 333。不同任务单独计算，不混合成总体 Pearson。', '']
    for key, title in [('score_pearson', '概率分数与 GT'), ('hard_pearson', '最终预测与 GT')]:
        lines += [f'## {title}', '', '| 动作／任务 | ' + ' | '.join(str(s) for s in steps) + ' |',
                  '|---|' + '---:|' * len(steps)]
        for action, name in NAMES.items():
            lines.append('| ' + name + ' | ' + ' | '.join(fmt(lookup[s, action][key]) for s in steps) + ' |')
        lines += ['']
    lines += ['概率分数：二分类使用 P(是) 与 GT 0/1；六档使用期望档位与真实档位。六档区间不等宽且末档开放，因此不是实际观看秒数或观看比例的相关系数。', '',
              '最终预测：二分类沿用 P(是)≥0.5，六档取 argmax。NA 表示预测恒定、方差为零，Pearson 无定义；不能当成 0。', '',
              f'![概率分数 Pearson 曲线]({stem.with_suffix(".png").name})', '',
              f'[完整 CSV]({stem.with_suffix(".csv").name}) · [原始数值与来源 SHA]({stem.with_suffix(".json").name})', '']
    stem.with_suffix('.md').write_text('\n'.join(lines))
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), layout='constrained', sharey=True)
    panels = [('互动行为 · P(是)', ['click', 'like', 'follow', 'share']),
              ('观看行为 · P(是)', ['complete_view', 'short_view', 'over_duration', 'long_view']),
              ('观看六档 · 期望档位', ['watch_time', 'watch_ratio'])]
    colors = ['#1976b8', '#d66a21', '#249477', '#8657b3']
    for ax, (title, actions) in zip(axes, panels):
        for color, action in zip(colors, actions):
            ys = [lookup[s, action]['score_pearson'] for s in steps]
            ax.plot(steps, [np.nan if y is None else y for y in ys], 'o-', lw=1.8, ms=4, color=color,
                    label=NAMES[action].replace('／正向隐式反馈', ''))
        ax.set_title(title, fontsize=12)
        tick_stride = max(1000, int(np.ceil(max(steps) / 6000)) * 1000)
        ticks = steps if len(steps) <= 7 else list(range(0, max(steps) + 1, tick_stride))
        ax.set_xticks(ticks, ['0\n原始 v8' if s == 0 else str(s) for s in ticks], fontsize=8.5)
        ax.set_xlabel('Checkpoint step'); ax.set_ylim(-.12, .70)
        ax.axhline(0, color='#bbbbbb', lw=.8); ax.grid(alpha=.15)
        ax.legend(loc='upper left', frameon=False, fontsize=9)
    axes[0].set_ylabel('Pearson r（概率分数与 GT）')
    fig.suptitle('KuaiSAR：各 checkpoint 的概率相关性', fontsize=18, fontweight='bold')
    fig.get_layout_engine().set(rect=(0, .075, 1, .93))
    fig.text(.5, .015, '相同 19,996 题；使用现成预测。六档相关性基于档位编号，不是实际秒数或观看比例。', ha='center', fontsize=10)
    for ext in ('png', 'svg'):
        fig.savefig(stem.with_suffix('.' + ext), dpi=180, facecolor='white')
    plt.close(fig)
    print(json.dumps({'steps': steps, 'soft': {a: [lookup[s, a]['score_pearson'] for s in steps] for a in NAMES},
                      'undefined_hard': [(s, a) for s in steps for a in NAMES if lookup[s, a]['hard_pearson'] is None],
                      'report': str(stem.with_suffix('.md'))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
