#!/usr/bin/env python3
"""Plot completed Decider general-retention and in-domain evaluations, CPU only."""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/decider_capability_visuals'
BENCH = ROOT / 'runs/decider_general_benchmarks_step3506_20260926'
RUN = ROOT / 'runs/decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_gpu0_7_v3_balancedval'
LABELS = {'mmlu': 'MMLU', 'arc_challenge': 'ARC-Challenge', 'arc_easy': 'ARC-Easy',
          'hellaswag': 'HellaSwag', 'piqa': 'PIQA', 'winogrande': 'WinoGrande'}
BINARY = ('click', 'like', 'follow', 'share', 'complete_view', 'short_view', 'over_duration', 'long_view')
ORDINAL = ('watch_time', 'watch_ratio')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    sources = {}
    def sourced(path):
        sources[str(path.relative_to(ROOT))] = sha(path)
        return read(path)

    audit = sourced(ROOT / 'results/decider_general_benchmark_paired_audit.json')
    assert audit['status'] == 'PASS'
    assert audit['paired']['identical_run_configuration_except_adapter']
    metrics = {}
    for stage in ('base', 'trained'):
        marker = sourced(BENCH / stage / 'COMPLETE')
        path = BENCH / stage / 'metrics.json'
        metrics[stage] = sourced(path)
        assert sha(path) == marker['files_sha256']['metrics.json']
        assert metrics[stage]['n_questions'] == 30737
    assert metrics['base']['adapter'] is None
    assert metrics['trained']['adapter']['progress']['update'] == 3506
    assert metrics['base']['protocol'] == metrics['trained']['protocol']
    assert metrics['base']['base'] == metrics['trained']['base']
    csv_source = ROOT / 'results/decider_general_benchmark_comparison.csv'
    sources[str(csv_source.relative_to(ROOT))] = sha(csv_source)
    with csv_source.open(newline='') as f:
        csv_rows = {r['benchmark']: r for r in csv.DictReader(f)}

    rng = np.random.default_rng(20260926)
    general = []
    for task, label in LABELS.items():
        base, trained = (metrics[stage]['benchmarks'][task] for stage in ('base', 'trained'))
        n = base['n_questions']
        assert n == trained['n_questions']
        for stage, m in (('base', base), ('trained', trained)):
            task_file = BENCH / stage / 'tasks' / f'{task}.metrics.json'
            prediction_file = BENCH / stage / 'tasks' / f'{task}.predictions.jsonl'
            task_audit = audit['runs'][stage]['tasks'][task]
            assert task_audit['status'] == 'PASS'
            assert sha(task_file) == task_audit['metrics_sha256']
            assert sha(prediction_file) == task_audit['predictions_sha256']
            sources[str(task_file.relative_to(ROOT))] = task_audit['metrics_sha256']
            sources[str(prediction_file.relative_to(ROOT))] = task_audit['predictions_sha256']
            assert math.isclose(float(csv_rows[task][f'{stage}_accuracy']), m['accuracy'], abs_tol=1e-12)
            assert m['correct'] == sum(m['confusion_matrix'][k][k] for k in range(len(m['confusion_matrix'])))
        paired = audit['paired'][task]
        gain, loss = paired['trained_correct_base_wrong'], paired['base_correct_trained_wrong']
        assert paired['identical_input_identity_labels_metadata_tokens']
        assert paired['n_questions'] == n
        assert gain - loss == trained['correct'] - base['correct']
        # For accuracy delta, resampling paired questions is exactly equivalent
        # to multinomial resampling of outcomes (+1, -1, 0).
        draws = rng.multinomial(n, [gain / n, loss / n, 1 - (gain + loss) / n], size=20000)
        lo, hi = np.quantile((draws[:, 0] - draws[:, 1]) / n * 100, [.025, .975])
        general.append({'benchmark': task, 'label': label, 'n_questions': n,
                        'base_accuracy': base['accuracy'], 'step3506_accuracy': trained['accuracy'],
                        'delta_accuracy_pp': (trained['accuracy'] - base['accuracy']) * 100,
                        'paired_bootstrap_ci95_low_pp': float(lo), 'paired_bootstrap_ci95_high_pp': float(hi),
                        'base_nll': base['nll'], 'step3506_nll': trained['nll'],
                        'corrected_questions': gain, 'newly_wrong_questions': loss})

    config = sourced(RUN / 'run_config.json')
    with (RUN / 'training.jsonl').open() as f:
        completed = {x['update'] for line in f if (x := json.loads(line))['event'] == 'evaluation_complete'}
    kuai = []
    for path in sorted((RUN / 'evaluations').glob('validation_step[0-9]*.json')):
        m = read(path)
        if m['update'] not in completed:
            continue
        sourced(path)
        assert not m['smoke'] and m['n_questions'] == m['evaluated_records'] == 19996
        assert m['validation_manifest_sha256'] == config['validation_sha256'] and m['temperature'] == 1
        assert path.with_name(path.stem + '_predictions.jsonl').is_file()
        confusion = {k: 0 for k in ('tp', 'fp', 'fn', 'tn')}
        for action in BINARY:
            a = m['actions'][action]
            assert (a['n'], a['positives'], a['negatives']) == (2000, 1000, 1000)
            for k in confusion:
                confusion[k] += a['confusion_at_05'][k]
        correct = confusion['tp'] + confusion['tn']
        for action in ORDINAL:
            a = m['actions'][action]
            assert a['n'] == 1998 and a['bin_counts'] == [333] * 6
            assert [sum(row) for row in a['confusion_matrix']] == a['bin_counts']
            correct += sum(a['confusion_matrix'][k][k] for k in range(6))
        f1 = 2 * confusion['tp'] / (2 * confusion['tp'] + confusion['fp'] + confusion['fn'])
        assert correct == m['classification_summary']['correct_questions']
        assert math.isclose(f1, m['classification_summary']['binary_positive_micro_f1_at_05'], abs_tol=1e-12)
        kuai.append({'step': m['update'], 'n_questions_accuracy': 19996,
                     'n_questions_binary_positive_micro_f1': 16000,
                     'overall_accuracy': correct / 19996, 'binary_positive_micro_f1': f1, 'nll': m['nll']})
    assert [r['step'] for r in kuai] == [0, 1000, 2000, 3000, 3438]

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv('general_benchmarks.csv', general)
    write_csv('general_kuaisar_trajectory.csv', kuai)
    metadata = {'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
                'general_checkpoint': 3506, 'latest_kuaisar_checkpoint': 3438,
                'general': general, 'kuaisar': kuai, 'source_sha256': sources,
                'bootstrap': {'seed': 20260926, 'replicates': 20000,
                              'method': 'paired question bootstrap, percentile 95%; unadjusted for six comparisons'},
                'limitations': ['General results are step 3506; KuaiSAR last point is step 3438, not the same checkpoint.',
                                'General protocol is native zero-shot option-letter argmax T=1, not lm-eval acc_norm.',
                                'Six general benchmark families were used in released v8; this measures retention, not unseen-task generalization.',
                                'Bootstrap is conditional on fixed model and these tasks; question independence is assumed.',
                                'KuaiSAR F1 uses 16000 binary positive-class questions; accuracy uses all 19996 questions.',
                                'Training includes 10000 MMLU auxiliary_train questions; no exact overlap found with this MMLU test set.',
                                'No equivalence test or prespecified acceptable forgetting margin was defined.']}
    (OUT / 'general_capabilities_sources.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')

    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size': 11, 'axes.unicode_minus': False, 'svg.fonttype': 'path',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.8, 6.3), gridspec_kw={'width_ratios': [1.05, 1]})
    fig.patch.set_facecolor('#f7f9fc')
    for axis in (ax, bx):
        axis.set_facecolor('white')
        axis.grid(alpha=.18, color='#64748b')
        axis.set_axisbelow(True)
    fig.suptitle('微调能力画像：通用知识保持，以及推荐行为的域内收益', fontsize=18, weight='bold', x=.055, ha='left', y=.98)
    ax.set_title('通用测评：原始 v8 → step 3506', loc='left', pad=20, fontsize=13, weight='bold')
    ax.axvline(0, color='#94a3b8', lw=1.2, ls='--')
    for i, r in enumerate(general):
        color = '#0f766e' if r['delta_accuracy_pp'] >= 0 else '#c65d35'
        d = r['delta_accuracy_pp']
        ax.errorbar(d, i, xerr=[[d - r['paired_bootstrap_ci95_low_pp']],
                               [r['paired_bootstrap_ci95_high_pp'] - d]],
                    fmt='o', color=color, capsize=4, markersize=7, lw=2)
        ax.text(1.49, i, f'{d:+.2f}', va='center', ha='right', color=color, weight='bold')
    ax.set_yticks(range(len(general)),
                  [f"{r['label']}\n{r['base_accuracy']:.2%} → {r['step3506_accuracy']:.2%}" for r in general])
    ax.set_ylim(5.55, -.7)
    ax.set_xlim(-1.75, 1.62)
    ax.set_xticks([-1.5, -1, -.5, 0, .5, 1, 1.5])
    ax.set_xlabel('Accuracy 变化（百分点）\n越往右，微调后越好')
    ax.text(1.49, -.7, 'Δ pp', ha='right', va='bottom', fontsize=10, color='#64748b')

    bx.set_title('KuaiSAR：固定均衡验证集的训练轨迹', loc='left', pad=20, fontsize=13, weight='bold')
    steps = [r['step'] for r in kuai]
    acc = [r['overall_accuracy'] * 100 for r in kuai]
    f1 = [r['binary_positive_micro_f1'] * 100 for r in kuai]
    bx.plot(steps, acc, marker='o', color='#2563eb', lw=2.5, label='总体 Accuracy（19,996 题）')
    bx.plot(steps, f1, marker='s', color='#9333ea', lw=2.5, label='二分类正类 micro-F1（16,000 题）')
    for values, color, dy in [(acc, '#2563eb', -4), (f1, '#9333ea', 4)]:
        bx.text(0, values[0] + dy, f'{values[0]:.2f}%', color=color, ha='center', fontsize=10)
        bx.text(steps[-1] + 65, values[-1] + (1 if color == '#9333ea' else -1), f'{values[-1]:.2f}%',
                color=color, ha='left', va='center', fontsize=11, weight='bold')
    bx.set_xlim(-160, 4080)
    bx.set_ylim(-3, 80)
    bx.set_xticks([0, 1000, 2000, 3000, 3438], ['0\n原始 v8', '1000', '2000', '3000', '3438'])
    bx.set_ylabel('百分比（%）')
    bx.set_xlabel('训练 step（最新完整域内测评为 3438）')
    bx.legend(loc='lower right', frameon=True, fontsize=10)
    bx.text(.43, .40, f"Accuracy：+{acc[-1] - acc[0]:.2f} 个百分点\nNLL：{kuai[0]['nll']:.3f} → {kuai[-1]['nll']:.3f}",
            transform=bx.transAxes, color='#334155', fontsize=11,
            bbox={'boxstyle': 'round,pad=.6', 'facecolor': '#f1f5f9', 'edgecolor': 'none'})
    fig.text(.055, .064, '左图横线：配对逐题 bootstrap 95% 区间（20,000 次，未校正多重比较）；小幅升降需结合区间判断。', color='#475569', fontsize=9.5)
    fig.text(.055, .025, '两个面板的微调 checkpoint 不同：通用为 3506，域内最新为 3438。训练含 10,000 条 MMLU auxiliary_train；两图不构成同一 checkpoint 的能力总分。', color='#475569', fontsize=9.5)
    fig.subplots_adjust(left=.145, right=.985, top=.835, bottom=.23, wspace=.29)
    for suffix in ('png', 'svg'):
        fig.savefig(OUT / f'general_capability_overview.{suffix}', dpi=180, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
    print(json.dumps({'status': 'PASS', 'outputs': [str(p.relative_to(ROOT)) for p in sorted(OUT.glob('general_*'))],
                      'general_deltas_pp': {r['label']: r['delta_accuracy_pp'] for r in general}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
