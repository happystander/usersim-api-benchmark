#!/usr/bin/env python3
"""Plot sealed CPU rating reports; never run inference or alter their inputs."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('amazon_books', 'amazon_movies', 'google_local_2021_new_york')
DOMAIN_NAMES = ('Amazon Books', 'Amazon Movies', 'Google Local (New York)')
MODELS = ('base_zero_shot', 'stage1_step11078', 'candidate')
COLORS = ('#64748b', '#d97706', '#2563eb')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_report(directory, fixture=False):
    comparison = json.loads((directory / 'comparison.json').read_text())
    audit = json.loads((directory / 'paired_audit.json').read_text())
    require(comparison['audit'] == audit, 'Embedded and standalone audits differ')
    require(audit['all_paired_identities_equal'] and audit['n_questions'] == comparison['n_questions'] == 30000,
            'Report did not verify the same 30,000 questions')
    if fixture:
        require(comparison['self_check_only'] and audit['status'] == 'SELF_CHECK_PASS'
                and not audit['stage2_evaluation_complete'] and not audit['all_available_models_complete'],
                'Not an explicitly marked CPU self-check report')
    else:
        require(not comparison['self_check_only'] and audit['status'] == 'PASS'
                and audit['stage2_evaluation_complete'] and audit['all_available_models_complete'],
                'Formal stage2 evaluation and paired audit are not complete')
    require(set(comparison['models']) == set(MODELS), 'Unexpected comparison models')
    for model in MODELS:
        results = comparison['models'][model]['domains']
        require(set(results) == set(DOMAINS), 'Unexpected domains')
        for domain in DOMAINS:
            result = results[domain]
            require(result['n_questions'] == 10000, 'Incomplete domain result')
            classes = result['per_class']
            require([entry['rating'] for entry in classes] == [1, 2, 3, 4, 5]
                    and all(entry['support'] == 2000 for entry in classes), 'Expected five balanced rating classes')
            require(all(math.isfinite(entry['f1']) and 0 <= entry['f1'] <= 1 for entry in classes), 'Invalid F1')
            for metric in ('hard_pearson', 'expected_pearson'):
                value = result[metric]
                require(value is None or (math.isfinite(value) and -1 <= value <= 1), 'Invalid Pearson value')
    step = comparison['candidate_step']
    require(comparison['models']['candidate']['adapter']['progress']['update'] == step, 'Candidate checkpoint differs')
    require(comparison['models']['base_zero_shot']['adapter'] is None, 'Baseline has an adapter')
    require(comparison['models']['stage1_step11078']['adapter']['progress']['update'] == 11078, 'Wrong stage1 reference')
    return comparison, audit


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e2e8f0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#94a3b8')
    ax.tick_params(labelsize=10, color='#94a3b8')


def decorate(fig, axes, title, fixture):
    fig.suptitle(('CPU FIXTURE ONLY - ' if fixture else '') + title, fontsize=18, fontweight='bold', y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.11), ncol=3, frameon=False, fontsize=11)
    fig.text(0.5, 0.069, 'Same 30,000 test inputs: 10,000 per domain; 2,000 examples for each rating. Native 5-option probabilities, T=1.',
             ha='center', fontsize=10, color='#475569')
    note = ('Fixture uses saved stage1 predictions again; it is NOT a completed stage2 evaluation.' if fixture else
            'Stage2 starts from KuaiSAR step 6876. Stage1 step 11078 is a historical reference, not its starting checkpoint.')
    fig.text(0.5, 0.033, note, ha='center', fontsize=10, color='#b91c1c' if fixture else '#475569')
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.25, wspace=0.17)


def make_plots(report, out_dir, fixture):
    out_dir.mkdir(parents=True, exist_ok=True)
    step = report['candidate_step']
    labels = ('Original v8 zero-shot', 'Stage1 step 11078',
              'Fixture: stage1 reused' if fixture else f'Stage2 step {step}')
    prefix = 'fixture_decider_stage2_rating_ood' if fixture else 'decider_stage2_rating_ood'
    outputs = []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.facecolor': 'white', 'axes.labelsize': 11})
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), sharey=True)
    maximum = max(entry['f1'] for m in MODELS for d in DOMAINS for entry in report['models'][m]['domains'][d]['per_class'])
    ceiling = min(1.05, max(0.3, math.ceil((maximum + 0.075) * 10) / 10))
    x = np.arange(5); width = 0.25
    for ax, domain, title in zip(axes, DOMAINS, DOMAIN_NAMES):
        for i, model in enumerate(MODELS):
            values = [entry['f1'] for entry in report['models'][model]['domains'][domain]['per_class']]
            bars = ax.bar(x + (i - 1) * width, values, width=width, label=labels[i], color=COLORS[i])
            ax.bar_label(bars, labels=[f'{value:.1%}' for value in values], padding=3, fontsize=8, rotation=90)
        ax.set_title(title, fontsize=14, pad=12)
        ax.set_xticks(x, ['1', '2', '3', '4', '5'])
        ax.set_xlabel('True rating (stars)')
        ax.set_ylim(0, ceiling)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        style_axis(ax)
    axes[0].set_ylabel('Per-rating F1')
    decorate(fig, axes, 'OOD rating prediction - F1 by rating', fixture)
    for extension in ('png', 'svg'):
        path = out_dir / f'{prefix}_f1.{extension}'
        fig.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharey=True)
    all_values = [report['models'][m]['domains'][d][k] for m in MODELS for d in DOMAINS
                  for k in ('hard_pearson', 'expected_pearson')]
    finite = [v for v in all_values if v is not None]
    low = min(0.0, math.floor((min(finite, default=0.0) - 0.05) * 10) / 10)
    high = max(0.3, math.ceil((max(finite, default=0.0) + 0.075) * 10) / 10)
    x = np.arange(3)
    for ax, metric, title in zip(axes, ('hard_pearson', 'expected_pearson'),
                                ('Pearson: argmax rating vs. gold', 'Pearson: expected rating vs. gold')):
        for i, model in enumerate(MODELS):
            values = [report['models'][model]['domains'][domain][metric] for domain in DOMAINS]
            bars = ax.bar(x + (i - 1) * width, [0 if v is None else v for v in values],
                          width=width, label=labels[i], color=COLORS[i])
            ax.bar_label(bars, labels=['NA' if v is None else f'{v:.3f}' for v in values], padding=4, fontsize=10)
        ax.set_title(title, fontsize=14, pad=12)
        ax.set_xticks(x, ['Amz. Books', 'Amz. Movies', 'Google Local\nNew York'])
        ax.set_ylim(max(-1.05, low), min(1.05, high))
        ax.axhline(0, linewidth=0.8, color='#94a3b8')
        style_axis(ax)
    axes[0].set_ylabel('Pearson correlation coefficient r')
    decorate(fig, axes, 'OOD rating prediction - Pearson comparison', fixture)
    for extension in ('png', 'svg'):
        path = out_dir / f'{prefix}_pearson.{extension}'
        fig.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'runs/decider_stage2_rating_ood_20260929')
    parser.add_argument('--fixture', action='store_true', help='Only accept marked self-check inputs; output must be outside the project')
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    directory = args.campaign.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else ROOT / 'results'
    if args.fixture:
        require(args.out_dir is not None and not out_dir.is_relative_to(ROOT), 'Fixture needs an external --out-dir')
    report, audit = read_report(directory, fixture=args.fixture)
    outputs = make_plots(report, out_dir, args.fixture)
    provenance = {'created_at': datetime.now().astimezone().isoformat(), 'fixture_only': args.fixture,
                  'audit_status': audit['status'], 'candidate_step': report['candidate_step'],
                  'source_files': {str(directory / name): sha256(directory / name)
                                   for name in ('comparison.json', 'paired_audit.json')},
                  'script_sha256': sha256(Path(__file__).resolve()),
                  'output_files': {str(path): sha256(path) for path in outputs}}
    prefix = 'fixture_decider_stage2_rating_ood' if args.fixture else 'decider_stage2_rating_ood'
    metadata = out_dir / f'{prefix}_plots.json'
    metadata.write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({'status': 'FIXTURE_PLOTS' if args.fixture else 'PASS', 'files': list(provenance['output_files']),
                      'provenance': str(metadata)}), flush=True)


if __name__ == '__main__':
    main()
