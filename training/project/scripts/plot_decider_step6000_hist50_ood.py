#!/usr/bin/env python3
"""Plot completed history>=50 OOD reports, with domain-specific sample counts."""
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
NAMES = ('Amazon Books', 'Amazon Movies', 'Google Local (New York)')
MODELS = ('base_zero_shot', 'step2000', 'step3000', 'candidate')
LABELS = ('Original v8 zero-shot', 'Stage2 step 2000', 'Stage2 step 3000', 'Stage2 step 6000')
COLORS = ('#64748b', '#2563eb', '#d97706', '#059669')
STEM = 'decider_stage2_step6000_hist50_ood'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_completed_report(directory):
    payload = json.loads((directory / 'comparison.json').read_text())
    audit = json.loads((directory / 'paired_audit.json').read_text())
    require(payload['audit'] == audit, 'Embedded and standalone audits differ')
    require(audit['status'] == 'PASS' and audit['all_available_models_complete']
            and audit['stage2_evaluation_complete'] and audit['all_paired_identities_equal']
            and not payload.get('self_check_only', False), 'Formal paired evaluation has not passed')
    require(payload['candidate_step'] == 6000 and set(payload['models']) == set(MODELS), 'Expected raw base, stage2 steps 2000, 3000 and 6000')
    require(payload['models']['base_zero_shot']['adapter'] is None, 'Baseline unexpectedly has an adapter')
    require(payload['models']['candidate']['adapter']['progress']['update'] == 6000, 'Wrong candidate checkpoint')
    require(payload['models']['step2000']['adapter']['progress']['update'] == 2000, 'Wrong reference checkpoint')
    require(payload['models']['step3000']['adapter']['progress']['update'] == 3000, 'Wrong step3000 reference')
    require(all(payload['models'][model]['base'] == payload['models']['base_zero_shot']['base'] for model in MODELS), 'Different base models')
    counts = {}
    for model in MODELS:
        require(set(payload['models'][model]['domains']) == set(DOMAINS), 'Unexpected domains')
        require(audit['models'][model]['n_questions'] == payload['n_questions'], 'Audited model coverage differs')
        for domain in DOMAINS:
            metrics = payload['models'][model]['domains'][domain]
            n = metrics['n_questions']
            require(type(n) is int and 0 < n <= 10000 and n % 5 == 0, 'Invalid dynamic domain count')
            require(counts.setdefault(domain, n) == n, 'Models used different domain counts')
            classes = metrics['per_class']
            require([entry['rating'] for entry in classes] == [1, 2, 3, 4, 5]
                    and all(entry['support'] == n // 5 for entry in classes), 'Expected five balanced actual ratings')
            require(all(math.isfinite(entry['f1']) and 0 <= entry['f1'] <= 1 for entry in classes), 'Invalid per-class F1')
            for name in ('expected_pearson', 'expected_spearman'):
                value = metrics[name]
                require(value is None or (math.isfinite(value) and -1 <= value <= 1), 'Invalid correlation')
    total = sum(counts.values())
    require(total == payload['n_questions'] == audit['n_questions'] == audit['cache']['n_questions'], 'Dynamic suite coverage differs')
    require(audit['cache']['native_token_hashes_recomputed'] == total, 'Incomplete native input audit')
    return payload, audit, counts


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e2e8f0', linewidth=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#94a3b8')
    ax.tick_params(labelsize=10, color='#94a3b8')


def decorate(fig, axes, title, total):
    fig.suptitle(title, fontsize=18, fontweight='bold', y=.975)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .152), ncol=4, frameon=False, fontsize=11)
    footnotes = [
        f'Fixed history >=50 cohort: {total:,} users; at least 50 strictly earlier interactions visible within the 8k input.',
        'Same frozen inputs for all four models; base and steps 2000/3000 reuse verified results, step 6000 newly evaluated.',
        'Cohort differs from the earlier short-history tests. Correlations are across users, with one target per user.',
    ]
    for y, note in zip((.117, .079, .041), footnotes):
        fig.text(.5, y, note, ha='center', fontsize=10, color='#475569')
    fig.subplots_adjust(left=.057, right=.986, top=.825, bottom=.31, wspace=.17)


def write_plots(payload, counts, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.facecolor': 'white', 'axes.labelsize': 11})
    outputs = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8), sharey=True)
    maximum = max(entry['f1'] for model in MODELS for domain in DOMAINS
                  for entry in payload['models'][model]['domains'][domain]['per_class'])
    ceiling = min(1.2, max(.3, math.ceil((maximum + .14) * 10) / 10))
    x = np.arange(5); width = .19
    for ax, domain, name in zip(axes, DOMAINS, NAMES):
        for i, model in enumerate(MODELS):
            values = [entry['f1'] for entry in payload['models'][model]['domains'][domain]['per_class']]
            bars = ax.bar(x + (i - 1.5) * width, values, width=width, color=COLORS[i], label=LABELS[i])
            ax.bar_label(bars, labels=[f'{value:.1%}' for value in values], padding=3, fontsize=9, rotation=90)
        ax.set_title(f'{name}\nN={counts[domain]:,}; {counts[domain] // 5:,} per rating', fontsize=12.5, pad=12)
        ax.set_xticks(x, ['1', '2', '3', '4', '5'])
        ax.set_xlabel('True rating (stars)'); ax.set_ylim(0, ceiling)
        ax.set_yticks(np.arange(0, min(1, ceiling) + 1e-9, .1))
        ax.yaxis.set_major_formatter(PercentFormatter(1)); style(ax)
    axes[0].set_ylabel('Per-rating F1')
    decorate(fig, axes, 'Stage2 step 6000 vs. prior models - F1 by rating', sum(counts.values()))
    for extension in ('png', 'svg'):
        path = out / f'{STEM}_f1.{extension}'; fig.savefig(path, dpi=180); outputs.append(path)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), sharey=True)
    metrics = ('expected_pearson', 'expected_spearman')
    values = [payload['models'][model]['domains'][domain][metric]
              for model in MODELS for domain in DOMAINS for metric in metrics]
    finite = [value for value in values if value is not None]
    lower = max(-1.08, min(0, math.floor((min(finite, default=0) - .05) * 10) / 10))
    upper = min(1.08, max(.3, math.ceil((max(finite, default=0) + .075) * 10) / 10))
    x = np.arange(3)
    for ax, metric, title in zip(axes, metrics, ('Pearson: expected rating vs. gold', 'Spearman: expected rating vs. gold')):
        for i, model in enumerate(MODELS):
            values = [payload['models'][model]['domains'][domain][metric] for domain in DOMAINS]
            bars = ax.bar(x + (i - 1.5) * width, [0 if value is None else value for value in values],
                          width=width, color=COLORS[i], label=LABELS[i])
            ax.bar_label(bars, labels=['NA' if value is None else f'{value:.3f}' for value in values], padding=4, fontsize=9, rotation=90)
        ax.set_title(title, fontsize=13, pad=14)
        ax.set_xticks(x, [f'{name}\nN={counts[domain]:,}' for domain, name in zip(DOMAINS, ('Amz. Books', 'Amz. Movies', 'Google Local NY'))])
        ax.set_ylim(lower, upper); ax.axhline(0, color='#94a3b8', linewidth=.8); style(ax)
    axes[0].set_ylabel('Correlation coefficient')
    decorate(fig, axes, 'Stage2 step 6000 vs. prior models - expected-rating correlations', sum(counts.values()))
    for extension in ('png', 'svg'):
        path = out / f'{STEM}_correlations.{extension}'; fig.savefig(path, dpi=180); outputs.append(path)
    plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'runs/decider_stage2_step6000_hist50_ood_20260930')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args(); directory = args.campaign.resolve()
    payload, audit, counts = load_completed_report(directory)
    outputs = write_plots(payload, counts, args.out_dir.resolve())
    provenance = {'created_at': datetime.now().astimezone().isoformat(), 'audit_status': audit['status'],
                  'candidate_step': 6000, 'n_questions': sum(counts.values()), 'n_questions_by_domain': counts,
                  'new_baseline_evaluation': False, 'reused_reference_steps': [0, 2000, 3000], 'minimum_visible_history': 50,
                  'cache_manifest_sha256': audit['cache']['manifest_sha256'],
                  'source_files_sha256': {str(directory / name): digest(directory / name)
                                         for name in ('comparison.json', 'paired_audit.json')},
                  'script_sha256': digest(Path(__file__).resolve()),
                  'output_files_sha256': {str(path): digest(path) for path in outputs}}
    path = args.out_dir.resolve() / f'{STEM}_plots.json'
    path.write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'files': list(provenance['output_files_sha256']), 'provenance': str(path)}), flush=True)


if __name__ == '__main__':
    main()
