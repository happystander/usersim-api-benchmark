#!/usr/bin/env python3
"""Plot completed, paired Qwen/Decider hard-rating comparisons on CPU."""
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
COUNTS = {'amazon_books': 2985, 'amazon_movies': 3510, 'google_local_2021_new_york': 10000}
NAMES = ('Amazon Books', 'Amazon Movies', 'Google Local NY')
MODELS = ('base_zero_shot', 'step2000', 'step3000', 'step6000',
          'qwen25_7b_instruct', 'qwen3_8b_base')
LABELS = ('Decider v8 zero-shot', 'Decider step 2000', 'Decider step 3000',
          'Decider step 6000', 'Qwen2.5-7B-Instruct', 'Qwen3-8B-Base')
COLORS = ('#64748b', '#2563eb', '#d97706', '#059669', '#7c3aed', '#db2777')
METRICS = ('accuracy', 'macro_f1', 'hard_pearson_valid', 'hard_spearman_valid')
TITLES = ('Accuracy', 'Macro-F1', 'Pearson: hard rating vs. gold', 'Spearman: hard rating vs. gold')
STEM = 'qwen_hist50_ood_comparison'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_completed_report(directory):
    require((directory / 'COMPLETE').is_file(), 'Campaign is not complete')
    complete = json.loads((directory / 'COMPLETE').read_text())
    require(complete['comparison_sha256'] == digest(directory / 'comparison.json')
            and complete['report_sha256'] == digest(directory / 'report.md'),
            'Completed comparison/report seal changed')
    payload = json.loads((directory / 'comparison.json').read_text())
    audit = json.loads((directory / 'paired_audit.json').read_text())
    require(payload['audit'] == audit and audit['status'] == 'PASS'
            and audit['all_available_models_complete']
            and audit['all_paired_identities_GT_source_native_inputs_equal']
            and not payload.get('self_check_only', False), 'Formal paired audit has not passed')
    require(audit['all_qwen_parses_valid'],
            'Some Qwen parses failed; report valid-subset comparisons before plotting same-N hard correlations')
    require(set(payload['models']) == set(MODELS), 'Unexpected six-model comparison')
    require(payload['n_questions'] == audit['n_questions'] == audit['inputs']['n_questions'] == sum(COUNTS.values()),
            'Fixed cohort size changed')
    require(digest(directory / 'campaign.json') == audit['campaign_sha256'], 'Campaign SHA changed')
    for model in MODELS:
        require(set(payload['models'][model]['domains']) == set(DOMAINS), 'Unexpected domain list')
        for domain, n in COUNTS.items():
            values = payload['models'][model]['domains'][domain]
            require(values['n_questions'] == values['valid_metric_n'] == values['valid_count'] == n
                    and values['parse_failure_count'] == 0 and values['coverage'] == 1,
                    'Models do not have identical full valid cohorts')
            for metric in METRICS:
                value = values[metric]
                if metric in ('accuracy', 'macro_f1'):
                    require(value is not None and math.isfinite(value) and 0 <= value <= 1, 'Invalid accuracy/F1')
                else:
                    require(value is None or (math.isfinite(value) and -1 <= value <= 1), 'Invalid correlation')
    for model in MODELS[-2:]:
        proof = audit['models'][model]
        require(proof['status'] == 'PASS' and proof['n_questions'] == sum(COUNTS.values()),
                'Qwen prediction audit incomplete')
        path = Path(proof['directory']) / 'COMPLETE'
        require(digest(path) == proof['complete_sha256'], 'Qwen completion seal changed')
    return payload, audit


def write_plot(payload, out, fixture=False):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.8))
    x = np.arange(3); width = .125
    for ax, metric, title in zip(axes.flat, METRICS, TITLES):
        all_values = [payload['models'][m]['domains'][d][metric] for m in MODELS for d in DOMAINS]
        finite = [v for v in all_values if v is not None]
        maximum = max(finite, default=0)
        low = 0 if metric in ('accuracy', 'macro_f1') else min(0, math.floor((min(finite, default=0) - .04) * 10) / 10)
        high = min(1.15, max(.3, math.ceil((maximum + .13) * 10) / 10))
        for i, model in enumerate(MODELS):
            values = [payload['models'][model]['domains'][domain][metric] for domain in DOMAINS]
            bars = ax.bar(x + (i - 2.5) * width, [0 if v is None else v for v in values],
                          width=width, color=COLORS[i], label=LABELS[i])
            labels = [('NA' if v is None else (f'{v:.1%}' if metric in ('accuracy', 'macro_f1') else f'{v:.3f}')) for v in values]
            ax.bar_label(bars, labels=labels, padding=4, rotation=90, fontsize=9)
        ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
        ax.set_xticks(x, [f'{name}\nN={COUNTS[d]:,}' for d, name in zip(DOMAINS, NAMES)])
        ax.set_ylim(max(-1.1, low), high)
        if metric in ('accuracy', 'macro_f1'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylabel('Share of fixed cohort' if metric == 'accuracy' else 'Five-class macro-F1')
        else:
            ax.set_ylabel('Correlation coefficient')
        ax.set_axisbelow(True); ax.grid(axis='y', color='#e2e8f0', linewidth=.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#94a3b8')
        ax.tick_params(labelsize=10)
        ax.axhline(0, color='#94a3b8', linewidth=.8)
    title = 'Qwen vs. Decider - same long-history rating cohort'
    if fixture:
        title = 'SYNTHETIC LAYOUT FIXTURE - NOT EXPERIMENT RESULTS'
    fig.suptitle(title, fontsize=18, fontweight='bold', y=.975)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .098), ncol=3, frameon=False, fontsize=11)
    notes = (
        'Same 16,495 users and visible context text; >=50 strictly earlier interactions; five balanced ratings per domain.',
        'Qwen: fixed analysis then constrained rating; Decider: reused audited argmax predictions. All samples parsed.',
        'Hard-rating correlations are across users, one target each; not within-user ranking. No option probabilities inferred.',
    )
    for y, note in zip((.079, .052, .025), notes):
        fig.text(.5, y, note, ha='center', fontsize=10, color='#475569')
    fig.subplots_adjust(left=.063, right=.985, top=.90, bottom=.22, wspace=.18, hspace=.40)
    outputs = []
    for extension in ('png', 'svg'):
        path = out / f'{STEM}.{extension}'
        fig.savefig(path, dpi=180); outputs.append(path)
    plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'runs/qwen_hist50_ood_after_stage2_20260930')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args(); campaign = args.campaign.resolve()
    payload, audit = load_completed_report(campaign)
    outputs = write_plot(payload, args.out_dir.resolve())
    proof = {
        'created_at': datetime.now().astimezone().isoformat(), 'status': 'PASS',
        'n_questions': payload['n_questions'], 'models': list(MODELS), 'metrics': list(METRICS),
        'all_qwen_parses_valid': True, 'model_contexts_are_same_text_not_same_token_ids': True,
        'source_files_sha256': {str(campaign / name): digest(campaign / name)
                               for name in ('comparison.json', 'paired_audit.json', 'campaign.json', 'COMPLETE')},
        'script_sha256': digest(Path(__file__).resolve()),
        'output_files_sha256': {str(p): digest(p) for p in outputs},
    }
    path = args.out_dir.resolve() / f'{STEM}_plots.json'
    path.write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'files': [str(p) for p in outputs], 'provenance': str(path)}))


if __name__ == '__main__':
    main()
