#!/usr/bin/env python3
"""Plot only complete, paired Jev/Decider Amazon hist50 results; CPU only."""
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
DOMAINS = ('amazon_movies', 'amazon_books')
NAMES = ('Amazon Movies', 'Amazon Books')
COUNTS = {'amazon_movies': 3510, 'amazon_books': 2985}
MODELS = ('base_zero_shot', 'step2000', 'step3000', 'jev')
COLORS = ('#64748b', '#2563eb', '#d97706', '#059669')
STEM = 'jev_hist50_amazon'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_completed_report(directory):
    require((directory / 'COMPLETE').is_file(), 'Full API COMPLETE required, not pilot results')
    payload, audit, marker = (read(directory / name) for name in ('comparison.json', 'paired_audit.json', 'COMPLETE'))
    require(payload['audit'] == audit and audit['status'] == 'PASS' and audit['all_available_models_complete']
            and audit['all_paired_identities_equal'] and not payload.get('self_check_only', False), 'Formal paired audit has not passed')
    require(payload['n_questions'] == audit['n_questions'] == marker['n_questions'] == marker['selected_count'] == sum(COUNTS.values()), 'Incomplete cohort')
    require(set(payload['models']) == set(audit['models']) == set(MODELS), 'Expected Jev and three exact Decider references')
    require(all(audit['models'][m]['status'] == 'PASS' for m in MODELS), 'Model audit failed')
    api = audit['models']['jev']
    require(api['complete_sha256'] == digest(directory / 'COMPLETE')
            and api['run_config_sha256'] == marker['config_sha256'] == digest(directory / 'run_config.json')
            and api['predictions_sha256'] == marker['predictions_sha256'] == digest(directory / 'predictions.jsonl'), 'Changed API completion files')
    require(payload['models']['base_zero_shot']['adapter'] is None, 'Zero-shot has an adapter')
    for role, step in [('step2000', 2000), ('step3000', 3000)]:
        require(payload['models'][role]['adapter']['progress']['update'] == step, 'Wrong Decider checkpoint')
    for model in MODELS:
        require(set(payload['models'][model]['domains']) == set(DOMAINS), 'Wrong domains')
        for domain, n in COUNTS.items():
            metrics = payload['models'][model]['domains'][domain]
            classes = metrics['per_class']
            require(metrics['n_questions'] == n and [c['rating'] for c in classes] == [1,2,3,4,5]
                    and all(c['support'] == n // 5 for c in classes), 'Different samples/ratings/distribution')
            require(all(math.isfinite(c['f1']) and 0 <= c['f1'] <= 1 for c in classes), 'Invalid class F1')
            for metric in ('expected_pearson', 'expected_spearman'):
                value = metrics[metric]
                require(value is None or (math.isfinite(value) and -1 <= value <= 1), 'Invalid correlation')
    require(payload['models']['jev']['returned_models'] == payload['usage']['returned_models']
            and sum(payload['usage']['returned_models'].values()) == sum(COUNTS.values()), 'Returned model coverage differs')
    return payload, audit


def style(ax):
    ax.set_axisbelow(True); ax.grid(axis='y', color='#e2e8f0', linewidth=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#94a3b8')
    ax.tick_params(labelsize=11, color='#94a3b8')


def decorate(fig, axes, title):
    fig.suptitle(title, fontsize=19, fontweight='bold', y=.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .155), ncol=4, frameon=False, fontsize=10.5)
    notes = [
        'Same context text and rating task; provider tokens, wrapper and temperature are not exposed.',
        '50+ prior interactions submitted; ratings 1-5 balanced; one target per user; correlations are across users.',
        'Jev API newly evaluated. Decider original v8, MovieLens stage2 steps 2000 and 3000 reuse verified predictions.',
    ]
    for y, note in zip((.12, .08, .04), notes):
        fig.text(.5, y, note, ha='center', fontsize=10, color='#475569')
    fig.subplots_adjust(left=.065, right=.982, top=.82, bottom=.315, wspace=.15)


def write_plots(payload, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'savefig.facecolor':'white'})
    labels = ['Decider v8 zero-shot', 'Stage2 step 2000', 'Stage2 step 3000', ', '.join(payload['usage']['returned_models'])]
    outputs = []; width = .19
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    maximum = max(c['f1'] for m in MODELS for d in DOMAINS for c in payload['models'][m]['domains'][d]['per_class'])
    ceiling = min(1.1, max(.3, math.ceil((maximum + .12)*10)/10))
    for ax, domain, name in zip(axes, DOMAINS, NAMES):
        x = np.arange(5)
        for i, model in enumerate(MODELS):
            values = [c['f1'] for c in payload['models'][model]['domains'][domain]['per_class']]
            bars = ax.bar(x + (i-1.5)*width, values, width=width, color=COLORS[i], label=labels[i])
            ax.bar_label(bars, labels=[f'{v:.1%}' for v in values], padding=3, fontsize=9, rotation=90)
        ax.set_xticks(x, [str(r) for r in range(1,6)]); ax.set_xlabel('True rating (stars)', fontsize=12)
        ax.set_ylim(0,ceiling); ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f'{name}\nN={COUNTS[domain]:,}; {COUNTS[domain]//5:,} per rating', fontsize=13, pad=12)
        style(ax)
    axes[0].set_ylabel('Per-rating F1', fontsize=12)
    decorate(fig,axes,'Jev vs. Decider - F1 by rating (history >=50)')
    for ext in ('png','svg'):
        path = output / f'{STEM}_f1.{ext}'; fig.savefig(path,dpi=180); outputs.append(path)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(15,7),sharey=True)
    metrics = ('expected_pearson','expected_spearman')
    finite = [payload['models'][m]['domains'][d][k] for m in MODELS for d in DOMAINS for k in metrics
              if payload['models'][m]['domains'][d][k] is not None]
    lower = max(-1.1,min(0,math.floor((min(finite,default=0)-.08)*10)/10))
    upper = min(1.1,max(.3,math.ceil((max(finite,default=0)+.08)*10)/10))
    for ax, metric, title in zip(axes,metrics,('Pearson: expected rating vs. gold','Spearman: expected rating vs. gold')):
        x = np.arange(2)
        for i, model in enumerate(MODELS):
            values = [payload['models'][model]['domains'][d][metric] for d in DOMAINS]
            bars = ax.bar(x+(i-1.5)*width,[0 if v is None else v for v in values],width=width,color=COLORS[i],label=labels[i])
            ax.bar_label(bars,labels=['NA' if v is None else f'{v:.3f}' for v in values],padding=4,fontsize=10)
        ax.set_xticks(x,[f'{name}\nN={COUNTS[d]:,}' for name,d in zip(NAMES,DOMAINS)])
        ax.set_ylim(lower,upper); ax.axhline(0,color='#94a3b8',linewidth=.8)
        ax.set_title(title,fontsize=13,pad=14); style(ax)
    axes[0].set_ylabel('Correlation coefficient',fontsize=12)
    decorate(fig,axes,'Jev vs. Decider - expected-rating correlations')
    for ext in ('png','svg'):
        path = output / f'{STEM}_correlations.{ext}'; fig.savefig(path,dpi=180); outputs.append(path)
    plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,default=ROOT/'runs/jev_hist50_amazon_20260929_v3')
    parser.add_argument('--out-dir',type=Path,default=ROOT/'results')
    args=parser.parse_args(); directory=args.campaign.resolve(); output=args.out_dir.resolve()
    payload,audit=load_completed_report(directory)
    files=write_plots(payload,output)
    provenance={'created_at':datetime.now().astimezone().isoformat(),'audit_status':'PASS','n_questions':sum(COUNTS.values()),
        'n_questions_by_domain':COUNTS,'models':list(MODELS),'returned_api_models':payload['usage']['returned_models'],
        'minimum_submitted_history':50,'same_actual_provider_tokens_claimed':False,'reused_reference_steps':[0,2000,3000],
        'source_files_sha256':{str(directory/name):digest(directory/name) for name in ('comparison.json','paired_audit.json','COMPLETE')},
        'script_sha256':digest(Path(__file__).resolve()),'output_files_sha256':{str(path):digest(path) for path in files}}
    path=output/f'{STEM}_plots.json'; path.write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps({'status':'PASS','files':[str(p) for p in files],'provenance':str(path)}),flush=True)


if __name__=='__main__':
    main()
