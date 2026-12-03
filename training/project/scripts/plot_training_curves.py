"""Export training curves and refresh them when the active run writes new metrics."""
import _bootstrap
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from laya_usersim.monitor import update_monitor


def load_rows(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # Concurrent writer may not have published the final newline yet.
        if row.get('event') == 'train': rows.append(row)
    return rows


def publish_figure(fig, path):
    for suffix in ['png', 'svg']:
        temporary = path.with_suffix('.tmp.' + suffix)
        fig.savefig(temporary, dpi=170, facecolor='white')
        temporary.replace(path.with_suffix('.' + suffix))
    plt.close(fig)


def render(run, out):
    rows = load_rows(run / 'training.jsonl')
    if not rows:
        update_monitor(_bootstrap.ROOT)
        return
    config = json.loads((run / 'run_config.json').read_text())
    validation = [json.loads(p.read_text()) for p in sorted(run.glob('validation_step_*.json'))]
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone(); last = rows[-1]
    x = np.array([r['update'] for r in rows])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.labelcolor': '#334155',
                         'xtick.color': '#475569', 'ytick.color': '#475569'})
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.3), constrained_layout=True)
    specs = [('ce', 'Cross-entropy loss', '#2563eb'),
             ('reward', 'Proper-score reward', '#059669'),
             ('rl', 'RL surrogate loss (not a quality score)', '#7c3aed'),
             ('grad_norm', 'Gradient norm before clipping (log scale)', '#d97706'),
             ('seconds_per_update', 'Seconds per optimizer update', '#0891b2')]
    for ax, (key, title, color) in zip(axes.flat, specs):
        y = np.array([r[key] for r in rows])
        ax.plot(x, y, '-o', color=color, lw=1.5, ms=4, alpha=.72, label='Logged value')
        if key in ['ce', 'reward'] and len(y) >= 3:
            ax.plot(x[2:], np.convolve(y, np.ones(3) / 3, mode='valid'), color='#0f172a', lw=2, label='Mean of 3 logged points')
            ax.legend(frameon=False, fontsize=8)
        if key == 'grad_norm': ax.set_yscale('log')
        if key in ['reward', 'rl']: ax.axhline(0, color='#94a3b8', lw=.8, linestyle=':')
        ax.set_title(title + f'\nLatest: {y[-1]:.4g}', loc='left', fontsize=11)
        ax.set_xlabel('Optimizer update'); ax.grid(alpha=.2)
    ax = axes[2, 1]
    for key, label, color in [('cuda_peak_GiB', 'Peak tensor allocation', '#ea580c'), ('cuda_reserved_GiB', 'Reserved memory', '#475569')]:
        ax.plot(x, [r[key] for r in rows], '-o', ms=3, lw=1.5, color=color, label=label)
    ax.set_title('GPU memory on rank 0', loc='left', fontsize=11)
    ax.set_xlabel('Optimizer update'); ax.set_ylabel('GiB'); ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=8)
    progress = last['update'] / config['total_updates']
    title = f'Laya | {config.get("dataset","KuaiRand-Pure")} | 8K | distribution-matched 10K | GPU 0 + 7\nUpdate {last["update"]:,}/{config["total_updates"]:,} ({progress:.2%})  |  AMP skipped: {last["amp_skipped_updates_since_resume"]}  |  validation points: {len(validation)}'
    fig.suptitle(title, fontsize=14, fontweight='bold', color='#0f172a')
    fig.supxlabel('CE / reward / RL: rank-0 current accumulation group only; not interval averages or validation metrics.\nPoints at updates 1, 2, 3, then every 10 updates. Smoothing is for display only.  Snapshot: ' + now.strftime('%Y-%m-%d %H:%M:%S %Z'), fontsize=9, color='#64748b')
    publish_figure(fig, out / 'training_curves')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / 'training_metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    if validation:
        fig, axs = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
        steps = [d['update'] for d in validation]
        axs[0, 0].plot(steps, [d['nll'] for d in validation], '-o', color='#2563eb')
        axs[0, 0].set_title('Validation NLL')
        click_key='click' if 'click' in validation[-1].get('actions',{}) else 'click_or_valid_play'
        for key in [click_key, 'long_view', 'like']:
            vals = [d.get('actions', {}).get(key, {}).get('roc_auc') for d in validation]
            axs[0, 1].plot(steps, [v if v is not None else np.nan for v in vals], '-o', label=key)
        axs[0, 1].set_title('Validation ROC-AUC'); axs[0, 1].legend(frameon=False, fontsize=8)
        for ax, metric in [(axs[1, 0], 'average_precision'), (axs[1, 1], 'brier')]:
            vals = [d.get('aggregates', {}).get('binary_macro_' + metric, {}).get('value') for d in validation]
            ax.plot(steps, [v if v is not None else np.nan for v in vals], '-o')
            ax.set_title('Validation binary macro ' + metric)
        for ax in axs.flat: ax.set_xlabel('Optimizer update'); ax.grid(alpha=.2)
        fig.suptitle('Held-out validation | ' + run.name)
        publish_figure(fig, out / 'validation_curves')
    recent = rows[-5:]
    summary = {'snapshot': now.isoformat(), 'run': str(run), 'latest': last,
               'progress_fraction': progress, 'logged_points': len(rows),
               'last_five_logged_points': {k: float(np.mean([r[k] for r in recent])) for k in ['ce', 'reward', 'rl', 'seconds_per_update']},
               'validation_points': len(validation),
               'log_scope': 'rank 0, current accumulation group only, not interval average',
               'grad_norm_scope': 'before clipping; clip threshold is 1.0'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    status = '验证曲线已生成。' if validation else '尚无验证结果：当前曲线不能用于判断AUC、校准或泛化效果。'
    markdown = [
        '# Laya 训练曲线', '',
        '在 VS Code 中按 **Ctrl+Shift+V** 打开预览；也可以直接打开下面的 PNG 图片。', '',
        f'更新时间：{now.strftime("%Y-%m-%d %H:%M:%S %Z")}；step **{last["update"]:,} / {config["total_updates"]:,}**（{progress:.2%}）。', '',
        '| 指标 | 最新记录 |', '|---|---:|',
        f'| 训练 CE | {last["ce"]:.4f} |',
        f'| 训练奖励 | {last["reward"]:.4f} |',
        f'| RL loss | {last["rl"]:.4f} |',
        f'| AMP 跳步 | {last["amp_skipped_updates_since_resume"]} |',
        f'| 秒/更新 | {last["seconds_per_update"]:.2f} |', '', status, '',
        '![训练损失、奖励、梯度、速度和显存曲线](training_curves.png)', '',
        '[直接打开图片](training_curves.png) · [SVG矢量图](training_curves.svg) · [原始指标CSV](training_metrics.csv)', '',
        '后台每60秒检查日志，有新记录时更新本页和图片。若预览仍显示旧图，可关闭后重新打开预览。', '',
        'CE/reward/RL是主进程记录步骤当前微批的均值，不是完整训练集或验证指标。黑线为3个记录点的显示均值；梯度范数为裁剪前数值。',
    ]
    if validation: markdown += ['', '![独立验证曲线](validation_curves.png)']
    (out / 'README.tmp.md').write_text('\n'.join(markdown) + '\n')
    (out / 'README.tmp.md').replace(out / 'README.md')
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="60"><title>Laya 训练曲线</title><style>body{{font-family:system-ui,sans-serif;max-width:1280px;margin:32px auto;padding:0 20px;color:#172033;background:#f6f8fc}}img{{width:100%;background:white;border-radius:12px}}p{{line-height:1.7}}a{{color:#2563eb}}.status{{padding:16px;background:#fff;border-radius:10px}}</style><h1>Laya 训练曲线</h1><p class="status">更新：{now.strftime('%Y-%m-%d %H:%M:%S %Z')} · step {last['update']} / {config['total_updates']} · {progress:.2%}<br>{status}</p><p>训练CE/reward/RL仅为主进程当前更新所用mini-batch的均值；每10步记录一次，不是10步平均或完整训练集评估。黑线为3个记录点的显示均值。</p><img src="training_curves.png?t={int(time.time())}" alt="训练损失、奖励、梯度、速度和显存曲线"><p><a href="training_curves.svg">SVG矢量图</a> · <a href="training_metrics.csv">原始CSV</a></p>'''
    if validation: html += '<img src="validation_curves.png" alt="独立验证曲线">'
    (out / 'index.html').write_text(html + '</html>')
    update_monitor(_bootstrap.ROOT)
    print(json.dumps({'updated': str(out), 'update': last['update'], 'validation_points': len(validation)}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/kuaisar_rlcd_8k_10k_matched_gpu0_7_v1')
    p.add_argument('--out', default='')
    p.add_argument('--watch', type=float, default=0)
    args = p.parse_args(); run = Path(args.run)
    out = Path(args.out) if args.out else Path('results/curves') / run.name
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'plot.lock').open('w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: raise SystemExit('Curve updater already running')
    pidfile = out / 'plot.pid'; pidfile.write_text(str(os.getpid()) + '\n')
    previous = None
    try:
        while True:
            paths = [p for p in [run / 'training.jsonl', *sorted(run.glob('validation_step_*.json'))] if p.exists()]
            fingerprint = [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths]
            if fingerprint != previous:
                if (run/'training.jsonl').exists():render(run, out)
                previous = fingerprint
            if not args.watch or (run / 'FINISHED.json').exists(): break
            time.sleep(max(1, args.watch))
    finally:
        pidfile.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
