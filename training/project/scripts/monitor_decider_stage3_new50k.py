#!/usr/bin/env python3
"""Publish fresh50k Stage3 reward, classification and retention diagnostics."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import statistics


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {} if default is None else default


def rows(path):
    if not Path(path).exists():
        return []
    result = []
    for line in Path(path).read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return result


def write(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(text); temp.replace(path)


def value(row, *keys):
    for key in keys:
        if key in row:
            return row[key]
    return None


def number(x):
    return '—' if x is None else f'{x:.5f}'


def update(run, destination):
    run = Path(run); destination = Path(destination)
    events = rows(run / 'training.jsonl')
    trains = [r for r in events if r.get('event') == 'train']
    config = read(run / 'run_config.json')
    state = read(run / 'status.json')
    campaign = read(run / 'campaign_status.json')
    evaluations = []
    for p in sorted((run / 'evaluations').glob('*.json')):
        item = read(p)
        if item.get('overall') or item.get('summary'):
            evaluations.append(item)
    if not evaluations:
        evaluations = rows(run / 'eval_metrics.jsonl')
    current = max([r.get('update', r.get('progress', {}).get('update', 0)) for r in events] + [0])
    total = config.get('total_updates')
    snapshot = {'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
                'run': str(run.resolve()), 'state': state, 'campaign': campaign, 'update': current,
                'total_updates': total, 'latest_event': events[-1] if events else {},
                'training': trains, 'validation': evaluations}
    reference_counts = {}
    for split in ('train', 'validation'):
        reference_counts[split] = sum(len(rows(p)) for p in (run / 'reference' / split).glob('rank_*/*.jsonl')
                                      if p.with_suffix('.seal.json').exists())
    snapshot['reference_cached_rows'] = reference_counts
    times = [r['elapsed_s'] for r in trains[-30:] if r.get('elapsed_s', 0) > 0]
    if len(times) >= 5 and total and current < total:
        left = (total - current) * statistics.median(times)
        ev_times = [r.get('elapsed_s', 0) for r in evaluations if not r.get('baseline') and r.get('elapsed_s', 0) > 0]
        interval = config.get('eval_every', 1)
        if ev_times:
            left += ((total - current) // max(interval, 1) + 1) * statistics.median(ev_times)
        snapshot['estimated_finish'] = (datetime.now().astimezone() + timedelta(seconds=left)).isoformat(timespec='minutes')
    lines = ['# Decider Stage3：混合数据精确期望奖励训练', '', f"更新时间：{snapshot['generated_at']}", '',
             f"进度：{current}/{total or '待初始化'}；后台状态：{campaign.get('state', state.get('event', '准备中'))}。", '',
             '起点为 Stage2 最终 step6250，重新开始 LoRA RL；训练 50,000 条新样本 × 2 epoch。',
             'KuaiSAR 22,500（10任务各2250，二元1125/档、六档375/档）、MovieLens 22,500（每评分2250）、MMLU 5,000（每答案位置1250）。',
             '推荐训练目标重新从原始候选池构建，排除旧训练目标；10k上下文内实际可见历史≥51，MMLU不适用历史门槛。',
             'KuaiSAR采用可逆紧凑历史表示，以保存完整交互信息；验证集仍沿用之前原生输入。',
             'Loss = −0.6 × 期望奖励 + 0.4 × GT CE + 0.001 × KL(当前模型 || 冻结Stage2)。',
             '评分采用 R=1−|预测档−真实档|/(K−1)，二元和MMLU为正确1/错误0；不做优势标准差缩放。',
             '固定验证为原有独立验证集的 KuaiSAR 3,000 与 MovieLens 1,000；MMLU仅报告训练指标。',
             '奖励提高不等于域外能力改善；本轮没有使用三域测试标签训练。', '']
    if current == 0:
        lines += [f"固定 Stage2 参考概率缓存：训练 {reference_counts['train']}/{config.get('n_train', 50000)}，"
                  f"验证 {reference_counts['validation']}/{config.get('n_validation', 4000)}。", '']
    if snapshot.get('estimated_finish'):
        lines += [f"按近期训练与验证速度估计完成时间：{snapshot['estimated_finish']}。", '']
    columns = [('expected_reward', '期望奖励'), ('reward_gain', '比Stage2奖励增量'), ('ce', 'CE'),
               ('kl', 'KL'), ('normalized_entropy', '归一化熵'), ('accuracy', 'Accuracy')]
    lines += ['| 最近训练 step | ' + ' | '.join(title for _, title in columns) + ' |',
              '|---:|' + '---:|' * len(columns)]
    for row in trains[-10:]:
        source = row.get('metrics', row)
        lines.append('| ' + str(row['update']) + ' | ' + ' | '.join(number(source.get(k)) for k, _ in columns) + ' |')
    lines += ['', '| 验证 step | 范围 | N | Accuracy | Macro-F1 | 期望奖励 | KL | NLL |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for item in evaluations:
        summary = item.get('summary', item)
        overall = summary.get('overall', summary)
        groups = [('overall', overall)]
        domains = summary.get('by_domain', summary.get('domains', {}))
        groups += list(domains.items())
        for name, group in groups:
            lines.append(f"| {item.get('update', '?')} | {name} | {value(group, 'n', 'n_questions')} | " +
                         ' | '.join(number(value(group, *keys)) for keys in [('accuracy',), ('macro_f1',),
                             ('expected_reward', 'mean_expected_reward'), ('kl', 'mean_kl'), ('nll', 'ce')]) + ' |')
    if evaluations:
        latest = evaluations[-1].get('summary', evaluations[-1])
        actions = latest.get('by_action', latest.get('actions', {}))
        lines += ['', '| 最近验证任务 | N | Accuracy | Macro-F1 | 奖励 | KL |', '|---|---:|---:|---:|---:|---:|']
        for name, item in actions.items():
            lines.append(f"| {name} | {value(item, 'n', 'n_questions')} | " +
                         ' | '.join(number(value(item, *keys)) for keys in [('accuracy',), ('macro_f1',),
                             ('expected_reward', 'mean_expected_reward'), ('kl', 'mean_kl')]) + ' |')
        overall = latest.get('overall', latest)
        lines += ['', '| 最近验证各选项 | 档位 | GT 数 | 预测数 | Precision | Recall | F1 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for item in overall.get('per_class', []):
            label = item.get('class_value', item.get('class_index'))
            lines.append(f"| {item['domain']}/{item['action']} | {label} | {item['support']} | {item['predicted']} | " +
                         ' | '.join(number(item.get(k)) for k in ('precision', 'recall', 'f1')) + ' |')
        lines += ['', '| 序数任务 | 硬预测 MAE | 概率期望 MAE | Pearson（硬） | Pearson（期望） | Spearman（硬） | Spearman（期望） |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name, item in overall.get('ordinal_by_task', {}).items():
            lines.append('| ' + name + ' | ' + ' | '.join(number(item.get(k)) for k in
                         ('hard_mae', 'expected_mae', 'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')) + ' |')
        lines += ['', 'KuaiSAR 多档观看指标使用档位顺序计算相关性，不将不等宽档位解释成实际观看时长。', '']
    lines += ['', f'![训练与验证曲线]({destination.with_suffix(".png").name})', '',
              f'[完整指标与细分结果]({destination.with_suffix(".json").name})', '']
    write(destination, '\n'.join(lines))
    write(destination.with_suffix('.json'), json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    names = ['expected_reward', 'ce', 'kl', 'normalized_entropy', 'reward_gain', 'accuracy']
    titles = ['Expected reward', 'GT cross entropy', 'KL(current || Stage2)', 'Normalized entropy', 'Reward gain vs Stage2', 'Accuracy']
    for ax, key, title in zip(axes.flat, names, titles):
        points = [(r['update'], r.get('metrics', r).get(key)) for r in trains]
        points = [(x, y) for x, y in points if y is not None]
        if points:
            ax.plot(*zip(*points), alpha=.7, label='Train')
        points = []
        for item in evaluations:
            summary = item.get('summary', item); group = summary.get('overall', summary)
            v = value(group, key, 'nll' if key == 'ce' else 'mean_' + key)
            if v is not None and item.get('update') is not None:
                points.append((item['update'], v))
        if points:
            ax.plot(*zip(*points), 'o-', label='Validation')
        ax.set_title(title); ax.set_xlabel('Optimizer update'); ax.grid(alpha=.25)
        if ax.lines:
            ax.legend()
    fig.suptitle('Decider Stage3 | fresh 50k / history >50 | exact expected reward')
    fig.tight_layout()
    tmp = destination.with_suffix('.tmp.png'); fig.savefig(tmp, dpi=140); plt.close(fig)
    tmp.replace(destination.with_suffix('.png'))
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = update(args.run, args.out)
    print(json.dumps({k: result[k] for k in ['generated_at', 'update', 'total_updates']}))


if __name__ == '__main__':
    main()
