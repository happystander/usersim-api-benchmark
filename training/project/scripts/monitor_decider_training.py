#!/usr/bin/env python3
"""CPU-only live Markdown/PNG report for the Decider LoRA run."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time


NAMES = {'click': '点击', 'like': '点赞', 'follow': '关注', 'share': '转发',
         'complete_view': '完整观看', 'short_view': '短观看', 'over_duration': '超过视频时长观看',
         'long_view': '长观看', 'watch_time': '观看时长六档', 'watch_ratio': '观看比例六档'}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def read_rows(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # The writer may be appending its last line.
    return out


def step(row):
    return row.get('update', row.get('step', 0))


def atomic(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def pct(value):
    return '—' if value is None else f'{value:.2%}'


def update(run, out):
    cfg = read_json(run / 'run_config.json')
    events = read_rows(run / 'training.jsonl') or read_rows(run / 'events.jsonl')
    train = read_rows(run / 'train_metrics.jsonl') or [e for e in events if e.get('event') == 'train']
    validations = read_rows(run / 'eval_metrics.jsonl')
    if not validations:
        validations = [read_json(p) for p in sorted((run / 'evaluations').glob('*.json'))]
    validations = sorted([e for e in validations if 'nll' in e], key=step)
    latest = events[-1] if events else {}
    state = '初始化'
    states = {'start': '初始化', 'resume': '恢复训练中', 'model_loading': '加载模型', 'train': '训练中', 'evaluation_start': '验证中',
              'evaluation_progress': '验证中', 'evaluation_complete': '验证完成',
              'checkpoint_saved': '已保存检查点', 'checkpoint': '已保存检查点',
              'finished': '训练完成', 'completed': '训练完成', 'stopped': '已停止', 'failed': '失败'}
    for e in events:
        state = states.get(e.get('event'), state)
        if e.get('event') in ('evaluation_start', 'evaluation_progress') and e.get('stage') == 'zero_shot':
            state = 'Zero-shot 评测中'
    for name, label in [('FINISHED.json', '训练完成'), ('STOPPED.json', '已停止'), ('FAILED.json', '失败')]:
        if (run / name).exists():
            state = label
    if any(run.glob('FAILED_rank*.json')):
        state = '失败'
    if latest.get('pid') and state not in ('训练完成', '已停止', '失败'):
        try:
            process = Path(f"/proc/{latest['pid']}/cmdline").read_bytes()
            if b'train_decider_ddp.py' not in process:
                state = '训练进程已退出，需检查日志'
        except FileNotFoundError:
            state = '训练进程已退出，需检查日志'
    recovery = read_json(run / 'recovery/status.json')
    current = max([e.get('update', e.get('progress', {}).get('update', 0)) for e in events] or [0])
    total = cfg.get('total_updates', cfg.get('total_steps'))
    timestamp = datetime.now().astimezone().isoformat(timespec='seconds')
    summary = {'generated_at': timestamp, 'run': str(run.resolve()), 'state': state, 'update': current,
               'total_updates': total, 'config': cfg, 'latest_event': latest, 'training': train, 'validation': validations,
               'recovery': recovery}
    lines = ['# Decider 2B v8 LoRA 训练监控', '', f'更新时间：{timestamp}', '',
             f'状态：**{state}**；更新：**{current} / {total if total is not None else "待初始化"}**。', '',
             f"固定起点：官方 Decider 2B v8（RL 前）；冻结原始参数，只训练 LoRA；{cfg.get('epochs', 4)} 个 epoch，GPU {cfg.get('CUDA_VISIBLE_DEVICES', '未知').replace(',', '、')}。", '',
             '训练数据：11 万个问题，KuaiSAR 10 万 + MMLU auxiliary_train 1 万。8 个二分类动作分别为 5000 正 / 5000 负；搜索相关预测题已删除。', '',
             '训练和验证均按问题等权统计。以下概率温度为 1，二分类阈值为 0.5；原始概率尚未做自然先验校准。', '']
    if recovery:
        recovery_validation = ('恢复已通过正式训练更新验证。' if recovery.get('state') == 'training_confirmed' else
                               '正在检查正式训练更新是否成功，实际状态以本页上方日志状态为准。')
        lines += ['从完整检查点续接，已有验证结果保留。' + recovery_validation, '',
                  f"恢复记录：`{recovery.get('state', 'unknown')}`；{recovery.get('reason', '')}", '']
    validation_manifest = cfg.get('validation_manifest', {})
    validation_labels = validation_manifest.get('splits', {}).get('validation', {}).get('labels', {})
    balanced_validation = (validation_labels.get('click', {}).get('class_counts') == [1000, 1000]
                           and all(validation_labels.get(key, {}).get('class_counts') == [333] * 6
                                   for key in ('watch_time', 'watch_ratio')))
    if balanced_validation:
        lines += ['当前主验证集为 **19,996 道均衡题**：8 个二分类任务各 1,000 正例／1,000 负例；两个六档任务各档 333 条。', '',
                  '全部来自原 validation 时间段，未从 train、calibration 或 test 补样。本页只比较同一均衡验证集上的结果；旧自然验证结果保留在原 run。', '']
    else:
        lines += ['本 run 的验证集采用原自然分布。', '']
    if cfg.get('migrate_from'):
        lines += [f"训练从已保存的检查点续接：`{cfg['migrate_from']}`。新版验证集的原始 v8 zero-shot 完成后，继续原定 4 轮的剩余更新。", '']
    if cfg.get('eval_micro_max_tokens') is not None:
        lines += [f"训练每卡 micro-batch：最多 {cfg.get('micro_max_rows')} 行 / {cfg.get('micro_max_tokens')} padded tokens；"
                  f"评测最多 {cfg.get('eval_micro_max_rows')} 行 / {cfg.get('eval_micro_max_tokens')} padded tokens；"
                  f"梯度检查点：{cfg.get('gradient_checkpointing', 'on')}。", '']
    if cfg.get('smoke'):
        lines += ['**这是 smoke 检查，不是正式训练。**', '']
    pending = read_json(run / 'DATA_SWITCH_PENDING.json')
    if pending:
        bridge = Path(pending['bridge_state'])
        switch_state = read_json(bridge / 'status.json')
        summary['pending_training_switch'] = {**pending, 'status': switch_state}
        lines += ['**训练集更新：两个六档任务改为各档约 1/6，每档 1666 或 1667 条。**', '',
                  '当前任务继续完成同一自然验证集的 zero-shot；保存基线后，由切换程序启动新版均匀训练集的 4 轮 LoRA 训练。', '',
                  '[新版数据协议](decider_dataset_protocol_v2_uniform.md)', '']
        if (bridge / 'FAILED.json').exists():
            lines += ['**数据切换程序报错，需检查切换日志。**', '']
    else:
        labels = cfg.get('data_manifest', {}).get('splits', {}).get('train', {}).get('labels', {})
        if all(labels.get(key, {}).get('class_counts') == [1667,1667,1667,1667,1666,1666]
               for key in ('watch_time', 'watch_ratio')):
            lines += ['两个观看六档任务各 10,000 题，均按 `[1667, 1667, 1667, 1667, 1666, 1666]` 近乎均匀分配。', '']
    if latest.get('event') == 'evaluation_progress':
        lines += [f"评测进度（rank 0 负责部分）：{latest['local_completed_questions']} / {latest['local_expected_questions']}；{cfg.get('world_size', 1)} 卡总计 {latest['global_expected_questions']} 题。", '']
    if train:
        last = train[-1]
        lines += [f"最近训练 CE：{last.get('ce', last.get('loss', '暂无'))}；已见问题：{last.get('questions_seen', '暂无')}。", '']
    lines += ['| 验证 Step | NLL ↓ | Accuracy | 二分类正类 micro-F1 |', '|---:|---:|---:|---:|']
    for e in validations:
        s = e.get('classification_summary', e)
        lines.append(f"| {step(e)} | {e['nll']:.5f} | {pct(s.get('accuracy'))} | {pct(s.get('binary_positive_micro_f1_at_05', s.get('micro_f1')))} |")
    if not validations:
        lines.append('| 暂无完整验证 | — | — | — |')
    if validations:
        lines += ['', '| 动作 | 有效题数 | Accuracy | F1 |', '|---|---:|---:|---:|']
        for key, a in validations[-1].get('actions', {}).items():
            lines.append(f"| {NAMES.get(key,key)} | {a.get('n', '—')} | {pct(a.get('accuracy_at_05', a.get('accuracy')))} | {pct(a.get('f1_at_05', a.get('macro_f1_observed_classes')))} |")
        lines += ['', '二分类 F1 为正类 F1；两个六档任务为 macro-F1。MMLU 目前仅加入训练，不在此表中声称其泛化效果。']
    best_file = run / 'best_checkpoint.txt'
    if best_file.exists():
        lines += ['', f'最佳 checkpoint（按验证 NLL）：`{best_file.read_text().strip()}`。']
    lines += ['', f'[训练曲线 PNG]({out.with_suffix(".png").name}) · [监控 JSON]({out.with_suffix(".json").name})', '',
              f'![训练曲线]({out.with_suffix(".png").name})', '']
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic(out.with_suffix('.json'), json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(out, '\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    if train:
        axes[0].plot([step(e) for e in train], [e.get('ce', e.get('loss')) for e in train], label='Train question CE')
    if validations:
        x = [step(e) for e in validations]
        summaries = [e.get('classification_summary', e) for e in validations]
        axes[0].plot(x, [e['nll'] for e in validations], 'o-', label='Validation NLL')
        axes[1].plot(x, [s.get('accuracy') for s in summaries], 'o-')
        axes[2].plot(x, [s.get('binary_positive_micro_f1_at_05', s.get('micro_f1')) for s in summaries], 'o-')
    for ax, title in zip(axes, ['Question CE / NLL', 'Validation accuracy', 'Positive micro-F1 @ 0.5']):
        ax.set_title(title); ax.set_xlabel('Optimizer update'); ax.grid(alpha=.25)
    for ax in axes[1:]:
        ax.set_ylim(0, 1)
    if train or validations:
        axes[0].legend()
    fig.suptitle('Decider 2B v8 + LoRA | KuaiSAR balanced + MMLU | 4 epochs')
    fig.tight_layout()
    png = out.with_suffix('.png'); temporary = png.with_name(png.stem + '.tmp.png')
    fig.savefig(temporary, dpi=150, facecolor='white'); plt.close(fig); temporary.replace(png)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results/decider_training_monitor.md'))
    parser.add_argument('--watch', type=float, default=0)
    args = parser.parse_args()
    while True:
        result = update(args.run, args.out)
        print(json.dumps({k: result[k] for k in ('generated_at', 'state', 'update')}), flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == '__main__':
    main()
