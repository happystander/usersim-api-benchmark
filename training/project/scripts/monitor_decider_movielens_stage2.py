#!/usr/bin/env python3
"""Read-only MovieLens stage-two progress, Markdown and PNG curves."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import statistics
import time


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def number(value, percent=False):
    return "—" if value is None else (f"{value:.2%}" if percent else f"{value:.4f}")


def update(run, output):
    config = read_json(run / "run_config.json")
    events = read_rows(run / "training.jsonl")
    trains = [row for row in events if row.get("event") == "train"]
    evaluations = sorted(read_rows(run / "eval_metrics.jsonl"), key=lambda row: row["update"])
    latest = events[-1] if events else {}
    current = max([row.get("update", row.get("progress", {}).get("update", 0)) for row in events] or [0])
    states = {"start": "初始化", "resume": "恢复中", "train": "训练中",
              "evaluation_start": "验证中", "evaluation_progress": "验证中",
              "evaluation_complete": "验证完成", "stopped": "已暂停",
              "finished": "训练完成", "completed": "训练完成", "failed": "失败"}
    state = "准备中"
    for row in events:
        state = states.get(row.get("event"), state)
        if row.get("stage") == "stage2_baseline" and row.get("event") in ("evaluation_start", "evaluation_progress"):
            state = "第二阶段起点验证中"
    for marker, label in (("FINISHED.json", "训练完成"), ("STOPPED.json", "已暂停"), ("FAILED.json", "失败")):
        if (run / marker).exists():
            state = label
    if list(run.glob("FAILED_rank*.json")):
        state = "失败"
    if latest.get("pid") and state not in ("训练完成", "已暂停", "失败"):
        try:
            if b"train_decider_movielens_stage2.py" not in Path(f"/proc/{latest['pid']}/cmdline").read_bytes():
                state = "进程已退出，请检查日志"
        except FileNotFoundError:
            state = "进程已退出，请检查日志"
    now = datetime.now().astimezone()
    total = config.get("total_updates", 6250)
    eta = None
    if len(trains) >= 5 and state not in ("训练完成", "已暂停", "失败"):
        seconds_per_step = statistics.median(row["elapsed_s"] for row in trains[-30:])
        eval_seconds = statistics.median([row["elapsed_s"] for row in evaluations]) if evaluations else None
        if eval_seconds:
            upcoming = {step for step in range(1000, total + 1, 1000) if step > current}
            upcoming.update(step for step in (3125, 6250) if step > current)
            remaining = (total - current) * seconds_per_step + len(upcoming) * eval_seconds
            eta = (now + timedelta(seconds=remaining)).isoformat(timespec="minutes")
    summary = {"generated_at": now.isoformat(timespec="seconds"), "run": str(run.resolve()),
               "state": state, "update": current, "total_updates": total, "estimated_training_finish": eta,
               "latest_event": latest, "config": config, "training": trains, "validation": evaluations}
    lines = ["# MovieLens 第二阶段训练", "", f"更新时间：{summary['generated_at']}", "",
             f"状态：**{state}**；更新：**{current}/{total}**。", "",
             "起点：KuaiSAR + MMLU 完成 2 epoch 的 step 6876；继续同一个 LoRA，重新初始化优化器。", "",
             "MovieLens-32M + Movies Enriched：训练 100,000、验证 10,000、测试 10,000；用户隔离，0.5～5.0 十档等量。", "",
             "2 epoch；输入上限 10,000 token（含题目和选项）；GPU 0、5、6、7；LoRA CE，global batch 32，峰值 LR 1e-5。", "",
             "Step 0 是经过 KuaiSAR 训练的第二阶段起点，不是原始 v8 zero-shot。测试集不参与梯度更新或选模。", ""]
    if eta:
        lines.extend([f"按近期速度估计训练与验证结束：{eta}。不含最终测试或额外中断。", ""])
    if latest.get("event") == "evaluation_progress":
        lines.extend([f"验证进度：rank 0 完成 {latest.get('local_completed_questions')}/{latest.get('local_expected_questions')}；四卡共 {latest.get('global_expected_questions')} 条。", ""])
    if trains:
        lines.extend([f"最近 CE：{number(trains[-1].get('ce'))}；累计训练样本访问：{trains[-1].get('questions_seen')}。", ""])
    lines.extend(["| 验证 step | NLL | Accuracy | Macro-F1 | Pearson（argmax） | Pearson（期望评分） |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for row in evaluations:
        lines.append(f"| {row['update']} | {number(row.get('nll'))} | {number(row.get('accuracy'), True)} | {number(row.get('macro_f1'), True)} | {number(row.get('pearson_argmax'))} | {number(row.get('pearson_expected'))} |")
    if not evaluations:
        lines.append("| 尚无完整验证 | — | — | — | — | — |")
    if evaluations:
        lines.extend(["", "| 评分 | GT 数量 | 预测数量 | Precision | Recall | F1 |", "|---:|---:|---:|---:|---:|---:|"])
        for row in evaluations[-1]["per_class"]:
            lines.append(f"| {row['rating']:.1f} | {row['support']} | {row['predicted_count']} | {number(row['precision'], True)} | {number(row['recall'], True)} | {number(row['f1'], True)} |")
    best = run / "best_checkpoint.txt"
    if best.exists():
        lines.extend(["", f"最低验证 NLL 的 checkpoint：`{best.read_text().strip()}`。"])
    lines.extend(["", f"![训练曲线]({output.with_suffix('.png').name})", ""])
    atomic(output.with_suffix(".json"), json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic(output, "\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = [row["update"] for row in evaluations]
    if trains:
        axes[0, 0].plot([row["update"] for row in trains], [row["ce"] for row in trains], alpha=.55, label="Train CE")
    if evaluations:
        axes[0, 0].plot(x, [row["nll"] for row in evaluations], "o-", label="Validation NLL")
        axes[0, 1].plot(x, [row["accuracy"] for row in evaluations], "o-", label="Accuracy")
        axes[0, 1].plot(x, [row["macro_f1"] for row in evaluations], "o-", label="Macro F1")
        axes[1, 0].plot(x, [row["pearson_argmax"] for row in evaluations], "o-", label="Argmax rating")
        axes[1, 0].plot(x, [row["pearson_expected"] for row in evaluations], "o-", label="Expected rating")
        axes[1, 1].plot(x, [row["mae"] for row in evaluations], "o-", label="Argmax MAE")
        axes[1, 1].plot(x, [row["expected_rating_mae"] for row in evaluations], "o-", label="Expected rating MAE")
    for ax, title in zip(axes.flat, ("Cross entropy", "Validation classification", "Validation Pearson", "Rating error")):
        ax.set_title(title); ax.set_xlabel("Stage-two optimizer update"); ax.grid(alpha=.25)
        if ax.lines:
            ax.legend()
    axes[0, 1].set_ylim(0, 1); axes[1, 0].set_ylim(-1, 1)
    fig.suptitle("Decider LoRA | MovieLens-32M enriched | Stage 2")
    fig.tight_layout()
    temporary = output.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=150); plt.close(fig)
    temporary.replace(output.with_suffix(".png"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/decider_movielens_stage2_monitor.md"))
    parser.add_argument("--loop", type=int, default=0)
    args = parser.parse_args()
    while True:
        update(args.run, args.out)
        if not args.loop:
            break
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
