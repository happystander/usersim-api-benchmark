#!/usr/bin/env python3
"""Read a Kev run and write a Chinese Markdown status report, JSON and PNG."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from datetime import datetime


PHASES = {
    "initializing": "初始化模型与数据", "starting": "初始化模型与数据",
    "initial_evaluation": "训练前 zero-shot 验证", "zero_shot": "训练前 zero-shot 验证",
    "initial_eval": "训练前 zero-shot 验证", "training": "训练中",
    "evaluation": "验证中", "evaluating": "验证中", "validation": "验证中",
    "checkpointing": "保存检查点", "complete": "训练完成", "completed": "训练完成",
    "finished": "训练完成", "stopped": "训练已停止", "failed": "运行失败",
    "error": "运行失败", "unknown": "未收到明确的运行状态",
}

BINARY_ACTIONS = {
    "click": "点击", "like": "点赞", "follow": "关注", "share": "转发",
    "search": "搜索", "search_item_related": "搜索内容与视频相关",
    "complete_view": "完整观看", "short_view": "短观看",
    "over_duration": "观看超过视频时长", "long_view": "长观看",
}
ORDINAL_ACTIONS = {"watch_time": "观看时长", "watch_ratio": "观看比例"}


def read_json(path: Path, warnings: list[str]):
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as exc:
        warnings.append(f"暂不能读取 {path.name}: {exc}")
        return None


def read_jsonl(path: Path, warnings: list[str]):
    if not path.exists():
        return []
    result = []
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        result.append(value)
                except ValueError:
                    # A writer may currently be appending the final line.
                    warnings.append(f"{path.name} 第 {number} 行尚不完整或不可解析，已跳过")
    except OSError as exc:
        warnings.append(f"暂不能读取 {path.name}: {exc}")
    return result


def first(mapping, *keys):
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def step_of(record):
    return first(record, "step", "update", "global_step")


def eval_point(record):
    metrics = record.get("metrics", record)
    classification = metrics.get("classification_summary", {})
    return {
        "step": step_of(record),
        "stage": first(record, "stage") or metrics.get("stage"),
        "nll": first(metrics, "nll", "weighted_nll", "question_weighted_nll"),
        "exposure_nll": first(metrics, "exposure_nll", "exposure_weighted_nll"),
        "accuracy": first(classification, "accuracy") if classification else metrics.get("accuracy"),
        "micro_f1": first(classification, "binary_positive_micro_f1_at_05") if classification else first(metrics, "binary_positive_micro_f1_at_05", "micro_f1"),
        "click_auc": metrics.get("actions", {}).get("click", {}).get("roc_auc", metrics.get("click_auc")),
        "n_questions": first(metrics, "n_questions", "questions"),
        "coverage": metrics.get("coverage"),
        "source": record.get("source"),
        "actions": metrics.get("actions", {}),
    }


def snapshot(run: Path):
    run = run.resolve()
    warnings = []
    config = read_json(run / "run_config.json", warnings) or {}
    events = read_jsonl(run / "events.jsonl", warnings)
    status = {}
    phase = "unknown"
    for event in events:
        status.update(event)
        name = event.get("event")
        if name == "model_loading":
            phase = "initializing"
        elif name in ("start", "resumed", "train", "evaluation_complete"):
            phase = "training"
        elif name == "evaluation_start":
            phase = "initial_evaluation" if event.get("update") == 0 else "evaluation"
            status.pop("rank0_exposures", None)
            status.pop("rank0_total", None)
            status.pop("elapsed_s", None)
        elif name in ("finished", "stopped", "failed", "error"):
            phase = name
    rows = read_jsonl(run / "train_metrics.jsonl", warnings)
    if not rows:
        rows = [r for r in events if r.get("event") == "train"]
    rows = [r for r in rows if step_of(r) is not None]
    evaluations = [eval_point(record) for record in read_jsonl(run / "eval_metrics.jsonl", warnings)]
    for pattern in (() if evaluations else ("evaluations/validation_step*.json",)):
        for path in sorted(run.glob(pattern)):
            record = read_json(path, warnings)
            if record:
                record["source"] = str(path)
                point = eval_point(record)
                if point["step"] is not None:
                    evaluations.append(point)
    evaluations = sorted({p["step"]: p for p in evaluations if number(p["step"]) is not None}.values(), key=lambda p: p["step"])
    for name, state in (("FINISHED.json", "complete"), ("STOPPED.json", "stopped"), ("FAILED.json", "failed")):
        marker = read_json(run / name, warnings)
        if marker is not None:
            phase = state
            status = {**status, **marker}
    pid = first(status, "pid", "rank0_pid")
    alive = None
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
    if alive is False and phase not in ("complete", "completed", "finished", "stopped", "failed", "error"):
        warnings.append("状态文件记录的进程已不存活；尚无完成标记，不能认定训练成功结束。")
        phase = "stopped"
    latest = rows[-1] if rows else None
    current_step = step_of(status)
    if current_step is None and latest:
        current_step = step_of(latest)
    checkpoint = first(status, "checkpoint", "latest_checkpoint")
    if checkpoint is None:
        pointer = read_json(run / "latest_checkpoint.json", warnings)
        if pointer:
            checkpoint = first(pointer, "checkpoint", "path")
    measured_seconds = None
    training_events = [event for event in events if event.get("event") == "train"]
    if len(training_events) >= 2:
        previous, current = training_events[-2:]
        elapsed = current["time"] - previous["time"]
        steps = current["update"] - previous["update"]
        if steps > 0 and elapsed > 0:
            measured_seconds = elapsed / steps
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run": str(run), "phase": phase, "phase_zh": PHASES.get(phase, phase),
        "pid": pid, "process_alive": alive, "step": current_step,
        "total_steps": first(status, "total_steps", "total_updates") or first(config, "total_steps", "total_updates"),
        "status": status, "config": config, "checkpoint": checkpoint,
        "latest_training": latest, "latest_validation": evaluations[-1] if evaluations else None,
        "observed_seconds_per_update": measured_seconds,
        "training": rows, "validation": evaluations, "warnings": warnings,
    }


def fmt(value, percent=False):
    value = number(value)
    if value is None:
        return "暂无"
    return f"{value:.2%}" if percent else f"{value:.5f}"


def action_tables(record):
    """Show the denominators and undefined positive metrics for each action."""
    if not record or not record.get("actions"):
        return ["", "逐动作指标：暂无已完成的完整验证结果。"]
    actions = record["actions"]
    stage = record.get("stage") or "未记录"
    lines = ["", f"最近完整验证的逐动作指标：**step {record['step']} / stage `{stage}`**。", "",
             "二分类 Accuracy 表示该动作的 yes/no 判断正确比例；F1 只衡量该动作的正类。缺失标签不计入该动作样本数。", "",
             "| 动作 | 有效样本 N | 正例数 | Accuracy@0.5 | 正类 F1@0.5 | 说明 |",
             "|---|---:|---:|---:|---:|---|"]
    for key, name in BINARY_ACTIONS.items():
        metrics = actions.get(key, {})
        count, positives = metrics.get("n"), metrics.get("positives")
        has_samples = number(count) is not None and count > 0
        accuracy = fmt(metrics.get("accuracy_at_05"), True) if has_samples else "NA"
        f1 = fmt(metrics.get("f1_at_05"), True) if has_samples and positives != 0 else "NA"
        note = "无有效标签，不能评估" if not has_samples else ""
        if has_samples and positives == 0:
            note = "无正例；Accuracy 仅反映负例判断，不能证明识别正例"
        lines.append(f"| {name}（{key}） | {count if count is not None else 'NA'} | {positives if positives is not None else 'NA'} | {accuracy} | {f1} | {note} |")
    lines.extend(["", "观看时长和观看比例使用六档分类；下表 Accuracy 表示预测档位完全正确的比例，不采用二分类的 0.5 阈值。", "",
                  "| 六档任务 | 有效样本 N | 六档 Accuracy | 说明 |", "|---|---:|---:|---|"])
    for key, name in ORDINAL_ACTIONS.items():
        metrics = actions.get(key, {})
        count = metrics.get("n")
        has_samples = number(count) is not None and count > 0
        accuracy = fmt(metrics.get("accuracy"), True) if has_samples else "NA"
        note = "" if has_samples else "无有效标签，不能评估"
        lines.append(f"| {name}（{key}） | {count if count is not None else 'NA'} | {accuracy} | {note} |")
    return lines


def atomic_text(path: Path, content: str):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def render_plot(data, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    fig.suptitle(f"Kev-0.8B / KuaiSAR | step {data['step'] if data['step'] is not None else 'pending'}", fontsize=15)
    val = data["validation"]
    train = data["training"]
    curves = [
        [("Train CE (exposure mean)", [(step_of(r), first(r, "ce", "loss", "train_loss")) for r in train]),
         ("Validation NLL (question mean)", [(r["step"], r["nll"]) for r in val])],
        [("Validation accuracy", [(r["step"], r["accuracy"]) for r in val])],
        [("Binary positive micro-F1 @ 0.5", [(r["step"], r["micro_f1"]) for r in val])],
        [("Click ROC-AUC", [(r["step"], r["click_auc"]) for r in val])],
    ]
    for i, (ax, series) in enumerate(zip(axes, curves)):
        plotted = False
        for label, points in series:
            points = [(x, y) for x, y in points if number(x) is not None and number(y) is not None]
            if points:
                ax.plot(*zip(*points), label=label, marker="o" if len(points) < 30 else None, markersize=4, linewidth=1.4)
                plotted = True
        ax.set_title(["Cross entropy / NLL (lower is better)", "All-question accuracy", "Positive-class micro-F1", "Click discrimination"][i], loc="left", fontsize=11)
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=.2)
        if i:
            ax.set_ylim(-.025, 1.025)
        if i in (1, 2):
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        if i == 3:
            ax.axhline(.5, color="grey", linestyle="--", linewidth=.8)
        if plotted:
            ax.legend(fontsize=8, loc="best")
        else:
            ax.text(.5, .5, "No completed measurements yet", ha="center", va="center", transform=ax.transAxes, color="#64748b")
    fig.text(.06, .025, "Raw probabilities (temperature 1); binary threshold 0.5. Training CE and validation NLL use different averaging units.\nOnly this Kev run is plotted. Missing values are not zero. One point does not establish a trend.", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .08, 1, .95))
    temporary = path.with_name(path.stem + ".tmp.png")
    try:
        fig.savefig(temporary, dpi=160, facecolor="white")
        temporary.replace(path)
    finally:
        plt.close(fig)


def render_markdown(data, png_name):
    cfg = data["config"]
    status = data["status"]
    last = data["latest_training"]
    step = str(data["step"]) if data["step"] is not None else "暂无更新记录"
    if data["total_steps"] is not None:
        step += f" / {data['total_steps']}"
    lines = ["# Kev-0.8B 训练监控", "", f"更新时间：{data['generated_at']}", "",
             f"状态：**{data['phase_zh']}**；已记录 optimizer step：**{step}**。",
             f"运行目录：`{data['run']}`。", ""]
    if cfg.get("smoke"):
        lines.extend(["**这是 smoke 验证运行，不是正式训练结果。**", ""])
    if data["pid"]:
        live = "存活" if data["process_alive"] else "已退出"
        lines.append(f"进程 PID：{data['pid']}（本次刷新检查：{live}）。")
    gpu = first(cfg, "CUDA_VISIBLE_DEVICES", "cuda_visible_devices", "gpus")
    context = first(cfg, "context_length", "max_length", "max_len", "max_context")
    lines.append(f"GPU：{gpu if gpu is not None else '配置尚未记录'}；上下文上限：{context if context is not None else '配置尚未记录'} tokens。")
    timestamp = first(status, "timestamp", "updated_at", "time")
    if number(timestamp) is not None:
        timestamp = datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")
    if timestamp:
        lines.append(f"训练进程最近状态更新时间：{timestamp}。")
    if status.get("message"):
        lines.extend(["", str(status["message"])])
    if data["phase"] in ("initial_evaluation", "evaluation") and status.get("rank0_exposures") is not None:
        lines.extend(["", f"验证进度（rank 0）：{status['rank0_exposures']} / {status.get('rank0_total', '未知')} 条曝光；已测耗时 {fmt(status.get('elapsed_s'))} 秒。此数值只表示 rank 0 的进度，不是全体 GPU 总数。"])
    lines.extend(["", "训练使用 CE + LoRA + pointer head；训练 CE 先在每条曝光内对问题求均值，再对曝光求均值。验证总 NLL 对有标签问题等权。"])
    if last:
        lines.extend(["", f"最近训练记录：step {step_of(last)}，CE={fmt(first(last, 'ce', 'loss', 'train_loss'))}。"])
        seconds = data["observed_seconds_per_update"]
        if number(seconds) is not None:
            lines.append(f"实测最近两次训练日志之间：平均 {seconds:.2f} 秒/更新（包括该区间内的验证、保存等停顿）。")
        if first(last, "elapsed_seconds", "elapsed_s") is not None:
            lines.append(f"训练日志记录的已运行时间：{first(last, 'elapsed_seconds', 'elapsed_s'):.1f} 秒。")
    else:
        lines.extend(["", "尚未记录完成的训练更新；现在不能用训练曲线判断是否有效。"])
    lines.extend(["", "| 验证 step | NLL↓ | Accuracy↑ | 正类 micro-F1@0.5↑ | click AUC↑ |", "|---:|---:|---:|---:|---:|"])
    for record in data["validation"]:
        lines.append(f"| {record['step']} | {fmt(record['nll'])} | {fmt(record['accuracy'], True)} | {fmt(record['micro_f1'], True)} | {fmt(record['click_auc'])} |")
    if not data["validation"]:
        lines.append("| 暂无已完成验证 | 暂无 | 暂无 | 暂无 | 暂无 |")
    lines.extend(action_tables(data["latest_validation"]))
    lines.extend(["", "step 0 是发布版 Kev 权重的 zero-shot 结果。指标使用未校准概率（temperature=1），二分类阈值固定为 0.5；多分类使用 argmax。Accuracy 包含所有有标签问题，micro-F1 只汇总二分类正类。", "",
                  "Accuracy 高可能来自负例占多数；同时观察 NLL、正类 F1 和 click AUC，并与相同验证样本的基线比较。缺失指标表示尚无结果，不代表 0。", "",
                  f"最新检查点：`{data['checkpoint']}`。" if data["checkpoint"] else "尚未记录完成的检查点。", "",
                  f"[直接打开 PNG 曲线]({png_name}) · [原始监控 JSON]({Path(png_name).with_suffix('.json')})", "", f"![训练曲线]({png_name})"])
    if data["warnings"]:
        lines.extend(["", "读取状态提示：", ""] + [f"- {warning}" for warning in data["warnings"]])
    return "\n".join(lines) + "\n"


def update(run: Path, out: Path):
    data = snapshot(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    render_plot(data, out.with_suffix(".png"))
    atomic_text(out.with_suffix(".json"), json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_text(out, render_markdown(data, out.with_suffix(".png").name))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/kev_training_monitor.md"))
    parser.add_argument("--watch", type=float, default=0, help="Refresh interval in seconds; zero renders once")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".md" or args.watch < 0:
        parser.error("--out must end in .md; --watch must be non-negative")
    try:
        while True:
            data = update(args.run, args.out)
            print(json.dumps({"generated_at": data["generated_at"], "phase": data["phase"], "step": data["step"], "out": str(args.out)}, ensure_ascii=False), flush=True)
            if not args.watch:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
