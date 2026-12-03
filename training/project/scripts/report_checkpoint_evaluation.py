#!/usr/bin/env python3
"""Render saved validation metrics without loading a model or changing training."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import time


DEFAULT_RUN = "runs/kuairand_rlcd_8k_10k_matched_gpu0_7_v1"
BINARY_ACTIONS = {
    "click_or_valid_play": "点击/有效播放",
    "like": "点赞",
    "follow": "关注",
    "comment": "评论",
    "share": "分享",
    "dislike": "不喜欢",
    "long_view": "长观看",
    "enter_profile": "进入主页",
    "complete_view": "完整观看",
    "short_view": "短观看",
    "over_duration": "超时长观看",
}
ORDINAL_ACTIONS = {
    "watch_time": "观看时长",
    "profile_dwell": "主页停留",
    "comment_dwell": "评论区停留",
    "watch_ratio": "观看比例",
}
COMMON_ACTIONS = ("click_or_valid_play", "long_view", "short_view", "complete_view")
VALIDATION_NAME = re.compile(r"validation_step_(\d+)(?:_[\w-]+)?\.json$")


def number(value, percent=False):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "—"
    if percent:
        return f"{value * 100:.3f}%"
    if 0 < abs(value) < 0.0001:
        return f"{value:.3e}"
    return f"{value:.4f}"


def count(value):
    return f"{value:,}" if isinstance(value, int) else "未记录"


def baseline(action, name):
    return action.get("baselines", {}).get(name, {})


def scores(action, metric, include_global=False):
    values = [action, baseline(action, "user_history")]
    if include_global:
        values.append(baseline(action, "train_frequency"))
    return " / ".join(number(item.get(metric)) for item in values)


def rarity(action):
    n, positives = action.get("n"), action.get("positives")
    if not n or positives is None:
        return "未记录/无有效样本"
    negatives = action.get("negatives", n - positives)
    if positives == 0 or negatives == 0:
        return "缺少一类；AUC/AP 不可定义"
    if positives < 20:
        return "正例 < 20；AUC/AP 不稳定"
    if negatives < 20:
        return "负例 < 20；AUC/AP 不稳定"
    return "两类均 ≥ 20；仍需看不确定性"


def common_summary(key, action):
    label = BINARY_ACTIONS[key]
    if not action or not action.get("n"):
        return f"- **{label}**：尚无有效指标，无法判断。"
    history = baseline(action, "user_history")
    comparisons = []
    for metric, name, higher in (
        ("roc_auc", "AUC", True),
        ("average_precision", "AP", True),
        ("log_loss", "NLL", False),
        ("brier", "Brier", False),
    ):
        model_value, history_value = action.get(metric), history.get(metric)
        if model_value is not None and history_value is not None:
            delta = model_value - history_value
            direction = "持平" if abs(delta) < 1e-8 else (
                "改善" if (delta > 0) == higher else "变差"
            )
            comparisons.append(f"{name} {direction}（差值 {delta:+.4f}）")
    text = "相对历史基线，" + "，".join(comparisons) + "。" if comparisons else "缺少可比较的历史基线。"
    mean, rate = action.get("mean_probability"), action.get("prevalence")
    if mean is not None and rate is not None:
        gap = 100 * (mean - rate)
        direction = "偏高" if gap > 0 else "偏低" if gap < 0 else "一致"
        text += f"预测均值{direction} {abs(gap):.3f} 个百分点。"
    auc, history_auc = action.get("roc_auc"), history.get("roc_auc")
    loss, history_loss = action.get("log_loss"), history.get("log_loss")
    if auc is not None and history_auc is not None and auc < history_auc:
        text += "优先检查个性化排序能力，后续可用去掉/打乱历史的对照定位。"
    elif loss is not None and history_loss is not None and loss > history_loss:
        text += "优先检查概率校准；校准参数应只在独立校准集拟合。"
    elif comparisons:
        text += "继续用独立留出数据和用户级置信区间确认增益。"
    if "不稳定" in rarity(action) or "不可定义" in rarity(action):
        text += "该行为样本覆盖不足，不能据此可靠判断排序能力。"
    return f"- **{label}**：{text}"


def interval(action, metric):
    confidence = action.get("ci95", {})
    estimate = confidence.get("metrics", {}).get(metric, {})
    if estimate.get("low") is None or estimate.get("high") is None:
        return "未记录", count(estimate.get("valid_replicates"))
    return f"[{number(estimate['low'])}, {number(estimate['high'])}]", count(estimate.get("valid_replicates"))


def render(metrics, source, run):
    actions = metrics["actions"]
    coverage = metrics.get("coverage", {})
    config_path = run / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    max_len = config.get("max_len")
    selected = config.get("training_selection", {}).get("selected_exposures", config.get("train_examples"))
    baseline_note = "历史基线统计全部允许的过去历史，模型接收的历史还受输入 token 上限截断；无未来泄漏，但信息量不严格等量，不能把差距全部归因于训练方法。"
    if max_len:
        baseline_note += f" 本运行输入上限为 {max_len:,} tokens。"
    if selected:
        baseline_note += f" 全局先验来自本运行选取的 {selected:,} 条训练曝光。"
    if run.name == "kuairand_rlcd_8k_10k_matched_gpu0_7_v1":
        baseline_note += " 本运行允许最多 64 条历史；此前训练子集审计中，被截断曝光完整保留历史条数的中位数约 41 条，随问题略变（不是本次验证覆盖统计）。"
    stage = metrics.get("prediction_stage")
    stage_label = {"uncalibrated": "未校准", "calibrated": "已校准"}.get(stage, stage or "未记录，无法确认校准状态")
    lines = [
        "# 检查点验证报告",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}。",
        f"运行：`{run.resolve()}`。",
        f"指标来源：[{source.name}]({source.resolve()})。",
        "",
        f"**训练更新：{count(metrics.get('update'))}；预测阶段：{stage_label}；总 NLL：{number(metrics.get('nll'))}。**",
        "",
        "本报告只读取该运行已保存的验证指标，不执行模型推理。结果属于验证集检查点评估；"
        "未校准指标不能当作最终校准效果，也不能证明连续交互模拟可靠。",
        "",
        "| 覆盖项目 | 数量 |",
        "|---|---:|",
        f"| 曝光 | {count(coverage.get('exposures'))} |",
        f"| 用户 | {count(coverage.get('users'))} |",
        f"| 行为问题 | {count(coverage.get('questions', metrics.get('n_questions')))} |",
        f"| 有指标的二元行为 | {sum(bool(actions.get(key, {}).get('n')) for key in BINARY_ACTIONS)} / 11 |",
        f"| 有指标的序数行为 | {sum(bool(actions.get(key, {}).get('n')) for key in ORDINAL_ACTIONS)} / 4 |",
        "",
        "覆盖数量是本次验证实际纳入的样本，不是完整数据集大小；缺失标签使不同行为的 N 可能不同。",
        "",
        "## 常见行为与历史基线的比较",
        "",
        "以下是同一批验证样本上的数值方向；不是与前一检查点比较，也不代表统计显著。",
        "",
    ]
    lines.extend(common_summary(key, actions.get(key, {})) for key in COMMON_ACTIONS)
    lines.extend([
        "",
        "下表直接读取模型的用户级 bootstrap 95% 置信区间；有效重复次数按指标分别记录。"
        "未计算模型与基线的配对差值置信区间，因此不能据此宣称优于基线具有统计显著性；100 次 bootstrap 仅作初筛。",
        "",
        "| 行为 | 模型 AUC 95% CI | 有效重复次数 | 模型 NLL 95% CI | 有效重复次数 |",
        "|---|---|---:|---|---:|",
    ])
    for key in COMMON_ACTIONS:
        action = actions.get(key, {})
        confidence = action.get("ci95", {})
        if confidence.get("method") == "user_cluster_percentile_bootstrap" and confidence.get("level") == .95:
            auc_ci, auc_repeats = interval(action, "roc_auc")
            nll_ci, nll_repeats = interval(action, "log_loss")
        else:
            auc_ci = auc_repeats = nll_ci = nll_repeats = "未记录"
        lines.append(f"| {BINARY_ACTIONS[key]} | {auc_ci} | {auc_repeats} | {nll_ci} | {nll_repeats} |")
    lines.extend([
        "",
        "## 二元行为",
        "",
        "`模型 / 历史 / 全局` 顺序固定。历史基线使用允许的过去行为，全局基线使用训练标签频率；"
        "基线的具体平滑规则见原始 JSON 的 `baseline_definition`。AUC、AP 越高越好，NLL、Brier、ECE 越低越好。"
        "ECE 为模型的 15 分箱结果；预测均值和发生率均针对本次验证样本。`—` 表示未记录或不可定义。",
        "",
        baseline_note,
        "",
        "| 行为 | N（正例） | AUC 模型/历史 | AP 模型/历史 | NLL 模型/历史/全局 | Brier 模型/历史/全局 | ECE | 预测均值 / 发生率 | 覆盖说明 |",
        "|---|---:|---|---|---|---|---:|---|---|",
    ])
    for key, label in BINARY_ACTIONS.items():
        action = actions.get(key, {})
        positives = action.get("positives")
        row = [
            f"{label} (`{key}`)",
            f"{count(action.get('n'))}（{count(positives)}）",
            scores(action, "roc_auc"),
            scores(action, "average_precision"),
            scores(action, "log_loss", True),
            scores(action, "brier", True),
            number(action.get("ece_15")),
            f"{number(action.get('mean_probability'), True)} / {number(action.get('prevalence'), True)}",
            rarity(action),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "正例少于 20 个时，AUC/AP 很容易受少量样本影响；缺少正例或负例时 AUC/AP 不可定义。"
        "零正例下很低的 NLL/Brier 不能证明模型学会了该行为。",
        "",
        "## 序数行为",
        "",
        "RPS 衡量有序区间概率误差，NLL 衡量真实区间的概率；两者越低越好，均不以秒为单位。",
        "",
        "| 行为 | N | RPS 模型/历史/全局 | NLL 模型/历史/全局 | 实际区间样本数 |",
        "|---|---:|---|---|---|",
    ])
    for key, label in ORDINAL_ACTIONS.items():
        action = actions.get(key, {})
        bins = action.get("bin_counts")
        row = [f"{label} (`{key}`)", count(action.get("n")), scores(action, "rps", True),
               scores(action, "log_loss", True), ", ".join(map(str, bins)) if bins is not None else "未记录"]
        lines.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "总 NLL 是验证问题加权平均；单行为 NLL 可能使用概率裁剪，不能直接把表格的简单平均当作总 NLL。"
        "本报告不将不同运行的历史结果混入本次运行，也不因某个指标下降而认定方法已经有效。",
        "",
    ])
    return "\n".join(lines)


def latest_validation(run):
    candidates = []
    for path in run.glob("validation_step_*.json"):
        match = VALIDATION_NAME.fullmatch(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    return max(candidates, key=lambda item: (item[0], item[1].stat().st_mtime_ns))[1] if candidates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(DEFAULT_RUN))
    parser.add_argument("--out", type=Path, default=Path("results/checkpoint_evaluation.md"))
    parser.add_argument("--watch", type=float, default=0,
                        help="等待结果时的轮询间隔（秒）；0 表示无结果就退出，生成一次报告后退出")
    args = parser.parse_args()
    if not math.isfinite(args.watch) or args.watch < 0:
        parser.error("--watch 必须为有限的非负秒数")
    if not args.run.is_dir():
        parser.error(f"运行目录不存在：{args.run}")
    if args.out.suffix.lower() != ".md":
        parser.error("--out 必须使用 .md 扩展名，避免覆盖原始指标")
    previous_message = None
    while True:
        source = latest_validation(args.run)
        metrics = None
        message = f"该运行尚无 validation_step_*.json：{args.run}；未生成评测报告。"
        if source is not None:
            try:
                candidate = json.loads(source.read_text(encoding="utf-8"))
                if not isinstance(candidate, dict) or not isinstance(candidate.get("actions"), dict):
                    raise ValueError("缺少 actions 指标对象")
                if not candidate["actions"] or not candidate.get("n_questions") or candidate.get("nll") is None:
                    raise ValueError("缺少有效的问题数量、总 NLL 或行为指标")
                metrics = candidate
            except (OSError, ValueError) as exc:
                message = f"最新验证指标尚不可读取：{source}（{exc}）；未生成评测报告。"
        if metrics is not None:
            report = render(metrics, source, args.run)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report, encoding="utf-8")
            print(f"已从 {source} 生成 {args.out}，update={metrics.get('update')}。", flush=True)
            return 0
        if message != previous_message:
            print(message, file=sys.stderr, flush=True)
            previous_message = message
        if args.watch == 0:
            return 2
        time.sleep(args.watch)


if __name__ == "__main__":
    raise SystemExit(main())
