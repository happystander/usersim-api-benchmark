#!/usr/bin/env python3
"""Compare saved KuaiSAR checkpoint predictions with paired zero-shot and baselines.

CPU only: never loads model weights or changes the training process. The two
validation JSON files must be complete before running this report.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from laya_usersim.metrics import binary_metrics, ordinal_metrics
from laya_usersim.validation import _classification_summary

DEFAULT_RUN = "runs/kuaisar_rlcd_8k_10k_matched_gpu0_7_v1"
EPSILON = 1e-7
MODEL_NAMES = {
    "checkpoint": "检查点",
    "zero_shot": "zero-shot（step 0）",
    "train_frequency": "训练频率基线",
    "user_history": "历史频率基线",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_predictions(path):
    """Index by exposure and question, rejecting duplicates rather than dropping them."""
    records = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("event_id", "question_id", "example_index", "label", "qtype"):
            if not isinstance(row.get(key), int) or isinstance(row[key], bool):
                raise ValueError(f"{path}:{number}: invalid integer {key}")
        identity = row["event_id"], row["question_id"]
        if identity in records:
            raise ValueError(f"{path}:{number}: duplicate prediction {identity}")
        p = np.asarray(row.get("probabilities"), dtype=float)
        if p.ndim != 1 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError(f"{path}:{number}: invalid probability vector")
        if (p < 0).any() or (p > 1).any() or not np.isclose(p.sum(), 1, atol=1e-5):
            raise ValueError(f"{path}:{number}: probabilities must sum to one")
        if not 0 <= row["label"] < len(p):
            raise ValueError(f"{path}:{number}: invalid label")
        records[identity] = row
    if not records:
        raise ValueError(f"No predictions in {path}")
    return records


def align_predictions(checkpoint, zero_shot):
    if checkpoint.keys() != zero_shot.keys():
        extra = len(checkpoint.keys() - zero_shot.keys())
        missing = len(zero_shot.keys() - checkpoint.keys())
        raise ValueError(f"Prediction identities differ: {extra} extra, {missing} missing")
    identities = sorted(checkpoint)
    fields = ("example_index", "label", "qtype")
    for identity in identities:
        a, b = checkpoint[identity], zero_shot[identity]
        if any(a[key] != b[key] for key in fields):
            raise ValueError(f"Prediction labels/metadata differ at {identity}")
        if len(a["probabilities"]) != len(b["probabilities"]):
            raise ValueError(f"Prediction option counts differ at {identity}")
    return identities


def row_losses(labels, probabilities, binary):
    """Match repository metrics exactly, including binary clipping of p(positive)."""
    y, p = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    if binary:
        q = np.clip(p[:, 1], EPSILON, 1 - EPSILON)
        return -(y * np.log(q) + (1 - y) * np.log1p(-q))
    return -np.log(np.clip(p[np.arange(len(y)), y], EPSILON, 1))


def action_metrics(labels, probabilities, binary):
    p = np.asarray(probabilities, dtype=float)
    if binary:
        return binary_metrics(labels, p[:, 1])
    result = ordinal_metrics(labels, p)
    cm = np.asarray(result["confusion_matrix"], dtype=np.int64)
    support = cm.sum(axis=1)
    denominator = support + cm.sum(axis=0)
    observed = denominator > 0
    f1 = np.divide(2 * np.diag(cm), denominator, out=np.zeros(len(cm)), where=observed)
    result["macro_f1_observed_classes"] = float(f1[observed].mean())
    result["weighted_f1"] = float(np.dot(f1, support) / support.sum())
    return result


def paired_nll_intervals(losses, users, repeats=500, seed=42):
    """Resample whole users and retain question weighting inside each replicate."""
    if repeats < 20:
        raise ValueError("At least 20 bootstrap repeats are required")
    users = np.asarray(users)
    unique, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    reference_names = ("zero_shot", "train_frequency", "user_history")
    deltas = np.column_stack([losses["checkpoint"] - losses[name] for name in reference_names])
    sums = np.zeros((len(unique), len(reference_names)))
    np.add.at(sums, inverse, deltas)
    samples = []
    rng = np.random.default_rng(seed)
    if len(unique) >= 2:
        for _ in range(repeats):
            draw = rng.integers(len(unique), size=len(unique))
            samples.append(sums[draw].sum(axis=0) / counts[draw].sum())
    samples = np.asarray(samples)
    return {
        "method": "paired_user_cluster_percentile_bootstrap",
        "definition": "checkpoint minus reference; negative means lower NLL",
        "weighting": "each labeled question weighted equally; all questions of a user resampled together",
        "confidence_level": 0.95,
        "seed": seed,
        "repeats": repeats,
        "n_users": len(unique),
        "comparisons": {
            name: {
                "delta": float(deltas[:, i].mean()),
                "low": float(np.quantile(samples[:, i], .025)) if len(samples) else None,
                "high": float(np.quantile(samples[:, i], .975)) if len(samples) else None,
                "valid_replicates": len(samples),
            }
            for i, name in enumerate(reference_names)
        },
    }


def config_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def assert_saved_metrics(saved, actions, records, step, label):
    if saved.get("split") != "validation" or saved.get("update") != step:
        raise ValueError(f"{label}: split or checkpoint step mismatch")
    if saved.get("prediction_stage") != "uncalibrated":
        raise ValueError(f"{label}: expected uncalibrated predictions")
    if saved.get("n_questions") != len(records):
        raise ValueError(f"{label}: incomplete prediction count")
    for key, actual in actions.items():
        expected = saved["actions"][key]
        if actual["n"] != expected["n"]:
            raise ValueError(f"{label}/{key}: action count mismatch")
        if actual["n"] and not np.isclose(actual["log_loss"], expected["log_loss"], atol=1e-9, rtol=1e-9):
            raise ValueError(f"{label}/{key}: saved metrics disagree with predictions")


def build_report(run, step=200, repeats=500, seed=42):
    run = Path(run).resolve()
    config = read_json(run / "run_config.json")
    manifest = read_json(run / "data_manifest.json")
    schema = read_json(run / "schema.json")
    if manifest.get("dataset") != "KuaiSAR" or schema.get("dataset") != "KuaiSAR":
        raise ValueError("This report expects KuaiSAR data")
    keys = manifest["action_keys"]
    if config.get("action_keys") != keys:
        raise ValueError("Run config and manifest action order differ")
    binaries = schema["binary"]
    data = config_path(config["data"])
    source_manifest = data / "manifest.json"
    if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != config["data_manifest_sha256"]:
        raise ValueError("Source data manifest changed since training")
    paths = {
        "checkpoint_metrics": run / f"validation_step_{step:07d}.json",
        "checkpoint_predictions": run / f"validation_step_{step:07d}_predictions.jsonl",
        "zero_shot_metrics": run / "validation_step_0000000.json",
        "zero_shot_predictions": run / "validation_step_0000000_predictions.jsonl",
    }
    saved = {name: read_json(paths[name + "_metrics"]) for name in ("checkpoint", "zero_shot")}
    records = {name: read_predictions(paths[name + "_predictions"]) for name in ("checkpoint", "zero_shot")}
    identities = align_predictions(records["checkpoint"], records["zero_shot"])
    targets = np.load(data / "validation_targets.npy", mmap_mode="r")
    labels = np.load(data / "labels.npy", mmap_mode="r")
    user_ids = np.load(data / "user_id.npy", mmap_mode="r")
    n = len(identities)
    users = np.empty(n, dtype=np.int64)
    losses = {name: np.empty(n, dtype=float) for name in MODEL_NAMES}
    models = {name: {"actions": {}} for name in MODEL_NAMES}
    action_positions = [[] for _ in keys]
    for i, (event, qid) in enumerate(identities):
        row = records["checkpoint"][(event, qid)]
        example = row["example_index"]
        if not (0 <= example < len(targets) and 0 <= event < len(labels) and 0 <= qid < len(keys)):
            raise ValueError(f"Prediction index outside source arrays: {(event, qid)}")
        if int(targets[example, 0]) != event or int(labels[event, qid]) != row["label"]:
            raise ValueError(f"Prediction event/label differs from source arrays: {(event, qid)}")
        if row["qtype"] != (2 if keys[qid] in binaries else 1):
            raise ValueError(f"Unexpected question type at {(event, qid)}")
        users[i] = user_ids[event]
        action_positions[qid].append(i)
    for qid, key in enumerate(keys):
        positions = np.asarray(action_positions[qid], dtype=int)
        if not len(positions):
            for model in models.values():
                model["actions"][key] = {"n": 0}
            continue
        rows = [records["checkpoint"][identities[i]] for i in positions]
        y = np.array([row["label"] for row in rows], dtype=int)
        counts = np.asarray(manifest["splits"]["train"]["labels"][key]["class_counts"], dtype=float)
        prior = (counts + .5) / (counts.sum() + .5 * len(counts))
        history = []
        for row in rows:
            _, start, end = map(int, targets[row["example_index"]])
            past = labels[start:end, qid]
            valid = past[(past >= 0) & (past < len(prior))].astype(int)
            history.append((np.bincount(valid, minlength=len(prior)) + 10 * prior) / (len(valid) + 10))
        probabilities = {
            name: np.array([records[name][identities[i]]["probabilities"] for i in positions])
            for name in ("checkpoint", "zero_shot")
        }
        probabilities["train_frequency"] = np.broadcast_to(prior, (len(rows), len(prior)))
        probabilities["user_history"] = np.asarray(history)
        for name, p in probabilities.items():
            if p.shape != (len(rows), len(prior)):
                raise ValueError(f"Option counts disagree with training schema: {name}/{key}")
            models[name]["actions"][key] = action_metrics(y, p, key in binaries)
            losses[name][positions] = row_losses(y, p, key in binaries)
        for reference in ("train_frequency", "user_history"):
            actual = models[reference]["actions"][key]
            for name in ("checkpoint", "zero_shot"):
                expected = saved[name]["actions"][key]["baselines"][reference]
                if actual["n"] != expected["n"] or not np.isclose(actual["log_loss"], expected["log_loss"], atol=1e-9, rtol=1e-9):
                    raise ValueError(f"Rebuilt baseline differs from saved baseline: {name}/{key}/{reference}")
    for name in ("checkpoint", "zero_shot"):
        assert_saved_metrics(saved[name], models[name]["actions"], records[name], step if name == "checkpoint" else 0, name)
        models[name]["reported_logit_nll"] = saved[name]["nll"]
    for name, model in models.items():
        model["classification_summary"] = _classification_summary(model["actions"], binaries)
        model["weighted_nll"] = float(losses[name].mean())
    return {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run": str(run),
        "step": step,
        "self_comparison": step == 0,
        "coverage": {"questions": n, "exposures": len({event for event, _ in identities}), "users": len(np.unique(users))},
        "pairing": {"verified": True, "identity": ["event_id", "question_id"], "metadata": ["label", "example_index", "qtype"], "source_labels_verified": True},
        "sources": {key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for key, path in paths.items()},
        "protocol": {
            "decision_threshold": .5, "threshold_tuned": False, "prediction_stage": "uncalibrated",
            "nll_clip": EPSILON, "nll_weighting": "equal weight per labeled question",
            "binary_nll": "clip positive probability to [1e-7, 1-1e-7] then score truth",
            "ordinal_nll": "clip probability of true class to [1e-7, 1] then score truth",
            "train_frequency": "selected training exposures only; Jeffreys pseudocount 0.5 per class",
            "user_history": "allowed frozen past history, up to 64 events, shrunk toward training prior with strength 10",
            "history_information_caveat": "baseline counts all permitted history; model text is additionally truncated to 8192 tokens",
            "joint_behavior_validated": False,
        },
        "action_keys": keys,
        "binary_actions": list(binaries),
        "models": models,
        "paired_nll_ci95": paired_nll_intervals(losses, users, repeats, seed),
    }


def fmt(value, percent=False):
    if value is None:
        return "—"
    return f"{100 * value:.2f}%" if percent else f"{value:.4f}"


def render(report):
    step = report["step"]
    coverage = report["coverage"]
    lines = [
        f"# KuaiSAR 第 {step} 步检查点评估",
        "", f"生成时间：{report['generated_at']}。运行：`{report['run']}`。", "",
    ]
    if report["self_comparison"]:
        lines += ["**这是 step 0 对自身的脚本验证报告，不是微调后的评估结果。**", ""]
    lines += [
        f"同一验证集：**{coverage['exposures']:,} 条曝光、{coverage['users']:,} 位用户、{coverage['questions']:,} 个有效问题**。",
        "两份预测按曝光 ID 和问题 ID 配对，已核对标签、题型、样本索引及本地真实标签；允许保存顺序不同。",
        "", "## 整体指标", "",
        "所有模型与基线使用相同问题权重。Accuracy 包含二分类和分档问题；F1 只汇总二分类正类，不能与多分类 micro-F1 混用。",
        "二分类使用固定 **0.5 阈值，未调阈值、未校准**；分档问题使用 argmax。", "",
        "| 方法 | 加权 NLL ↓ | 全问题 Accuracy ↑ | 二分类正类 micro-F1 ↑ | 二分类 Precision | 二分类 Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, model in report["models"].items():
        c = model["classification_summary"]
        label = f"第 {step} 步" if name == "checkpoint" else MODEL_NAMES[name]
        lines.append(f"| {label} | {fmt(model['weighted_nll'])} | {fmt(c['accuracy'], True)} | {fmt(c['binary_positive_micro_f1_at_05'], True)} | {fmt(c['binary_positive_micro_precision_at_05'], True)} | {fmt(c['binary_positive_micro_recall_at_05'], True)} |")
    lines += [
        "", "加权 NLL 为所有有效问题的概率损失均值，二分类 p(正类) 裁剪到 [1e-7, 1−1e-7]，分档真实类别概率裁剪到 [1e-7, 1]。",
        f"训练器保存的未裁剪 logits NLL：检查点 {fmt(report['models']['checkpoint']['reported_logit_nll'])}，zero-shot {fmt(report['models']['zero_shot']['reported_logit_nll'])}；它与上述统一口径可能略有差异。",
        "", "## 配对 NLL 差值", "",
        f"按用户整体重采样 {report['paired_nll_ci95']['repeats']} 次，seed={report['paired_nll_ci95']['seed']}。差值 = 检查点 − 参照，负值更好；区间跨 0 时不能认定差异方向稳定。",
        "区间只反映这批验证用户的抽样不确定性，不包含重新训练和不同随机种子的变化。", "",
        "| 参照 | NLL 差值 | 95% bootstrap 区间 |", "|---|---:|---|",
    ]
    for name, value in report["paired_nll_ci95"]["comparisons"].items():
        lines.append(f"| {MODEL_NAMES[name]} | {fmt(value['delta'])} | [{fmt(value['low'])}, {fmt(value['high'])}] |")
    lines += [
        "", "训练频率基线来自本次选中的训练曝光，采用每类 0.5 的平滑；历史基线只统计允许的过去历史，并以强度 10 向训练先验收缩。",
        "历史基线统计最多 64 条允许的历史；模型还受 8k token 截断，两者实际历史信息量不完全相等。", "",
        "## 各二分类行为", "",
        "每项列出四种方法。缺失标签不纳入该题，N 会不同。AUC/AP 只在正负类均存在时定义；少数类不足 20 条时排序指标不稳定。",
        "F1=0 与 F1 不可定义区分展示；零正例时不因高 Accuracy 或低 NLL 宣称学会该行为。", "",
        "| 行为 | 方法 | N / 正例 | Accuracy | 正类 F1 | AUC | AP | NLL ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    rare = []
    for key in report["binary_actions"]:
        for name, model in report["models"].items():
            m = model["actions"][key]
            label = f"第 {step} 步" if name == "checkpoint" else MODEL_NAMES[name]
            if not m["n"]:
                lines.append(f"| `{key}` | {label} | 0 / — | — | — | — | — | — |")
                continue
            lines.append(f"| `{key}` | {label} | {m['n']} / {m['positives']} | {fmt(m['accuracy_at_05'], True)} | {fmt(m['f1_at_05'], True)} | {fmt(m['roc_auc'])} | {fmt(m['average_precision'])} | {fmt(m['log_loss'])} |")
        m = report["models"]["checkpoint"]["actions"][key]
        if not m["n"]:
            rare.append(f"`{key}`：没有有效标签。")
        elif min(m["positives"], m["negatives"]) == 0:
            rare.append(f"`{key}`：{m['positives']} 个正例、{m['negatives']} 个负例，缺少一类，AUC/AP 不可定义。")
        elif min(m["positives"], m["negatives"]) < 20:
            rare.append(f"`{key}`：仅 {m['positives']} 个正例、{m['negatives']} 个负例，排序指标仅供参考。")
    lines += ["", *["- " + warning for warning in rare], "", "## 分档行为", "",
        "Macro-F1 对真实或预测中出现过的类别取平均；两边均未出现的类别不计入。AUC/AP 不与二分类指标混算。", "",
        "| 行为 | 方法 | N | Accuracy | Macro-F1 | NLL ↓ | 实际各档数量 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for key in report["action_keys"]:
        if key in report["binary_actions"]:
            continue
        for name, model in report["models"].items():
            m = model["actions"][key]
            label = f"第 {step} 步" if name == "checkpoint" else MODEL_NAMES[name]
            lines.append(f"| `{key}` | {label} | {m['n']} | {fmt(m.get('accuracy'), True)} | {fmt(m.get('macro_f1_observed_classes'), True)} | {fmt(m.get('log_loss'))} | {m.get('bin_counts', '—')} |")
    lines += [
        "", "这里是验证集检查点评估；没有使用测试集，也没有在验证集调阈值。",
        "这些指标检查单项行为的概率与分类表现，尚未验证完播、点赞、关注等联合行为的生成质量。",
        "", "## 原始结果", "",
    ]
    for name, source in report["sources"].items():
        lines.append(f"- [{name}]({source['path']})")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(DEFAULT_RUN))
    parser.add_argument("--step", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("results/kuaisar_checkpoint_step200.md"))
    parser.add_argument("--bootstrap-repeats", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.step < 0 or args.bootstrap_repeats < 20:
        parser.error("--step must be nonnegative and --bootstrap-repeats at least 20")
    if args.out.suffix.lower() != ".md":
        parser.error("--out must have a .md extension")
    if args.step == 0 and args.out == Path("results/kuaisar_checkpoint_step200.md"):
        parser.error("Use an explicit separate --out for a step-0 self-comparison")
    report = build_report(args.run, args.step, args.bootstrap_repeats, args.seed)
    raw_paths = {Path(source["path"]).resolve() for source in report["sources"].values()}
    outputs = {args.out: render(report), args.out.with_suffix(".json"): json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}
    if any(path.resolve() in raw_paths for path in outputs):
        parser.error("Report output would overwrite a raw evaluation file")
    for path, contents in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)
    print(json.dumps({"markdown": str(args.out.resolve()), "json": str(args.out.with_suffix('.json').resolve()), "step": args.step, "coverage": report["coverage"], "weighted_nll": {name: model["weighted_nll"] for name, model in report["models"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
