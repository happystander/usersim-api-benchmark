#!/usr/bin/env python3
"""Project saved five-class Decider probabilities; never load or infer a model."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOMAINS = (
    ("amazon_movies", "Movies"),
    ("amazon_books", "Books"),
    ("google_local_2021_new_york", "Google Local · New York"),
)
COLORS = ["#355f9d", "#31a4a8", "#b89e24", "#e18141", "#b83d58"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_completed_domains(run):
    config_path = run / "run_config.json"
    config = json.loads(config_path.read_text())
    config_sha = json_digest(config)
    datasets, sources = {}, {}
    seen_indices, seen_ids = set(), set()
    for domain, _ in DOMAINS:
        directory = run / "domains"
        pp = directory / f"{domain}.predictions.jsonl"
        mp = directory / f"{domain}.metrics.json"
        cp = directory / f"{domain}.COMPLETE"
        marker = json.loads(cp.read_text())
        metrics = json.loads(mp.read_text())
        if (marker["config_sha256"] != config_sha or metrics["config_sha256"] != config_sha
                or marker["predictions_sha256"] != digest(pp)
                or marker["metrics_sha256"] != digest(mp)
                or metrics["cache_manifest_sha256"] != config["cache_manifest_sha256"]
                or metrics["protocol"] != config["protocol"]
                or metrics["rating_values"] != [1, 2, 3, 4, 5]
                or metrics["protocol"]["temperature"] != 1.0):
            raise ValueError(f"Completed result identity/protocol/hash mismatch: {domain}")
        rows = [json.loads(line) for line in pp.read_text().splitlines() if line.strip()]
        probabilities = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
        gold = np.asarray([r["answer_index"] for r in rows], dtype=np.int64)
        predicted = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
        if (len(rows) != 10000 or len(rows) != marker["n_questions"]
                or len(rows) != metrics["n_questions"] or probabilities.shape != (10000, 5)
                or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
                or not np.array_equal(predicted, probabilities.argmax(axis=1))
                or not np.array_equal(np.bincount(gold, minlength=5), [2000] * 5)):
            raise ValueError(f"Expected 10000 balanced five-class probability records: {domain}")
        confusion = np.zeros((5, 5), dtype=np.int64)
        np.add.at(confusion, (gold, predicted), 1)
        if confusion.tolist() != metrics["confusion_matrix"]:
            raise ValueError(f"Prediction/metric confusion mismatch: {domain}")
        for row in rows:
            if (row["index"] in seen_indices or row["id"] in seen_ids
                    or row["domain"] != domain or row["rating_values"] != [1, 2, 3, 4, 5]
                    or row["gold_rating"] != row["answer_index"] + 1):
                raise ValueError("Duplicate or inconsistent prediction identity")
            seen_indices.add(row["index"])
            seen_ids.add(row["id"])
        datasets[domain] = {"rows": rows, "probabilities": probabilities,
                            "gold": gold, "predicted": predicted,
                            "confusion": confusion, "metrics": metrics}
        sources[domain] = {"n_questions": len(rows), "files": {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in (("predictions", pp), ("metrics", mp), ("complete", cp))}}
    if seen_indices != set(range(30000)):
        raise ValueError("The three domains must cover exactly the same 30000-question suite")
    return config, datasets, sources


def fit_probability_pca(probabilities):
    """Centered covariance PCA; deterministic sign for each SVD component."""
    mean = probabilities.mean(axis=0)
    centered = probabilities - mean
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    for component in components:
        if component[np.argmax(np.abs(component))] < 0:
            component *= -1
    variance = singular_values ** 2 / (len(probabilities) - 1)
    if variance.sum() <= 0:
        raise ValueError("All probability vectors are identical; PCA has no variance")
    return mean, components, variance, variance / variance.sum()


def choose_samples(gold, count_per_class, rng):
    selected = []
    for label in range(5):
        available = np.flatnonzero(gold == label)
        if len(available) < count_per_class:
            raise ValueError("Requested sample exceeds actual class support")
        selected.extend(rng.choice(available, count_per_class, replace=False).tolist())
    # One fixed drawing order for both rows; avoid placing a whole class on top.
    return rng.permutation(np.asarray(sorted(selected), dtype=np.int64))


def plot(args):
    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    config, datasets, sources = load_completed_domains(run)
    step = config["adapter"]["progress"]["update"]
    all_probabilities = np.concatenate([datasets[d]["probabilities"] for d, _ in DOMAINS])
    mean, components, variance, ratio = fit_probability_pca(all_probabilities)
    anchors = (np.eye(5) - mean) @ components[:2].T
    rng = np.random.default_rng(args.seed)
    coordinates, selected = {}, {}
    for domain, _ in DOMAINS:
        data = datasets[domain]
        coordinates[domain] = (data["probabilities"] - mean) @ components[:2].T
        selected[domain] = choose_samples(data["gold"], args.per_class, rng)
    font_path = font_manager.findfont(font_manager.FontProperties(family="Noto Sans CJK SC"),
                                      fallback_to_default=False)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
                         "axes.unicode_minus": False, "svg.fonttype": "path",
                         "font.size": 11, "axes.labelsize": 11,
                         "axes.titlesize": 14, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "#fbfcfe"})
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True,
                             facecolor="#fbfcfe")
    fig.subplots_adjust(left=.080, right=.982, bottom=.16, top=.78, wspace=.12, hspace=.18)
    fig.suptitle(f"Decider step {step}：五档评分概率的共同 PCA 投影", y=.975,
                 fontsize=21, fontweight="bold", color="#18314d")
    fig.text(.5, .928,
             f"在全部 30,000 题上拟合；每域按真实评分各抽 {args.per_class:,} 题，共 {5 * args.per_class:,} 点（seed={args.seed}）",
             ha="center", fontsize=12, color="#37485b")
    fig.text(.5, .899,
             f"PC1 解释 {ratio[0]:.1%} 方差，PC2 解释 {ratio[1]:.1%}，合计 {ratio[:2].sum():.1%}；三域、两排共用坐标与色标",
             ha="center", fontsize=12, color="#37485b")
    legend = [Line2D([], [], marker="o", linestyle="", markersize=8, color=color,
                     label=f"{label + 1} 分") for label, color in enumerate(COLORS)]
    legend.append(Line2D([], [], marker="D", linestyle="", markersize=6, color="#76808d",
                         markerfacecolor="white", label="某一评分概率 = 100% 的参考点"))
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .875),
               ncol=6, frameon=False, handletextpad=.45, columnspacing=1.7)
    extent = np.concatenate([*coordinates.values(), anchors])
    lower, upper = extent.min(axis=0), extent.max(axis=0)
    margin = np.maximum(upper - lower, .05) * .09
    annotation_offsets = [(0, -12), (-12, 6), (-8, 8), (0, 10), (0, 10)]
    for col, (domain, title) in enumerate(DOMAINS):
        data, choice = datasets[domain], selected[domain]
        xy = coordinates[domain][choice]
        for row, label_key in enumerate(("gold", "predicted")):
            ax = axes[row, col]
            ax.set_facecolor("white")
            ax.grid(color="#dde3ea", linewidth=.65, alpha=.55, zorder=0)
            labels = data[label_key][choice]
            ax.scatter(xy[:, 0], xy[:, 1], c=np.asarray(COLORS)[labels], s=9,
                       alpha=.43, linewidths=0, rasterized=True, zorder=2)
            ax.scatter(anchors[:, 0], anchors[:, 1], marker="D", s=25,
                       facecolors="white", edgecolors="#7b8794", linewidths=.8, zorder=4)
            for i, ((x, y), offset) in enumerate(zip(anchors, annotation_offsets)):
                ax.annotate(f"{i + 1}分", (x, y), xytext=offset, textcoords="offset points",
                            ha="center", fontsize=8.5, color="#596678", zorder=5,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .6})
            ax.set_xlim(lower[0] - margin[0], upper[0] + margin[0])
            ax.set_ylim(lower[1] - margin[1], upper[1] + margin[1])
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=9, colors="#536479")
            if row == 0:
                ax.set_title(f"{title}\n全量 N = 10,000", pad=9, color="#18314d")
            else:
                ax.set_xlabel(f"PC1（{ratio[0]:.1%}）")
            if col == 0:
                ax.set_ylabel(("真实评分着色" if row == 0 else "预测评分着色")
                              + f"\nPC2（{ratio[1]:.1%}）", labelpad=10)
    fig.text(.08, .087,
             "读图：上下排是同一批点、同一位置，只改变颜色。上排颜色混合表示输出分布相近的题可能具有不同真值；\n"
             "下排色块主要来自 argmax 决策规则，并不独立证明识别能力。灰色菱形是五种 one-hot 概率向量的投影。",
             ha="left", va="center", fontsize=11, color="#37485b", linespacing=1.6)
    fig.text(.08, .027,
             "边界：这是决策概率的二维投影，不是隐藏层或语义嵌入；PCA 丢失信息、散点存在遮挡，不可只凭簇分离判断能力。",
             ha="left", va="center", fontsize=10.5, color="#7b4c36")
    out.mkdir(parents=True, exist_ok=True)
    png, svg = out / "probability_pca.png", out / "probability_pca.svg"
    fig.savefig(png, dpi=180)
    fig.savefig(svg)
    plt.close(fig)
    report = {
        "created_at": datetime.now().astimezone().isoformat(), "run": str(run),
        "checkpoint_step": step, "source_predictions": sources,
        "run_config": {"path": str(run / "run_config.json"), "file_sha256": digest(run / "run_config.json"),
                       "canonical_sha256": json_digest(config)},
        "cache_manifest_sha256": config["cache_manifest_sha256"],
        "base": config["base"], "adapter": config["adapter"], "protocol": config["protocol"],
        "script": {"path": str(Path(__file__).resolve()), "sha256": digest(__file__)},
        "pca": {"input": "Saved raw T=1 native option probabilities, canonical ratings [1,2,3,4,5]",
                "fit_n": len(all_probabilities), "centered": True, "standardized": False,
                "mean": mean.tolist(), "components_all": components.tolist(),
                "projection_matrix_2_by_5": components[:2].tolist(),
                "variance": variance.tolist(), "explained_variance_ratio": ratio.tolist(),
                "explained_variance_ratio_2d": float(ratio[:2].sum()),
                "coordinate_formula": "xy = (probabilities - mean) @ projection_matrix_2_by_5.T",
                "component_sign_rule": "Largest-absolute loading in each component is positive",
                "one_hot_coordinates": anchors.tolist()},
        "sampling": {"seed": args.seed, "numpy_version": np.__version__,
                     "rng": "numpy.default_rng PCG64; domains Movies, Books, Google; class index 0..4",
                     "per_domain_per_true_class": args.per_class,
                     "per_domain": 5 * args.per_class, "replacement": False,
                     "same_samples_and_order_in_both_rows": True},
        "color_map_by_zero_based_class": {str(i): color for i, color in enumerate(COLORS)},
        "domains": {},
        "limitations": ["Output-probability projection, not semantic or hidden-state embeddings.",
                        "Predicted-color separation follows argmax and is not independent capability evidence.",
                        "PCA drops dimensions; overplotting and GT-balanced sampling affect visual density.",
                        "Coordinates were fitted on all 30000 outcomes; PCA used neither gold nor predicted labels.",
                        "This figure alone cannot demonstrate history use, causal reasoning, calibration, or absence of shortcuts."],
        "outputs": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in (png, svg)},
    }
    for domain, _ in DOMAINS:
        data = datasets[domain]
        samples = []
        for i in selected[domain]:
            row = data["rows"][int(i)]
            samples.append({"index": row["index"], "id": row["id"],
                            "gold_rating": int(data["gold"][i]) + 1,
                            "predicted_rating": int(data["predicted"][i]) + 1,
                            "probabilities": data["probabilities"][i].tolist(),
                            "xy": coordinates[domain][i].tolist(),
                            "input_ids_sha256": row["input_ids_sha256"]})
        report["domains"][domain] = {
            "n_full": len(data["rows"]), "n_drawn": len(samples),
            "confusion_full_rows_gold_columns_predicted": data["confusion"].tolist(),
            "full_gold_counts": np.bincount(data["gold"], minlength=5).tolist(),
            "full_prediction_counts": np.bincount(data["predicted"], minlength=5).tolist(),
            "sample_gold_counts": np.bincount(data["gold"][selected[domain]], minlength=5).tolist(),
            "sample_prediction_counts": np.bincount(data["predicted"][selected[domain]], minlength=5).tolist(),
            "samples_in_draw_order": samples,
        }
    json_path = out / "probability_pca.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    readme = f"""# Decider step {step}：评分概率 PCA

![评分概率 PCA](probability_pca.png)

[SVG 矢量图](probability_pca.svg) · [投影矩阵、来源 SHA 与抽样明细](probability_pca.json)

这是已完成 OOD 评分任务的**五维决策概率**可视化。没有运行模型，没有提取隐藏层，也没有使用 GPU。
三个数据域分别为 Movies、Books、Google Local New York；每域完整结果为 10000 题，真实评分 1–5 各 2000 题。

## 坐标与抽样

- 在全部 30000 个 `[P(1), P(2), P(3), P(4), P(5)]` 向量上统一拟合中心化 PCA；不按维度标准化。
- PC1 解释方差 **{ratio[0]:.2%}**，PC2 **{ratio[1]:.2%}**，二维合计 **{ratio[:2].sum():.2%}**。
- 每域按真实评分各抽 {args.per_class} 题，共 {5 * args.per_class} 点，seed={args.seed}，无放回。
- 上下排是同一批点：上排颜色是真实评分，下排颜色是 native T=1 argmax 预测评分。
- 所有面板共享坐标、轴范围和五档颜色；灰色菱形表示某一评分概率为 100% 的 one-hot 参考位置。
- `probability_pca.json` 保存全部 PCA 分量、均值、方差、每域完整混淆矩阵，以及每个绘图样本的身份、概率和坐标。

## 如何解读

上排展示真实评分是否对应不同的输出概率模式。相同位置附近混合多个真值，意味着这些样本的模型输出相似，
但实际评分不同。下排按预测着色后的区域分离主要受 argmax 定义影响，不能单独作为能力证据。
上下排的点数与位置完全相同，颜色变化可以帮助辨认哪些概率区域含有多种真实评分。

这是概率空间的二维投影，**不是语义空间、隐藏层表示或推理链**。即使二维图出现簇，也不能据此证明使用了
用户历史、具备因果推理或没有数据捷径。PCA 会丢弃部分信息；散点遮挡、透明度与抽样也会影响可见密度。
请结合完整 10000 题上的 Accuracy、macro-F1、逐档召回率和混淆矩阵判断效果。

## 来源与复现

- 结果目录：`{run}`
- 固定输入 manifest SHA256：`{config['cache_manifest_sha256']}`
- 源预测、metrics、COMPLETE 和 run_config 的 SHA，以及 base/adapter 身份已保存在 JSON；生成前已核对标记、SHA、题数、标签分布与混淆矩阵。
- 绘图脚本：`scripts/plot_decider_probability_pca.py`

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 .venv-decider/bin/python scripts/plot_decider_probability_pca.py
```
"""
    (out / "probability_README.md").write_text(readme)
    print(json.dumps({"status": "PASS", "fit_n": len(all_probabilities),
                      "drawn_per_domain": 5 * args.per_class,
                      "explained_variance_ratio": ratio[:2].tolist(),
                      "png": str(png), "svg": str(svg), "json": str(json_path)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(ROOT / "runs/decider_ood_ratings_20260926/step_00003554"))
    parser.add_argument("--out", default=str(ROOT / "results/decider_capability_visuals"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-class", type=int, default=500)
    args = parser.parse_args()
    if not 1 <= args.per_class <= 2000:
        parser.error("--per-class must be between 1 and the actual class support 2000")
    plot(args)


if __name__ == "__main__":
    main()
