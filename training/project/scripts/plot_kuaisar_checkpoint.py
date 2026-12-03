#!/usr/bin/env python3
"""Plot a saved paired KuaiSAR checkpoint report; CPU only, no model inference."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def render(report, output):
    if not report.get("pairing", {}).get("verified"):
        raise ValueError("A verified paired evaluation report is required")
    if report["protocol"].get("decision_threshold") != .5:
        raise ValueError("This plot expects the report's fixed 0.5 decision threshold")
    order = ("zero_shot", "checkpoint", "train_frequency", "user_history")
    step = report["step"]
    self_check = report.get("self_comparison", False) or step == 0
    labels = ["Zero-shot", f"Step {step}" + ("\n(self-check)" if self_check else ""),
              "Training\nfrequency", "History\nfrequency"]
    colors = ["#94a3b8", "#2563eb", "#f59e0b", "#0d9488"]
    specs = [
        ("Overall weighted NLL ↓ (lower is better)",
         lambda m: m["weighted_nll"], False),
        ("All-question accuracy ↑ (higher is better)",
         lambda m: m["classification_summary"]["accuracy"], True),
        ("Binary positive-class micro-F1 ↑ (higher is better)",
         lambda m: m["classification_summary"]["binary_positive_micro_f1_at_05"], True),
        ("Click ROC-AUC ↑ (higher is better)",
         lambda m: m["actions"]["click"].get("roc_auc"), False),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#334155",
                         "xtick.color": "#475569", "ytick.color": "#475569"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    fig.subplots_adjust(top=.83, bottom=.16, left=.075, right=.98, hspace=.51, wspace=.22)
    for index, (ax, (title, accessor, percentage)) in enumerate(zip(axes.flat, specs)):
        values = [accessor(report["models"][name]) for name in order]
        if any(value is not None and (not math.isfinite(value) or value < 0)
               for value in values):
            raise ValueError(f"Invalid metric values: {title}")
        upper = max([value for value in values if value is not None] + [.1]) * 1.23 if index == 0 else 1.13
        for x, (value, color) in enumerate(zip(values, colors)):
            if value is None:
                ax.text(x, .025 * upper, "NA", ha="center", va="bottom", color="#64748b", fontstyle="italic")
                continue
            ax.bar(x, value, color=color, width=.65, zorder=3)
            text = f"{100 * value:.2f}%" if percentage else f"{value:.4f}"
            ax.text(x, value + .025 * upper, text, ha="center", va="bottom", fontsize=10, color="#0f172a")
        ax.set_xticks(range(len(order)), labels)
        ax.set_xlim(-.6, len(order) - .4)
        ax.set_ylim(0, upper)
        ax.set_title(title, loc="left", fontsize=11, pad=13)
        ax.grid(axis="y", color="#e2e8f0", zorder=0)
        ax.tick_params(axis="x", length=0, pad=8)
        if percentage:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        if index == 3:
            ax.axhline(.5, color="#64748b", linestyle="--", linewidth=1, zorder=2)
            ax.text(3.38, .51, "0.5", ha="right", va="bottom", fontsize=8, color="#64748b")
    title = "KuaiSAR | SELF-CHECK: step 0 compared with itself" if self_check else f"KuaiSAR | checkpoint step {step} vs. zero-shot and statistical baselines"
    coverage = report["coverage"]
    subtitle = (f"Same validation data: {coverage['exposures']:,} exposures, "
                f"{coverage['users']:,} users, {coverage['questions']:,} labeled questions")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#0f172a", y=.965)
    fig.text(.5, .91, subtitle, ha="center", color="#475569", fontsize=11)
    fig.text(.075, .075,
             "Binary decision threshold = 0.5; uncalibrated. Ordinal decisions use argmax. NA = undefined.\n"
             "Each labeled question has equal weight; F1 pools positive labels across binary actions only.\n"
             "Single-action evaluation only: joint behavior simulation is NOT validated. See the paired report for NLL confidence intervals.",
             ha="left", va="center", fontsize=9, color="#475569", linespacing=1.6)
    if self_check:
        fig.text(.5, .015, "SELF-CHECK ONLY — no fine-tuned evaluation result is shown.",
                 ha="center", color="#b45309", fontsize=10, fontweight="bold")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp.png")
    try:
        fig.savefig(temporary, dpi=180, facecolor="white")
        temporary.replace(output)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/kuaisar_checkpoint_step200.json"))
    parser.add_argument("--out", type=Path, help="PNG path; defaults to the report basename with .png")
    args = parser.parse_args()
    output = args.out or args.report.with_suffix(".png")
    if output.suffix.lower() != ".png":
        parser.error("--out must have a .png extension")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    render(report, output)
    print(json.dumps({"png": str(output.resolve()), "step": report["step"],
                      "self_check": report.get("self_comparison", False) or report["step"] == 0}))


if __name__ == "__main__":
    main()
