"""Draw the result figures of the README from the tables in results/."""

import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GRAY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
STEPS = {
    "baseline": "Course model",
    "layer_mix": "Mix of 12 audio layers",
    "mlp": "MLP heads",
    "mlp_aug": "Augmentation",
    "mlp_aug_tuned": "Grid search",
    "text_ft": "2 text layers fine-tuned",
    "text_ft4": "4 text layers fine-tuned",
    "ensemble(text_ft4)": "Ensemble of 3 seeds",
}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label(value):
    """Three decimals, rounded half up like the tables of the README."""
    return str(Decimal(str(value)).quantize(Decimal("0.001"), ROUND_HALF_UP))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0d0d0")
    ax.tick_params(colors=MUTED, length=0)


def progress(results, output):
    ablation = {row["model"]: row for row in read(results / "ablation.csv")}
    names = list(STEPS.values())
    values = [float(ablation[m]["test_R@10"]) for m in STEPS]
    spread = [float(ablation[m]["test_R@10_std"] or 0) for m in STEPS]
    for row in read(results / "final_evaluation.csv"):
        if row["audio"] == "whole song" and row["qb_norm_beta"] == "20":
            names.append("Whole song and QB-norm" if row["model"].startswith("validated") else "Final model (refit)")
            values.append(float(row["test_R@10"]))
            spread.append(0)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = [GRAY] + [BLUE] * (len(names) - 1)
    ax.barh(names, values, height=0.62, color=colors)
    for y, (value, std) in enumerate(zip(values, spread)):
        if std:
            ax.errorbar(value, y, xerr=std, color=INK, lw=1, capsize=2.5)
        ax.text(value + std + 0.006, y, label(value), va="center", color=INK, fontsize=10)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.48)
    ax.set_xlabel("Recall@10 on Song Describer", color=MUTED)
    fig.savefig(output / "recall_by_step.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def layers(results, output):
    rows = read(results / "audio_layers.csv")
    x = [int(r["layer"]) for r in rows]
    y = [float(r["val_score"]) for r in rows]
    best = max(range(len(y)), key=y.__getitem__)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6)
    for i, name in ((6, "course choice"), (best, "best on validation")):
        ax.annotate(f"{name}: {label(y[i])}", (x[i], y[i]), xytext=(0, 10), textcoords="offset points", ha="right",
                    color=INK, fontsize=10)
    style(ax)
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.set_xticks(x)
    ax.set_ylim(0, 0.33)
    ax.set_xlabel("OMAR-RQ layer", color=MUTED)
    ax.set_ylabel("Validation score", color=MUTED)
    fig.savefig(output / "audio_layers.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--output", type=Path, default=root / "figures")
    args = parser.parse_args()
    progress(args.results, args.output)
    layers(args.results, args.output)


if __name__ == "__main__":
    main()
