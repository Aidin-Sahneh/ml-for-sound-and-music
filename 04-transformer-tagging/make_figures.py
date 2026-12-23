"""Draw the model comparison of the README from results/models.csv (needs matplotlib)."""

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, GRAY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
NAMES = {
    "class_model": "Course transformer",
    "small": "Small transformer",
    "pos_sin": "Small, sinusoidal positions",
    "pos_learned": "Small, learned positions",
    "cls": "Small, learned positions, CLS token",
    "overlap": "Small, learned positions, overlap",
    "cnn": "Course CNN",
    "big": "Large transformer",
    "big_patchout": "Large, patchout",
    "big_mixup": "Large, patchout, mixup",
    "big_long": "Large, patchout, mixup, 10 s",
    "big_overlap": "Large, overlap (final)",
}


def main():
    with open(ROOT / "results" / "models.csv", encoding="utf-8", newline="") as f:
        scores = {row["model"]: row["test_pr_auc"] for row in csv.DictReader(f)}
    values = [float(scores[m]) for m in NAMES]
    colors = [BLUE if m == "big_overlap" else GRAY for m in NAMES]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(list(NAMES.values()), values, height=0.62, color=colors)
    for y, model in enumerate(NAMES):
        text = str(Decimal(scores[model]).quantize(Decimal("0.001"), ROUND_HALF_UP))
        ax.text(values[y] + 0.004, y, text, va="center", color=INK, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0d0d0")
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.42)
    ax.set_xlabel("PR-AUC on the test set (chance level 0.053)", color=MUTED)
    fig.savefig(ROOT / "figures" / "model_comparison.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
