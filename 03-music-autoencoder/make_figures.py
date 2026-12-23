"""Draw the model comparison of the README from results/models.csv (needs matplotlib)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, GRAY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
NAMES = {
    "baseline": "Course model",
    "cosine": "Cosine schedule",
    "mrstft_0.001": "Cosine, MR-STFT 0.001",
    "mrstft_0.01": "Cosine, MR-STFT 0.01",
    "long": "Cosine, MR-STFT 0.001, 20 epochs",
    "deep": "Deeper model",
    "deep_frozen": "Deeper, BatchNorm frozen from epoch 6",
    "stage2": "Deeper, second stage",
    "stage2_frozen": "Deeper, second stage, frozen BatchNorm (final)",
}


def main():
    with open(ROOT / "results" / "models.csv", encoding="utf-8", newline="") as f:
        scores = {row["model"]: row["val_mse"] for row in csv.DictReader(f)}
    values = [float(scores[m]) for m in NAMES]
    colors = [BLUE if m == "stage2_frozen" else GRAY for m in NAMES]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(list(NAMES.values()), values, height=0.62, color=colors)
    for y, model in enumerate(NAMES):
        ax.text(values[y] + 0.00006, y, scores[model], va="center", color=INK, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0d0d0")
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.0062)
    ax.set_xlabel("Validation MSE (lower is better)", color=MUTED)
    fig.savefig(ROOT / "figures" / "model_comparison.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
