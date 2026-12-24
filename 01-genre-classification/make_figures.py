"""Draw the result figures of the README from the files in results/ (needs matplotlib)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, GRAY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
MODELS = ["MLP", "logistic regression", "random forest", "k-NN", "decision tree"]
LABELS = ["MLP", "Logistic regression", "Random forest", "k-NN", "Decision tree"]


def read(name):
    with open(ROOT / "results" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def nested(rows, table, cv):
    found = {
        r["model"]: (float(r["test_accuracy"]), float(r["test_std"]))
        for r in rows
        if (r["table"], r["cv"], r["setup"]) == (table, cv, "nested")
    }
    return [found[m] for m in MODELS]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0d0d0")
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="y", labelcolor=INK)


def save(fig, name):
    fig.savefig(ROOT / "figures" / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_comparison(rows):
    panels = [
        ("Essentia, 993 songs", "essentia", "stratified"),
        ("GTZAN, 30 s", "gtzan_30s", "stratified"),
        ("GTZAN, 3 s, grouped by song", "gtzan_3s", "grouped_by_song"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
    for ax, (title, table, cv) in zip(axes, panels):
        scores = nested(rows, table, cv)
        best = max(scores)
        for y, (mean, std) in enumerate(scores):
            ax.barh(y, mean, height=0.62, color=BLUE if (mean, std) == best else GRAY)
            ax.errorbar(mean, y, xerr=std, color=INK, linewidth=1.2, capsize=3)
            ax.text(mean + std + 0.02, y, f"{mean:.3f}", va="center", color=INK, fontsize=10)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("Accuracy", color=MUTED)
        style(ax)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2)
    save(fig, "model_comparison.png")


def leakage(rows):
    grouped = nested(rows, "gtzan_3s", "grouped_by_song")
    ungrouped = nested(rows, "gtzan_3s", "ungrouped")
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for y, ((g, _), (u, _)) in enumerate(zip(grouped, ungrouped)):
        ax.plot([g, u], [y, y], color="#d0d0d0", linewidth=2, zorder=1)
        ax.text(g - 0.012, y, f"{g:.3f}", va="center", ha="right", color=INK, fontsize=10)
        ax.text(u + 0.012, y, f"{u:.3f}", va="center", color=INK, fontsize=10)
    rows_y = range(len(MODELS))
    ax.scatter([g for g, _ in grouped], rows_y, s=70, color=BLUE, zorder=2, label="folds grouped by song")
    ax.scatter([u for u, _ in ungrouped], rows_y, s=70, color=GRAY, zorder=2, label="folds ignore the song")
    ax.set_yticks(rows_y, LABELS)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(4.5, -0.5)
    ax.set_xlabel("Accuracy on 3 s excerpts", color=MUTED)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2, labelcolor=INK)
    style(ax)
    save(fig, "leakage.png")


def confusion(rows):
    genres = [r["true"] for r in rows]
    matrix = [[int(r[g]) for g in genres] for r in rows]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", BLUE])
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    # The scale ends at 20, so that the errors are visible next to the diagonal.
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=20)
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            if n:
                ax.text(j, i, n, ha="center", va="center", color="white" if n > 14 else INK, fontsize=9.5)
    ax.set_xticks(range(len(genres)), genres, rotation=45, ha="right")
    ax.set_yticks(range(len(genres)), genres)
    ax.set_xlabel("Predicted genre", color=MUTED)
    ax.set_ylabel("True genre", color=MUTED)
    style(ax)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.spines[:].set_color("#d0d0d0")
    ax.spines[:].set_visible(True)
    save(fig, "confusion_matrix.png")


if __name__ == "__main__":
    scores = read("models.csv")
    model_comparison(scores)
    leakage(scores)
    confusion(read("confusion_matrix.csv"))
