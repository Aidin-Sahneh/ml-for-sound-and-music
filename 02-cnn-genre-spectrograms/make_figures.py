"""Draw the result figures of the README from the files in results/ (needs matplotlib)."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, GRAY, INK, MUTED = "#257de0", "#8c8c8c", "#191919", "#666666"


def read(name):
    with open(ROOT / "results" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0d0d0")
    ax.tick_params(colors=MUTED, length=0)


def save(fig, name):
    fig.savefig(ROOT / "figures" / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def five_splits():
    rows = [
        (r["model"], [float(v) for k, v in r.items() if k.startswith("seed_")]) for r in read("splits.csv")
    ]
    rows.sort(key=lambda r: mean(r[1]), reverse=True)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for y, (name, scores) in enumerate(rows):
        color = BLUE if " + " in name else GRAY
        ax.plot([min(scores), max(scores)], [y, y], color="#e0e0e0", linewidth=2, zorder=1)
        ax.scatter(scores, [y] * len(scores), s=26, color=color, alpha=0.45, linewidth=0, zorder=2)
        ax.scatter(mean(scores), y, s=85, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(0.89, y, f"{mean(scores):.3f}", va="center", color=INK, fontsize=10)
    ax.scatter([], [], s=85, color=BLUE, label="ensemble")
    ax.scatter([], [], s=85, color=GRAY, label="single model")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2, labelcolor=INK)
    ax.text(0.89, -0.95, "mean", color=MUTED, fontsize=10)
    ax.set_yticks(range(len(rows)), [name[0].upper() + name[1:] if name != "k-NN" else name for name, _ in rows])
    ax.set_xlim(0.42, 0.88)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlabel("Test accuracy", color=MUTED)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    save(fig, "five_splits.png")


def size_and_data():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.7))

    rows = [r for r in read("configurations.csv") if r["test_accuracy"]]
    size = [int(r["parameters"]) for r in rows]
    test = [float(r["test_accuracy"]) for r in rows]
    train = [float(r["train_accuracy"]) for r in rows]
    left.plot(size, train, "o-", color=GRAY, linewidth=2, markersize=6)
    left.plot(size, test, "o-", color=BLUE, linewidth=2, markersize=6)
    left.text(size[-1] * 1.25, train[-1], "training", va="center", color=INK)
    left.text(size[-1] * 1.25, test[-1], "test", va="center", color=INK)
    below = {("1", "16"), ("2", "32"), ("3", "32"), ("5", "16")}
    for r, x, y in zip(rows, size, test):
        key = (r["blocks"], r["base_filters"])
        if key in {("4", "16"), ("4", "32")}:
            offset, align = (-4, 7), "right"
        else:
            offset, align = ((5, -13), "left") if key in below or key == ("4", "64") else ((-4, 7), "right")
        left.annotate(f"{key[0]} × {key[1]}", (x, y), textcoords="offset points", xytext=offset, ha=align, color=MUTED, fontsize=8.5)
    left.set_xscale("log")
    left.minorticks_off()
    left.set_xlim(400, 6e6)
    left.set_ylim(0.2, 1.05)
    left.set_xlabel("Parameters of the CNN (blocks × base filters)", color=MUTED)
    left.set_ylabel("Accuracy", color=MUTED)
    left.set_title("Model size", loc="left", fontsize=11, color=INK)

    rows = read("learning_curves.csv")
    for model, color in (("CNN from scratch", BLUE), ("MLP", GRAY)):
        points = [r for r in rows if r["model"] == model]
        x = [int(r["training_songs"]) for r in points]
        y = [float(r["test_mean"]) for r in points]
        std = [float(r["test_std"] or 0) for r in points]
        right.errorbar(x, y, yerr=std, color=color, marker="o", linewidth=2, markersize=6, capsize=3, elinewidth=1.2)
        right.text(x[-1] + 18, y[-1], model, va="center", color=INK)
    right.set_xlim(40, 1060)
    right.set_ylim(0.45, 0.85)
    right.set_xticks([79, 199, 399, 799])
    right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    right.set_xlabel("Training songs", color=MUTED)
    right.set_ylabel("Test accuracy", color=MUTED)
    right.set_title("Amount of training data", loc="left", fontsize=11, color=INK)

    for ax in (left, right):
        style(ax)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=3)
    save(fig, "size_and_data.png")


def confusion():
    rows = read("confusion_matrices.csv")
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", BLUE])
    panels = [
        ("CNN from scratch", "CNN from scratch, 0.810"),
        ("MLP", "MLP on descriptors, 0.745"),
        ("frozen CLAP + logistic regression", "Frozen CLAP features, 0.870"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, (model, title) in zip(axes, panels):
        part = [r for r in rows if r["model"] == model]
        genres = [r["true"] for r in part]
        matrix = [[int(r[g]) for g in genres] for r in part]
        # The scale ends at 10, so that the errors are visible next to the diagonal.
        ax.imshow(matrix, cmap=cmap, vmin=0, vmax=10)
        for i, row in enumerate(matrix):
            for j, n in enumerate(row):
                if n:
                    ax.text(j, i, n, ha="center", va="center", color="white" if n > 7 else INK, fontsize=9.5)
        ax.set_xticks(range(len(genres)), genres, rotation=45, ha="right")
        ax.set_yticks(range(len(genres)), genres)
        ax.set_xlabel("Predicted genre", color=MUTED)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.tick_params(length=0, labelcolor=INK)
        ax.spines[:].set_color("#d0d0d0")
    axes[0].set_ylabel("True genre", color=MUTED)
    fig.tight_layout(w_pad=2)
    save(fig, "confusion_matrices.png")


if __name__ == "__main__":
    five_splits()
    size_and_data()
    confusion()
