"""Figures of the notebooks (matplotlib)."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, power_transform

from .evaluation import GAP_CLEAR, GAP_FINE, overfit_verdict, stability_verdict

TRAIN, TEST, BAR, LINE = "#4c72b0", "#dd8452", "#4682b4", "#dc143c"
GAP_COLORS = {"Fine": "#2ca02c", "Mild overfit": "#ff7f0e", "Clear overfit": "#d62728"}


def _heatmap(ax, matrix, annot, fmt=".0f", vmax=None):
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=90)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    if annot:
        limit = image.norm.vmax / 2
        for (i, j), value in np.ndenumerate(values):
            color = "white" if value > limit else "#262626"
            ax.text(j, i, format(value, fmt), ha="center", va="center", color=color, fontsize=9)
    ax.figure.colorbar(image, ax=ax)


def _gap_limits(ax, vertical):
    line = ax.axvline if vertical else ax.axhline
    line(GAP_FINE, color="gray", linestyle="--", label=f"Fine ≤ {GAP_FINE}")
    line(GAP_CLEAR, color=LINE, linestyle="--", label=f"Clear > {GAP_CLEAR}")
    ax.legend(fontsize=8)


def plot_confusion_matrix(matrix, title=""):
    fig, ax = plt.subplots(figsize=(7, 6))
    _heatmap(ax, matrix, annot=True)
    ax.set(title=title, xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    return fig


def plot_cv_dashboard(result, model_name="", preprocess=None):
    """Accuracy of every fold, F1 of every genre and confusion matrix of one model."""
    fig, (folds, genres, confusion) = plt.subplots(1, 3, figsize=(16, 5))
    train, test = result["train_accuracy"], result["test_accuracy"]
    mean, std = result["mean_test_accuracy"], result["std_test_accuracy"]
    number = np.arange(1, len(test) + 1)
    folds.plot(number, train, "o--", color=TRAIN, label=f"Train ({train.mean():.3f})")
    folds.plot(number, test, "s-", color=TEST, label=f"Test ({mean:.3f} ± {std:.3f})")
    folds.fill_between(number, test, train, color=TEST, alpha=0.15, label=f"Gap ({result['mean_overfit_gap']:.3f})")
    folds.axhspan(mean - std, mean + std, color=TEST, alpha=0.15)
    folds.set(title="Accuracy per fold", xlabel="Fold", ylabel="Accuracy", ylim=(0, 1.05), xticks=number)
    folds.grid(alpha=0.3)
    folds.legend(loc="lower left", fontsize=8)

    f1 = result["f1_per_genre"].sort_values()
    genres.barh(f1.index, f1, color=BAR, height=0.6)
    genres.axvline(result["f1_macro"], color=LINE, linestyle="--", label=f"Macro F1 ({result['f1_macro']:.3f})")
    genres.set(title="F1 per genre, out-of-fold", xlabel="F1", xlim=(0, 1))
    genres.legend(loc="lower right", fontsize=8)

    _heatmap(confusion, result["confusion"], annot=True)
    confusion.set(title="Confusion matrix, out-of-fold", xlabel="Predicted", ylabel="True")

    verdict = f"{overfit_verdict(result['mean_overfit_gap'])}, {stability_verdict(std).lower()}"
    protocol = "folds grouped by song" if result["grouped"] else "stratified folds"
    details = f"{preprocess['dataset']} {preprocess['shape']}" if preprocess else ""
    fig.suptitle(f"{model_name} | {len(test)} {protocol} | {verdict}\n{details}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_model_bakeoff(results, title=""):
    """Training and test accuracy of several models next to their difference."""
    names = list(results)
    y = np.arange(len(names))
    train, test, std, gap = (
        np.array([r[key] for r in results.values()])
        for key in ("mean_train_accuracy", "mean_test_accuracy", "std_test_accuracy", "mean_overfit_gap")
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, max(3.5, 0.6 * len(names) + 1.5)))
    left.barh(y + 0.18, train, height=0.36, color=TRAIN, label="Train")
    left.barh(y - 0.18, test, height=0.36, color=TEST, xerr=std, capsize=4, label="Test ± std")
    left.set(title="Training and test accuracy", xlabel="Accuracy", xlim=(0, 1.05))
    left.legend(loc="lower right", fontsize=8)
    right.barh(y, gap, height=0.7, color=[GAP_COLORS[overfit_verdict(g)] for g in gap])
    right.set(title="Overfitting gap", xlabel="Gap (train - test)")
    _gap_limits(right, vertical=True)
    for ax in (left, right):
        ax.set_yticks(y, names)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_k_curve(results, ks, title=""):
    """Accuracy and gap against the number of selected features."""
    train, test, std, gap = (
        np.array([r[key] for r in results.values()])
        for key in ("mean_train_accuracy", "mean_test_accuracy", "std_test_accuracy", "mean_overfit_gap")
    )
    x = np.arange(len(ks))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    left.plot(x, train, "o-", color=TRAIN, label="Train")
    left.plot(x, test, "o-", color=TEST, label="Test")
    left.fill_between(x, test - std, test + std, color=TEST, alpha=0.2, label="Test ± std")
    left.set(title="Training and test accuracy", ylabel="Accuracy", ylim=(0, 1.05))
    left.legend(loc="lower right", fontsize=8)
    right.plot(x, gap, "o-", color=GAP_COLORS["Clear overfit"])
    right.set(title="Overfitting gap", ylabel="Gap (train - test)")
    _gap_limits(right, vertical=False)
    for ax in (left, right):
        ax.set_xticks(x, [str(k) for k in ks])
        ax.set_xlabel("Features kept")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_feature_distributions(X, y, columns, transform=None, title=""):
    """Box plot of each column by genre, with an optional Yeo-Johnson transform."""
    genres = sorted(y.unique())
    fig, axes = plt.subplots(1, len(columns), figsize=(3.2 * len(columns), 3.6), squeeze=False)
    for ax, column in zip(axes[0], columns):
        values = X[column].to_numpy(dtype=float)
        if transform == "yeo-johnson":
            values = power_transform(values.reshape(-1, 1), method="yeo-johnson").ravel()
        ax.boxplot(
            [values[(y == genre).to_numpy()] for genre in genres],
            widths=0.7,
            patch_artist=True,
            boxprops={"facecolor": BAR, "linewidth": 0.8},
            medianprops={"color": "black"},
            flierprops={"marker": "o", "markersize": 2},
        )
        ax.set_xticks(range(1, len(genres) + 1), genres, rotation=45, ha="right")
        ax.set_title(column, fontsize=10)
    axes[0][0].set_ylabel(transform or "raw")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_skew_histogram(summary, title="Skewness of the numeric features"):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(summary["skew"], bins=40, color=BAR, edgecolor="white")
    for limit in (-1, 1):
        ax.axvline(limit, color=LINE, linestyle="--")
    ax.set(title=title, xlabel="Skewness", ylabel="Features")
    fig.tight_layout()
    return fig


def plot_gaussian_overlay(X, columns, title=""):
    """Histogram of standardised columns with the standard normal density."""
    grid = np.linspace(-4, 4, 200)
    fig, axes = plt.subplots(1, len(columns), figsize=(4.2 * len(columns), 3.6), squeeze=False)
    for ax, column in zip(axes[0], columns):
        ax.hist((X[column] - X[column].mean()) / X[column].std(), bins=30, density=True, color=BAR, edgecolor="white")
        ax.plot(grid, norm.pdf(grid), color=LINE, label="N(0, 1)")
        ax.set_title(column, fontsize=10)
        ax.set_xlabel("Standardised value")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("Density")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation(matrix, title="", annot=True):
    size = max(5, 0.45 * len(matrix) + 2)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    _heatmap(ax, matrix.abs(), annot=annot, fmt=".2f", vmax=1)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_correlation_sweep(sweep, title="Columns removed by each correlation threshold"):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(sweep["threshold"], sweep["n_dropped"], "o-", color=BAR)
    for threshold, dropped in zip(sweep["threshold"], sweep["n_dropped"]):
        ax.annotate(str(dropped), (threshold, dropped), textcoords="offset points", xytext=(0, 6), ha="center")
    ax.set(title=title, xlabel="Threshold", ylabel="Columns removed")
    ax.margins(y=0.15)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_feature_ranking(ranking, top=25, title=""):
    best = ranking.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(best) + 1.2))
    ax.barh(best.index, best["score"], color=BAR)
    ax.set(title=title, xlabel="Score")
    fig.tight_layout()
    return fig


def plot_pca_variance(X, title="", targets=(0.90, 0.95, 0.99)):
    """Cumulative variance of the principal components after standard scaling."""
    scaled = StandardScaler().fit_transform(X.select_dtypes("number"))
    cumulative = np.cumsum(PCA().fit(scaled).explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, color=BAR)
    for target in targets:
        n = int(np.searchsorted(cumulative, target) + 1)
        ax.scatter(n, cumulative[n - 1], color=LINE, zorder=3)
        ax.annotate(f"{target:.0%}: {n}", (n, cumulative[n - 1]), textcoords="offset points", xytext=(6, -12))
    ax.set(title=title, xlabel="Components", ylabel="Cumulative variance", ylim=(0, 1.03))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
