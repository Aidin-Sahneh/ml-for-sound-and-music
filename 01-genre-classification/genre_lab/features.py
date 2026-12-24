"""Descriptive statistics of the features and the correlation filter."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.utils.validation import check_is_fitted

SKEW_LIMIT = 1.0
THRESHOLDS = (0.80, 0.85, 0.90, 0.95, 0.99)
# First match wins. "tempo" also covers the temporal descriptors of Essentia.
FAMILIES = {
    "chroma": ("chroma",),
    "rms": ("rms",),
    "spectral": ("spectral", "rolloff", "zero_crossing"),
    "harmony": ("harmony",),
    "perceptr": ("perceptr",),
    "tempo": ("tempo",),
    "mfcc": ("mfcc",),
}


def _numeric(X):
    return X.select_dtypes("number")


def feature_families(columns):
    """Group column names by family. Names without a known family go to "other"."""
    families = {name: [] for name in (*FAMILIES, "other")}
    for column in columns:
        family = next((f for f, keys in FAMILIES.items() if any(k in column for k in keys)), "other")
        families[family].append(column)
    return {name: members for name, members in families.items() if members}


def _short_family(column):
    if column.startswith(("rolloff", "zero_crossing")):
        return "spectral"
    return column.split("_")[0].rstrip("0123456789")


def distribution_summary(X):
    """Moments of every numeric column, the most skewed first."""
    X = _numeric(X)
    summary = pd.DataFrame(
        {
            "mean": X.mean(),
            "std": X.std(),
            "skew": X.skew(),
            "kurtosis": X.kurt(),
            "n_unique": X.nunique(),
        }
    )
    summary["high_skew"] = summary["skew"].abs() > SKEW_LIMIT
    return summary.sort_values("skew", key=np.abs, ascending=False)


def categorical_summary(X):
    """Most frequent value of every column that is not numeric."""
    rows = {}
    for column in X.columns.difference(_numeric(X).columns, sort=False):
        shares = X[column].value_counts(normalize=True)
        rows[column] = {
            "n_unique": X[column].nunique(),
            "top_value": shares.index[0],
            "top_share": shares.iloc[0],
            "n_missing": int(X[column].isna().sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["n_unique", "top_value", "top_share", "n_missing"])


def outlier_summary(X):
    """Share of values further than 1.5 interquartile ranges from the quartiles."""
    X = _numeric(X)
    low, high = X.quantile(0.25), X.quantile(0.75)
    margin = 1.5 * (high - low)
    outside = (X < low - margin) | (X > high + margin)
    return outside.mean().rename("outlier_fraction").sort_values(ascending=False).to_frame()


def correlation_matrix(X, method="pearson"):
    return _numeric(X).corr(method=method)


def _redundant(corr, threshold):
    """Mark every column that is correlated with an earlier one."""
    corr = np.nan_to_num(np.abs(np.atleast_2d(corr)))
    return (np.triu(corr, k=1) >= threshold).any(axis=0)


def top_correlated_pairs(X, n=15, method="pearson"):
    corr = correlation_matrix(X, method).abs()
    rows, columns = np.triu_indices(len(corr), k=1)
    pairs = pd.DataFrame(
        {
            "feature_a": corr.index[rows],
            "feature_b": corr.columns[columns],
            "abs_corr": corr.to_numpy()[rows, columns],
        }
    )
    return pairs.sort_values("abs_corr", ascending=False, kind="stable").head(n).reset_index(drop=True)


def correlation_threshold_sweep(X, thresholds=THRESHOLDS):
    """Number of columns that each threshold removes."""
    corr = correlation_matrix(X)
    dropped = [int(_redundant(corr, t).sum()) for t in thresholds]
    return pd.DataFrame(
        {"threshold": thresholds, "n_dropped": dropped, "n_kept": [X.shape[1] - d for d in dropped]}
    )


def drop_correlated(X, threshold=0.95):
    """Filter the whole table. Return the table and the removed names."""
    corr = correlation_matrix(X)
    dropped = corr.columns[_redundant(corr, threshold)].tolist()
    return X.drop(columns=dropped), dropped


class CorrelationDropper(TransformerMixin, BaseEstimator):
    """The same filter as a pipeline step, fitted on the training rows only."""

    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(X, rowvar=False)
        self.keep_ = ~_redundant(corr, self.threshold)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        return np.asarray(X, dtype=float)[:, self.keep_]


def rank_features(X, y, method="anova", random_state=42):
    """Score every numeric column against the genre with ANOVA F or mutual information."""
    X = _numeric(X)
    if method == "anova":
        scores = f_classif(X, y)[0]
    elif method == "mi":
        scores = mutual_info_classif(X, y, random_state=random_state)
    else:
        raise ValueError(f"unknown method: {method}")
    ranking = pd.DataFrame({"score": scores, "family": [_short_family(c) for c in X.columns]}, index=X.columns)
    return ranking.sort_values("score", ascending=False)
