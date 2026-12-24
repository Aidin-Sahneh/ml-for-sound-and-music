"""Cross-validation with preprocessing inside the folds, and nested selection of the preprocessing."""

import os
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler

SEED = 42
# Folds that run at the same time. The environment variable limits memory and CPU use.
N_JOBS = int(os.environ.get("GENRE_LAB_JOBS", min(4, os.cpu_count() or 1)))
GAP_FINE, GAP_CLEAR = 0.05, 0.15
STD_STABLE, STD_UNSTABLE = 0.03, 0.10
SCALERS = {"standard": StandardScaler, "power": PowerTransformer, "robust": RobustScaler}


def make_scaler(name):
    return SCALERS[name]()


def build_pipeline(model, scaler="standard", selector=None):
    """Impute and scale the numeric columns, encode the categories, select, classify."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", make_scaler(scaler))])
    prepare = ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include="number")),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_exclude="number"),
            ),
        ]
    )
    select = "passthrough" if selector is None else clone(selector)
    return Pipeline([("prepare", prepare), ("select", select), ("model", clone(model))])


def make_folds(n_splits, grouped):
    folds = StratifiedGroupKFold if grouped else StratifiedKFold
    return folds(n_splits=n_splits, shuffle=True, random_state=SEED)


def build_fs_search(model, X, candidates, *, grouped=False, n_splits=3, n_jobs=None):
    """Inner cross-validation that selects one of the preprocessing candidates."""
    grid = [
        {
            "prepare__numeric__scale": [make_scaler(options.get("scaler", "standard"))],
            "select": [options.get("selector", "passthrough")],
        }
        for options in candidates.values()
    ]
    return GridSearchCV(
        build_pipeline(model), grid, cv=make_folds(n_splits, grouped), scoring="accuracy", n_jobs=n_jobs
    )


def _fit_fold(estimator, X, y, groups, train, test):
    estimator = clone(estimator)
    # Only a grouped inner search needs the song ids.
    grouped = isinstance(getattr(estimator, "cv", None), StratifiedGroupKFold)
    options = {"groups": groups.iloc[train]} if grouped else {}
    estimator.fit(X.iloc[train], y.iloc[train], **options)
    train_accuracy = accuracy_score(y.iloc[train], estimator.predict(X.iloc[train]))
    return estimator, train_accuracy, estimator.predict(X.iloc[test])


def cross_validate_model(model, X, y, *, groups=None, n_splits=10, prebuilt=False, return_estimator=False):
    """Score a model on every fold. With groups, a song is never in training and test at once.

    A prebuilt estimator already contains its preprocessing. The folds run in parallel,
    except for a preprocessing search, which is parallel itself.
    """
    estimator = model if prebuilt else build_pipeline(model)
    folds = list(make_folds(n_splits, groups is not None).split(X, y, groups))
    results = Parallel(n_jobs=1 if isinstance(estimator, GridSearchCV) else N_JOBS)(
        delayed(_fit_fold)(estimator, X, y, groups, train, test) for train, test in folds
    )
    predictions = pd.Series(index=y.index, dtype=object)
    test_accuracy = []
    for (_, _, predicted), (_, test) in zip(results, folds):
        predictions.iloc[test] = predicted
        test_accuracy.append(accuracy_score(y.iloc[test], predicted))
    train_accuracy = np.array([r[1] for r in results])
    test_accuracy = np.array(test_accuracy)
    genres = sorted(y.unique())
    result = {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "mean_train_accuracy": train_accuracy.mean(),
        "mean_test_accuracy": test_accuracy.mean(),
        "std_test_accuracy": test_accuracy.std(),
        "mean_overfit_gap": (train_accuracy - test_accuracy).mean(),
        "f1_macro": f1_score(y, predictions, average="macro"),
        "f1_per_genre": pd.Series(f1_score(y, predictions, average=None, labels=genres), index=genres),
        "confusion": pd.DataFrame(confusion_matrix(y, predictions, labels=genres), index=genres, columns=genres),
        "oof_predictions": predictions,
        "grouped": groups is not None,
    }
    if return_estimator:
        result["estimators"] = [r[0] for r in results]
    return result


def run_variants(model, X, y, candidates, *, groups=None, n_splits=10):
    """Score each preprocessing candidate on its own."""
    return {
        name: cross_validate_model(
            build_pipeline(model, **options), X, y, groups=groups, n_splits=n_splits, prebuilt=True
        )
        for name, options in candidates.items()
    }


def chosen_variants(result, candidates):
    """Name of the candidate that the inner search selected in every outer fold."""
    names = list(candidates)
    return [names[search.best_index_] for search in result["estimators"]]


def format_chosen(chosen):
    name, count = Counter(chosen).most_common(1)[0]
    return f"{name} ({count}/{len(chosen)})"


def overfit_verdict(gap):
    if gap <= GAP_FINE:
        return "Fine"
    return "Mild overfit" if gap <= GAP_CLEAR else "Clear overfit"


def stability_verdict(std):
    if std < STD_STABLE:
        return "Stable across folds"
    return "Moderate spread" if std < STD_UNSTABLE else "Unstable"


def summarize_bakeoff(results):
    """One row per model with its scores and verdicts."""
    rows = []
    for name, result in results.items():
        row = {"model": name}
        for key in ("mean_train_accuracy", "mean_test_accuracy", "std_test_accuracy", "mean_overfit_gap", "f1_macro"):
            row[key] = result[key]
        row["overfit_verdict"] = overfit_verdict(result["mean_overfit_gap"])
        row["stability_verdict"] = stability_verdict(result["std_test_accuracy"])
        if "chosen" in result:
            row["chosen"] = result["chosen"]
        rows.append(row)
    return pd.DataFrame(rows)
