"""Cleaning that does not depend on the labels or on the folds."""


def drop_constant_columns(X):
    """Remove columns with a single value. Return the table and the removed names."""
    constant = [column for column in X.columns if X[column].nunique(dropna=False) <= 1]
    return X.drop(columns=constant), constant
