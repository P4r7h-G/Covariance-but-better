"""Selector B: ridge regression of each estimator's loss on observable features."""
from __future__ import annotations

import numpy as np


def fit_ridge(F: np.ndarray, loss: np.ndarray, penalty: float) -> np.ndarray:
    """Return coefficients including intercept. loss is observations x estimators."""
    F = np.asarray(F, float)
    Y = np.asarray(loss, float)
    X = np.column_stack([np.ones(len(F)), F])
    p = X.shape[1]
    A = X.T @ X + penalty * np.eye(p)
    A[0, 0] -= penalty
    return np.linalg.solve(A, X.T @ Y)


def predict(coef: np.ndarray, F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, float)
    X = np.column_stack([np.ones(len(F)), F])
    return X @ coef
