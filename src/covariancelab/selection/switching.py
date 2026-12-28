"""Selector C and switching penalty."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def fit_weights(loss: np.ndarray) -> np.ndarray:
    """Nonnegative weights summing to one, minimising mean squared combined loss proxy.

    loss is observations x estimators. The combination is scored by the weighted average loss,
    which is a conservative stand-in when combined forecasts are not stored.
    """
    L = np.asarray(loss, float)
    k = L.shape[1]
    def obj(w):
        return float(np.mean(L @ w))
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(obj, np.full(k, 1.0 / k), bounds=[(0.0, 1.0)] * k, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def apply_switch_penalty(proposed: str, incumbent: str, predicted_gain: float, penalty: float) -> str:
    if proposed != incumbent and predicted_gain < penalty:
        return incumbent
    return proposed
