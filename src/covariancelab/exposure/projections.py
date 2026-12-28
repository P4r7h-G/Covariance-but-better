"""Payoff-relevant exposure vectors and projected variances."""
from __future__ import annotations

import numpy as np

from ..derivatives.contracts import Contract


def exposure_vector(contract: Contract, n: int) -> np.ndarray | None:
    """Return w such that the payoff-relevant variance is w' Sigma w, or None if no such w exists."""
    w = np.zeros(n)
    if contract.kind == "call":
        w[contract.assets[0]] = 1.0
        return w
    if contract.kind in ("exchange", "spread"):
        w[contract.assets[0]] = 1.0
        w[contract.assets[1]] = -1.0
        return w
    if contract.kind == "basket":
        w[list(contract.assets)] = np.asarray(contract.weights, float)
        return w
    return None


def projected_variance(cov: np.ndarray, w: np.ndarray) -> float:
    return float(w @ cov @ w)


def direct_sample_variance(returns: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(returns, float) @ np.asarray(w, float)
    return float(np.var(x, ddof=1))
