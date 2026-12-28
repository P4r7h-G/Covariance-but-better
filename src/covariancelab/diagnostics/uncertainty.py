"""Sampling uncertainty of a projected variance under a Gaussian approximation."""
from __future__ import annotations

import numpy as np

from .distortion import quadratic


def projected_variance_se(returns: np.ndarray, w: np.ndarray) -> float:
    """Standard error of the sample variance of r @ w. Gaussian formula, labelled as such."""
    x = np.asarray(returns, float) @ np.asarray(w, float)
    t = len(x)
    if t < 3:
        return float("nan")
    v = float(np.var(x, ddof=1))
    return float(v * np.sqrt(2.0 / (t - 1)))


def distortion_interval(candidate: np.ndarray, reference: np.ndarray, w: np.ndarray, returns: np.ndarray) -> dict:
    from .distortion import distortion

    d = distortion(candidate, reference, w)
    se = projected_variance_se(returns, w)
    ref = d["reference_variance"]
    d["reference_se"] = se
    if d["relative_reliable"] and np.isfinite(se):
        half = 1.96 * se / ref
        d["relative_low"] = d["relative_difference"] - half
        d["relative_high"] = d["relative_difference"] + half
    else:
        d["relative_low"] = d["relative_high"] = float("nan")
    d["candidate_variance_check"] = quadratic(candidate, w)
    return d
