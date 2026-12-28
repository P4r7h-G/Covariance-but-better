"""Compare a candidate covariance with a reference along an exposure.

A disagreement is not, by itself, evidence that either estimate is wrong.
Relative distortion is withheld when the reference variance is too small.
"""
from __future__ import annotations

import numpy as np

VAR_FLOOR = 1e-10


def quadratic(cov: np.ndarray, w: np.ndarray) -> float:
    w = np.asarray(w, float)
    return float(w @ np.asarray(cov, float) @ w)


def distortion(candidate: np.ndarray, reference: np.ndarray, w: np.ndarray, floor: float = VAR_FLOOR) -> dict:
    ref = quadratic(reference, w)
    cand = quadratic(candidate, w)
    out = {
        "reference_variance": ref,
        "candidate_variance": cand,
        "absolute_difference": cand - ref,
        "relative_reliable": bool(ref > floor),
        "relative_difference": float("nan"),
        "volatility_difference": float("nan"),
    }
    if ref > floor and cand >= 0:
        out["relative_difference"] = cand / ref - 1.0
        out["volatility_difference"] = np.sqrt(max(cand, 0.0)) - np.sqrt(ref)
    return out


def flag_material(relative_difference: float, threshold: float) -> bool:
    return bool(np.isfinite(relative_difference) and abs(relative_difference) >= threshold)
