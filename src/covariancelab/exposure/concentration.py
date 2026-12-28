"""Concentration of a sensitivity or exposure vector."""
from __future__ import annotations

import numpy as np


def participation(weights: np.ndarray) -> float:
    a = np.abs(np.asarray(weights, float))
    s = a.sum()
    if s <= 0:
        return float("nan")
    p = a / s
    return float(1.0 / np.sum(p**2))
