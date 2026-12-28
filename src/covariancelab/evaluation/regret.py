"""Hindsight oracle and regret. The oracle is not deployable."""
from __future__ import annotations

import numpy as np


def oracle_losses(loss: np.ndarray) -> np.ndarray:
    """loss shape: observations x estimators. Returns the per-observation minimum."""
    return np.min(np.asarray(loss, float), axis=1)


def regret(loss: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    loss = np.asarray(loss, float)
    chosen = np.asarray(chosen, int)
    return loss[np.arange(len(chosen)), chosen] - oracle_losses(loss)
