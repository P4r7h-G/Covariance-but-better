"""Features available at the decision time. True regimes and future losses are excluded."""
from __future__ import annotations

import numpy as np

from ..diagnostics.stability import recent_change
from ..exposure.concentration import participation


FEATURE_NAMES = ("concentration", "n_over_t", "condition", "mean_abs_corr", "vol_change", "corr_change", "disagreement")


def features(returns: np.ndarray, exposures: list[np.ndarray], forecasts: dict[str, np.ndarray]) -> np.ndarray:
    X = np.asarray(returns, float)
    t, n = X.shape
    S = np.cov(X, rowvar=False)
    eig = np.linalg.eigvalsh(np.atleast_2d(S))
    cond = float(eig[-1] / max(eig[0], 1e-18))
    R = np.corrcoef(X, rowvar=False)
    mask = ~np.eye(n, dtype=bool)
    conc = float(np.nanmean([participation(w) for w in exposures])) if exposures else float("nan")
    ch = recent_change(X)
    stacked = np.vstack([np.asarray(v, float) for v in forecasts.values()]) if forecasts else np.zeros((1, 1))
    disagreement = float(np.mean(np.std(stacked, axis=0) / np.maximum(np.mean(np.abs(stacked), axis=0), 1e-12)))
    return np.array([conc, n / t, cond, float(np.mean(np.abs(R[mask]))) if n > 1 else 0.0,
                     ch["vol_change"], ch["corr_change"], disagreement], float)


def fit_scaler(F: np.ndarray) -> dict:
    F = np.asarray(F, float)
    mu = np.nanmean(F, axis=0)
    sd = np.nanstd(F, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return {"mu": mu, "sd": sd, "low": np.nanmin(F, axis=0), "high": np.nanmax(F, axis=0)}


def transform(F: np.ndarray, scaler: dict) -> np.ndarray:
    return (np.asarray(F, float) - scaler["mu"]) / scaler["sd"]


def outside_range(f: np.ndarray, scaler: dict) -> bool:
    f = np.asarray(f, float)
    return bool(np.any(f < scaler["low"] - 1e-12) or np.any(f > scaler["high"] + 1e-12) or np.any(~np.isfinite(f)))
