"""Observable instability measures. These are not structural-break tests with classical p-values."""
from __future__ import annotations

import numpy as np

from ..covariance.static import corr_from_cov, sample_cov


def recent_change(returns: np.ndarray, short: int = 21) -> dict:
    X = np.asarray(returns, float)
    if len(X) < 2 * short:
        return {"vol_change": float("nan"), "corr_change": float("nan"), "reliable": False}
    early, late = X[-2 * short:-short], X[-short:]
    v0 = float(np.mean(np.var(early, axis=0, ddof=1)))
    v1 = float(np.mean(np.var(late, axis=0, ddof=1)))
    r0, _ = corr_from_cov(sample_cov(early))
    r1, _ = corr_from_cov(sample_cov(late))
    n = r0.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return {
        "vol_change": float(v1 / v0 - 1.0) if v0 > 0 else float("nan"),
        "corr_change": float(np.mean(np.abs(r1[mask] - r0[mask]))) if n > 1 else 0.0,
        "reliable": True,
    }
