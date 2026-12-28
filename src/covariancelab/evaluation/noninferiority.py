"""Non-inferiority on a paired relative difference. Insignificance is not equivalence."""
from __future__ import annotations

import numpy as np


def noninferior(relative_diff: np.ndarray, margin: float, draws: int = 2000, seed: int = 1) -> dict:
    x = np.asarray(relative_diff, float)
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(draws)])
    hi = float(np.quantile(boots, 0.95))
    return {"mean": float(x.mean()), "upper_95": hi, "margin": margin, "noninferior": bool(hi <= margin), "n": int(len(x))}
