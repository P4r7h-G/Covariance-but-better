"""Book sensitivity matrix. Net and gross exposures are kept separate."""
from __future__ import annotations

import numpy as np

from ..derivatives.contracts import Contract, Market
from ..sensitivities import price_sensitivity, to_vech


def book_sensitivity(contracts: list[Contract], quantities: np.ndarray, market: Market, cov: np.ndarray) -> dict:
    rows = []
    for c in contracts:
        g = np.zeros((cov.shape[0], cov.shape[0]))
        s = price_sensitivity(c, market, cov)
        idx = np.ix_(s.idx, s.idx)
        g[idx] = s.G
        rows.append(to_vech(g))
    G = np.vstack(rows) if rows else np.zeros((0, cov.shape[0] * (cov.shape[0] + 1) // 2))
    q = np.asarray(quantities, float)
    return {"G": G, "net": q @ G if len(q) else np.zeros(G.shape[1]), "gross": np.abs(q) @ np.abs(G) if len(q) else np.zeros(G.shape[1])}
