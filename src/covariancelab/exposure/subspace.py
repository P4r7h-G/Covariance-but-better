"""Sensitivity SVD and reconstruction. Retained mass is not a pricing guarantee."""
from __future__ import annotations

import numpy as np


def spectrum(G: np.ndarray) -> dict:
    G = np.asarray(G, float)
    if G.size == 0:
        return {"singular_values": np.array([]), "effective_rank": float("nan"), "k90": 0, "k95": 0, "k99": 0}
    _, s, vt = np.linalg.svd(G, full_matrices=False)
    mass = s**2
    total = float(mass.sum())
    share = np.cumsum(mass) / total if total > 0 else np.zeros_like(mass)
    def k(p):
        return int(np.searchsorted(share, p) + 1) if total > 0 else 0
    eff = float(total**2 / np.sum(mass**2)) if total > 0 else float("nan")
    return {"singular_values": s, "right_vectors": vt, "effective_rank": eff, "k90": k(0.90), "k95": k(0.95), "k99": k(0.99)}


def reconstruct(G: np.ndarray, k: int) -> np.ndarray:
    U, s, vt = np.linalg.svd(np.asarray(G, float), full_matrices=False)
    k = max(0, min(k, len(s)))
    return (U[:, :k] * s[:k]) @ vt[:k]
