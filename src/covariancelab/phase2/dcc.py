"""Permutation-invariant composite-likelihood DCC(1,1)-GARCH(1,1) for Phase II.

Addresses Phase II audit item m3: version 1's ``dynamic.dcc_garch_cov`` sums the composite
Gaussian likelihood over contiguous asset pairs (i, i+1), so its correlation forecast depends on
column ordering. Phase II keeps version 1 unchanged for reproducibility and uses this all-pairs
composite likelihood over all N*(N-1)/2 unordered pairs (i < j), which is mathematically invariant
to any permutation of asset columns. Columns are canonically ordered before summing the all-pairs
likelihood so even floating-point summation order is strictly invariant to input column order.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ..covariance.dynamic import garch_fit, horizon_weight
from ..covariance.static import corr_from_cov


@njit(cache=True)
def _dcc_nll_all_pairs(Zt: np.ndarray, Qbar: np.ndarray, a: float, b: float) -> float:
    """Composite Gaussian negative log-likelihood summed over all unordered pairs 0 <= i < j < N."""
    n, T = Zt.shape
    n_pairs = n * (n - 1) // 2
    if n_pairs == 0:
        return 0.0
    if a == 0.0:
        # When a == 0, Q_t = Qbar for every t (since Q_0 = Qbar and Qbar_ii = 1).
        out = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                r = Qbar[i, j]
                if r > 0.9999:
                    r = 0.9999
                elif r < -0.9999:
                    r = -0.9999
                d = 1.0 - r * r
                out += T * (np.log(d) + (2.0 - 2.0 * r * Qbar[i, j]) / d)
        return out / n_pairs

    c = 1.0 - a - b
    inv_sq = np.empty((n, T), dtype=np.float64)
    for i in range(n):
        qii = 1.0
        for t in range(T):
            inv_sq[i, t] = 1.0 / np.sqrt(qii)
            z = Zt[i, t]
            qii = c + a * z * z + b * qii

    out = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            qb = Qbar[i, j]
            c_qb = c * qb
            q12 = qb
            pair_nll = 0.0
            for t in range(T):
                r = q12 * inv_sq[i, t] * inv_sq[j, t]
                if r > 0.9999:
                    r = 0.9999
                elif r < -0.9999:
                    r = -0.9999
                d = 1.0 - r * r
                z1 = Zt[i, t]
                z2 = Zt[j, t]
                pair_nll += np.log(d) + (z1 * z1 + z2 * z2 - 2.0 * r * z1 * z2) / d
                q12 = c_qb + a * z1 * z2 + b * q12
            out += pair_nll
    return out / n_pairs


@njit(cache=True)
def _fit_dcc_all_pairs(Zt: np.ndarray, Qbar: np.ndarray):
    # Evaluate a == 0 once (likelihood is flat in b when a == 0)
    v0 = _dcc_nll_all_pairs(Zt, Qbar, 0.0, 0.5)
    best = (v0, 0.0, 0.5)
    da, dp = 0.08, 0.249
    a0, p0 = 0.08, 0.75
    for it in range(5):
        if it > 0:
            a0, p0 = best[1], best[2]
        rad = 2 if it == 0 else 1
        for i in range(-rad, rad + 1):
            a = min(max(a0 + da * i / rad, 0.0), 0.25)
            if a == 0.0:
                continue
            for j in range(-rad, rad + 1):
                if it > 0 and i == 0 and j == 0:
                    continue
                p = min(max(p0 + dp * j / rad, a), 0.999)
                v = _dcc_nll_all_pairs(Zt, Qbar, a, p - a)
                if v < best[0]:
                    best = (v, a, p)
        da *= 0.4
        dp *= 0.4
    return best


def _canonical_order(Z: np.ndarray) -> np.ndarray:
    """Data-dependent canonical column order so floating-point summation is bitwise permutation-invariant."""
    # Sort columns by their sample observations (lexsort on transposed columns); ties are identical series.
    keys = [Z[t] for t in range(min(len(Z), 8) - 1, -1, -1)]
    return np.lexsort(keys)


def dcc_garch_cov_invariant(X: np.ndarray, H: int) -> tuple[np.ndarray, dict]:
    """Permutation-invariant average H-day covariance forecast from all-pairs composite DCC(1,1)-GARCH(1,1)."""
    X = np.asarray(X, dtype=np.float64)
    T, n = X.shape
    Z = np.empty_like(X)
    v = np.empty(n, dtype=np.float64)
    for i in range(n):
        g = garch_fit(X[:, i])
        Z[:, i] = X[:, i] / np.sqrt(g["sigma2"][:-1])
        v[i] = g["vbar"] + (g["sigma2"][-1] - g["vbar"]) * horizon_weight(g["alpha"] + g["beta"], H)
    Z /= np.sqrt(np.mean(Z**2, axis=0))

    # Canonically order columns for all-pairs likelihood estimation so (a, b) is bitwise permutation-invariant
    order = _canonical_order(Z)
    Zc = Z[:, order]
    Zt_c = np.ascontiguousarray(Zc.T)
    Qbar_c = np.ascontiguousarray(Zc.T @ Zc / T)
    _, a, p = _fit_dcc_all_pairs(Zt_c, Qbar_c)
    b = p - a

    Qbar = Z.T @ Z / T
    w = a * b ** np.arange(T - 1, -1, -1)
    scale = (1.0 - a - b) * (1.0 - b**T) / (1.0 - b) + b**T if abs(1.0 - b) > 1e-12 else 1.0
    Q = scale * Qbar + (Z * w[:, None]).T @ Z
    R1, _ = corr_from_cov(Q)
    Rbar, _ = corr_from_cov(Qbar)
    m = horizon_weight(p, H)
    R = m * R1 + (1.0 - m) * Rbar
    s = np.sqrt(v)
    return R * np.outer(s, s), {"a": float(a), "b": float(b), "composite_pairs": int(n * (n - 1) // 2)}
