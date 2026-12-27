"""Random-matrix cleaning and PCA factor structure, on the correlation matrix.

Marchenko-Pastur edges assume i.i.d. entries with finite fourth moments and N, T -> infinity at a
fixed ratio. At N=10 the bulk is a rough guide, and heavy tails or volatility clustering push noise
eigenvalues past the edge. Eigenvalues inside the bulk are averaged, not declared information-free.
"""
from __future__ import annotations

import numpy as np

from .static import corr_from_cov


def mp_edges(n: int, T: int, sigma2: float = 1.0) -> tuple[float, float]:
    """Support of the continuous part. For N > T there is also an atom of mass 1 - T/N at zero."""
    c = n / T
    return sigma2 * (1 - np.sqrt(c)) ** 2, sigma2 * (1 + np.sqrt(c)) ** 2


def mp_density(x, n: int, T: int, sigma2: float = 1.0):
    a, b = mp_edges(n, T, sigma2)
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    m = (x > a) & (x < b) & (x > 0)
    out[m] = np.sqrt((b - x[m]) * (x[m] - a)) / (2 * np.pi * sigma2 * n / T * x[m])
    return out


def mp_factor_count(eig: np.ndarray, T: int, iterate: bool = True) -> int:
    """Eigenvalues above the MP edge. The noise variance is re-estimated after removing factors."""
    n = len(eig)
    ev = np.sort(eig)[::-1]
    k = int(np.sum(ev > mp_edges(n, T)[1]))
    while iterate and k < n - 1:
        s2 = ev[k:].sum() / (n - k)
        k2 = max(k, int(np.sum(ev > mp_edges(n, T, s2)[1])))
        if k2 == k:
            break
        k = k2
    return min(k, max(1, n // 3))


def bai_ng_factor_count(eig: np.ndarray, T: int, kmax: int = 8) -> int:
    """Bai and Ng (2002) IC_p2 on standardised data; zero factors allowed."""
    n = len(eig)
    ev = np.sort(eig)[::-1]
    kmax = min(kmax, n // 3, T - 1)
    pen = (n + T) / (n * T) * np.log(min(n, T))
    ic = [np.log(max(ev[k:].sum() / n, 1e-12)) + k * pen for k in range(kmax + 1)]
    return int(np.argmin(ic))


def unit_diagonal(R):
    d = np.sqrt(np.diag(R))
    out = R / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def clip_correlation(R: np.ndarray, T: int, k: int | None = None) -> np.ndarray:
    """Replace the noise eigenvalues by their mean (trace preserved), then restore the unit diagonal."""
    w, U = np.linalg.eigh(R)
    n = len(w)
    k = mp_factor_count(w, T, iterate=False) if k is None else k
    w = np.maximum(w, 0.0).copy()
    w[: n - k] = max(w[: n - k].mean(), 1e-8)
    return unit_diagonal((U * w) @ U.T)


def rmt_clip_cov(S: np.ndarray, T: int) -> np.ndarray:
    R, d = corr_from_cov(S)
    return clip_correlation(R, T) * np.outer(d, d)


def factor_correlation(R: np.ndarray, k: int, T: int, eig=None, clean_residual: bool = False) -> np.ndarray:
    """PCA factor correlation: k components plus a diagonal (or MP-clipped) residual, unit diagonal."""
    w, U = np.linalg.eigh(R) if eig is None else eig
    if k == 0:
        return np.eye(len(w))
    C = (U[:, -k:] * w[-k:]) @ U[:, -k:].T
    psi = np.maximum(1.0 - np.diag(C), 1e-4)
    if not clean_residual:
        F = C + np.diag(psi)
    else:
        E = R - C
        s = np.sqrt(psi)
        F = C + clip_correlation(unit_diagonal(E / np.outer(s, s) + 1e-10 * np.eye(len(w))), T) * np.outer(s, s)
    return unit_diagonal(F)
