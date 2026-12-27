"""EWMA, GARCH(1,1) and DCC-GARCH covariance forecasts averaged over a horizon.

DCC here uses variance targeting, correlation targeting and the composite (contiguous-pair)
likelihood of Pakel, Shephard, Sheppard and Engle (2021), so it scales to N=100. It is a DCC(1,1)
estimated by a targeted, two-step procedure, not joint full-likelihood DCC.

Likelihood recursions use Numba; the measured speed-up over NumPy/Python is in
results/metadata/profiling.json.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .static import corr_from_cov


def ewma_cov(X: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics-style EWMA of zero-mean returns with weights normalised to sum to one."""
    T = len(X)
    w = lam ** np.arange(T - 1, -1, -1)
    w /= w.sum()
    return (X * w[:, None]).T @ X


@njit(cache=True)
def _garch_nll(x2, vbar, a, b):
    s = vbar
    out = 0.0
    c = vbar * (1 - a - b)
    for t in range(x2.shape[0]):
        out += np.log(s) + x2[t] / s
        s = c + a * x2[t] + b * s
    return out, s


@njit(cache=True)
def _fit_garch(x2, vbar):
    """Coarse-to-fine grid QML over (alpha, persistence)."""
    best = (1e300, 0.05, 0.95)
    ac, pc, da, dp = 0.15, 0.80, 0.15, 0.1995
    for _ in range(5):
        a0, p0 = (ac, pc) if best[0] == 1e300 else (best[1], best[2])
        for i in range(-3, 4):
            a = min(max(a0 + da * i / 3, 0.0), 0.35)
            for j in range(-3, 4):
                p = min(max(p0 + dp * j / 3, a), 0.9995)
                v, _s = _garch_nll(x2, vbar, a, p - a)
                if v < best[0]:
                    best = (v, a, p)
        da *= 0.4
        dp *= 0.4
    return best


@njit(cache=True)
def _garch_filter(x2, vbar, a, b):
    T = x2.shape[0]
    s = np.empty(T + 1)
    s[0] = vbar
    c = vbar * (1 - a - b)
    for t in range(T):
        s[t + 1] = c + a * x2[t] + b * s[t]
    return s


def horizon_weight(p: float, H: int) -> float:
    """Average of p^0..p^(H-1)."""
    return 1.0 if abs(1 - p) < 1e-9 else float((1 - p**H) / (H * (1 - p)))


def garch_fit(x: np.ndarray) -> dict:
    x = np.ascontiguousarray(np.asarray(x, float))
    vbar = max(float(np.mean(x**2)), 1e-14)
    y2 = x**2 / vbar                            # scale-free likelihood
    nll, a, p = _fit_garch(y2, 1.0)
    s = _garch_filter(y2, 1.0, a, p - a) * vbar
    return {"alpha": a, "beta": p - a, "vbar": vbar, "sigma2": s, "nll": nll}


def garch_average_variance(x: np.ndarray, H: int) -> float:
    """Mean of the 1..H step GARCH variance forecasts."""
    g = garch_fit(x)
    p = g["alpha"] + g["beta"]
    return float(g["vbar"] + (g["sigma2"][-1] - g["vbar"]) * horizon_weight(p, H))


@njit(cache=True)
def _dcc_nll(Z, Q0, a, b):
    """Composite Gaussian likelihood over contiguous pairs."""
    T, n = Z.shape
    out = 0.0
    c = 1 - a - b
    for i in range(n - 1):
        q11, q22, q12, qb = 1.0, 1.0, Q0[i], Q0[i]
        for t in range(T):
            r = q12 / np.sqrt(q11 * q22)
            r = min(max(r, -0.9999), 0.9999)
            z1, z2 = Z[t, i], Z[t, i + 1]
            d = 1 - r * r
            out += np.log(d) + (z1 * z1 + z2 * z2 - 2 * r * z1 * z2) / d
            q11 = c + a * z1 * z1 + b * q11
            q22 = c + a * z2 * z2 + b * q22
            q12 = c * qb + a * z1 * z2 + b * q12
    return out


@njit(cache=True)
def _fit_dcc(Z, Q0):
    best = (1e300, 0.02, 0.95)
    da, dp = 0.08, 0.249
    a0, p0 = 0.08, 0.75
    for it in range(5):
        if it > 0:
            a0, p0 = best[1], best[2]
        for i in range(-2, 3):
            a = min(max(a0 + da * i / 2, 0.0), 0.25)
            for j in range(-2, 3):
                p = min(max(p0 + dp * j / 2, a), 0.999)
                v = _dcc_nll(Z, Q0, a, p - a)
                if v < best[0]:
                    best = (v, a, p)
        da *= 0.4
        dp *= 0.4
    return best


def dcc_garch_cov(X: np.ndarray, H: int) -> tuple[np.ndarray, dict]:
    """Average covariance forecast over H days from a DCC(1,1)-GARCH(1,1) model."""
    T, n = X.shape
    Z = np.empty_like(X)
    v = np.empty(n)
    for i in range(n):
        g = garch_fit(X[:, i])
        Z[:, i] = X[:, i] / np.sqrt(g["sigma2"][:-1])
        v[i] = g["vbar"] + (g["sigma2"][-1] - g["vbar"]) * horizon_weight(g["alpha"] + g["beta"], H)
    Z /= np.sqrt(np.mean(Z**2, axis=0))
    Qbar = Z.T @ Z / T
    _, a, p = _fit_dcc(np.ascontiguousarray(Z), np.ascontiguousarray(np.diag(Qbar, 1)))
    b = p - a
    # unrolled recursion Q_{T+1} = (1 - a - b) sum b^k Qbar + a sum b^k z z' + b^T Qbar
    w = a * b ** np.arange(T - 1, -1, -1)
    scale = (1 - a - b) * (1 - b**T) / (1 - b) + b**T
    Q = scale * Qbar + (Z * w[:, None]).T @ Z
    R1, _ = corr_from_cov(Q)
    Rbar, _ = corr_from_cov(Qbar)
    m = horizon_weight(p, H)                   # Engle-Sheppard correlation-forecast approximation
    R = m * R1 + (1 - m) * Rbar
    s = np.sqrt(v)
    return R * np.outer(s, s), {"a": a, "b": b}
