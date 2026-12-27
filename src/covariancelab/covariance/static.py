"""Static covariance estimators and structured targets. Inputs are T x N daily returns."""
from __future__ import annotations

import numpy as np
from sklearn.covariance import ledoit_wolf


def sample_cov(X):
    return np.atleast_2d(np.cov(X, rowvar=False))


def corr_from_cov(S):
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R, d


def diagonal_cov(X):
    return np.diag(np.var(X, axis=0, ddof=1))


def constant_corr_target(S):
    """Average sample correlation with sample variances. PSD whenever the mean correlation >= -1/(N-1)."""
    R, d = corr_from_cov(S)
    n = len(d)
    rbar = max((R.sum() - n) / (n * (n - 1)), -1.0 / (n - 1)) if n > 1 else 0.0
    F = np.full((n, n), rbar)
    np.fill_diagonal(F, 1.0)
    return F * np.outer(d, d)


def lw_identity(X):
    """Ledoit-Wolf (2004, JMVA) shrinkage to a scaled identity, scikit-learn implementation."""
    S, lam = ledoit_wolf(X)
    T = len(X)
    return S * T / (T - 1), float(lam)


def lw_constant_corr_intensity(X):
    """Ledoit-Wolf (2004, JPM 'Honey') optimal intensity for the constant-correlation target."""
    n = X.shape[1]
    T = len(X) - 1                             # effective sample size after demeaning, as in the authors' code
    Y = X - X.mean(0)
    S = Y.T @ Y / T
    F = constant_corr_target(S)
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    rbar = (R.sum() - n) / (n * (n - 1))
    Y2 = Y**2
    pi_mat = Y2.T @ Y2 / T - S**2
    theta = (Y**3).T @ Y / T - np.diag(S)[:, None] * S      # theta[i, j] = AsyCov(s_ii, s_ij)
    off = ~np.eye(n, dtype=bool)
    rho = np.trace(pi_mat) + rbar * np.sum((np.outer(1 / d, d) * theta)[off])
    gamma = np.sum((F - S) ** 2)
    if gamma <= 0:
        return 0.0
    return float(np.clip((pi_mat.sum() - rho) / gamma / T, 0.0, 1.0))


def lw_constant_corr(X):
    lam = lw_constant_corr_intensity(X)
    S = sample_cov(X)
    return (1 - lam) * S + lam * constant_corr_target(S), lam


def nonlinear_shrinkage(X):
    """Analytical nonlinear shrinkage of Ledoit and Wolf (2020, Annals of Statistics 48(5)).

    Written from the published formulas; ``scripts/verify_shrinkage.py` compares it with an
    independent implementation.
    """
    T, p = X.shape
    n = T - 1
    lam, U = np.linalg.eigh(sample_cov(X))
    lam = np.maximum(lam[max(0, p - n):], 1e-300)
    m = len(lam)
    h = n ** (-1.0 / 3.0)
    H = h * lam[None, :]                       # local bandwidth of kernel j
    x = (lam[:, None] - lam[None, :]) / H
    s5 = np.sqrt(5.0)
    f = np.mean(np.maximum(1 - x**2 / 5, 0) * 3 / (4 * s5) / H, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hil = -3 * x / (10 * np.pi) + 3 / (4 * s5 * np.pi) * (1 - x**2 / 5) * np.log(np.abs((s5 - x) / (s5 + x)))
    edge = np.isclose(np.abs(x), s5)
    hil[edge] = (-3 * x / (10 * np.pi))[edge]
    Hf = np.mean(hil / H, axis=1)
    c = p / n
    if p <= n:
        d = lam / ((np.pi * c * lam * f) ** 2 + (1 - c - np.pi * c * lam * Hf) ** 2)
    else:
        Hf0 = (1 / np.pi) * (3 / (10 * h**2) + 3 / (4 * s5 * h) * (1 - 1 / (5 * h**2))
                             * np.log((1 + s5 * h) / (1 - s5 * h))) * np.mean(1 / lam)
        d0 = 1 / (np.pi * (p - n) / n * Hf0)
        d1 = lam / (np.pi**2 * lam**2 * (f**2 + Hf**2))
        d = np.concatenate([np.full(p - m, d0), d1])
    return (U * d) @ U.T
