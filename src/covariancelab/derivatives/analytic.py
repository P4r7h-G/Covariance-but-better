"""Closed-form and one-dimensional-quadrature European option formulas.

All variances are annualised. Functions broadcast over NumPy arrays where stated.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT2PI = np.sqrt(2.0 * np.pi)
_NODES, _W = np.polynomial.legendre.leggauss(160)
_Z = 8.5 * _NODES
_WZ = 8.5 * _W * np.exp(-0.5 * _Z**2) / _SQRT2PI  # weights for E[f(Z)], Z ~ N(0,1)


def norm_pdf(x):
    return np.exp(-0.5 * np.square(x)) / _SQRT2PI


def black_forward(F, K, total_var):
    """Undiscounted Black call E[(F e^{X} - K)^+] with Var(X)=total_var.

    Returns (value, N(d1), N(d2), dvalue/dtotal_var). Zero variance gives intrinsic value.
    """
    F, K, w = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(total_var, float))
    s = np.sqrt(np.maximum(w, 1e-300))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
    d1 = np.nan_to_num(d1, nan=0.0, posinf=40.0, neginf=-40.0)
    d1 = np.clip(d1, -40, 40)
    d2 = d1 - s
    n1, n2 = ndtr(d1), ndtr(d2)
    return F * n1 - K * n2, n1, n2, F * norm_pdf(d1) / (2.0 * s)


def bs_call(S, K, var, T, r, q=0.0):
    """Black-Scholes-Merton call."""
    F = S * np.exp((r - q) * T)
    return np.exp(-r * T) * black_forward(F, K, var * T)[0]


def bs_put(S, K, var, T, r, q=0.0):
    F = S * np.exp((r - q) * T)
    v = black_forward(F, K, var * T)[0]
    return np.exp(-r * T) * (v - F + K)


def bs_delta(S, K, var, T, r, q=0.0):
    F = S * np.exp((r - q) * T)
    return np.exp(-q * T) * black_forward(F, K, var * T)[1]


def bs_dvar(S, K, var, T, r, q=0.0):
    """Derivative of the call price with respect to annualised variance."""
    F = S * np.exp((r - q) * T)
    return np.exp(-r * T) * T * black_forward(F, K, var * T)[3]


def exchange_variance(v1, v2, c12):
    """Variance of the difference of the two log returns."""
    return v1 + v2 - 2.0 * c12


def margrabe(S1, S2, var, T, q1=0.0, q2=0.0):
    """Margrabe option to receive S1 and deliver S2; ``var`` is Var(r1-r2) annualised."""
    return black_forward(S1 * np.exp(-q1 * T), S2 * np.exp(-q2 * T), var * T)[0]


def margrabe_deltas(S1, S2, var, T, q1=0.0, q2=0.0):
    _, n1, n2, _ = black_forward(S1 * np.exp(-q1 * T), S2 * np.exp(-q2 * T), var * T)
    return np.exp(-q1 * T) * n1, -np.exp(-q2 * T) * n2


def margrabe_dvar(S1, S2, var, T, q1=0.0, q2=0.0):
    return T * black_forward(S1 * np.exp(-q1 * T), S2 * np.exp(-q2 * T), var * T)[3]


def spread_call(S1, S2, K, v1, v2, c12, T, r, q1=0.0, q2=0.0, with_delta=False):
    """(S1-S2-K)^+ for K >= 0, conditioning on S2 and integrating Black prices over it.

    Inputs broadcast. Exact up to one-dimensional Gauss-Legendre error.
    """
    if np.any(np.asarray(K) < 0):
        raise ValueError("spread_call requires K >= 0; swap the legs for negative strikes")
    arrs = np.broadcast_arrays(*(np.asarray(a, float)[..., None] for a in (S1, S2, K, v1, v2, c12, T)))
    S1, S2, K, v1, v2, c12, T = arrs
    s2 = np.sqrt(np.maximum(v2 * T, 1e-300))
    beta = c12 * T / s2                      # loading of log S1 on the S2 shock
    cond = np.maximum(v1 * T - beta**2, 1e-14)
    F1 = S1 * np.exp((r - q1) * T + beta * _Z - 0.5 * beta**2)
    X2 = S2 * np.exp((r - q2) * T + s2 * _Z - 0.5 * s2**2)
    val, n1, n2, _ = black_forward(F1, X2 + K, cond)
    disc = np.exp(-r * T[..., 0])
    p = disc * (val * _WZ).sum(-1)
    if not with_delta:
        return p
    d1 = disc * (F1 * n1 * _WZ).sum(-1) / S1[..., 0]
    d2 = -disc * (X2 * n2 * _WZ).sum(-1) / S2[..., 0]
    return p, d1, d2


def bvn_cdf(a, b, rho):
    """P(X<=a, Y<=b) for standard bivariate normals (scalar), by quadrature over X."""
    a = min(float(a), 8.5)
    if a <= -8.5:
        return 0.0
    mid, half = 0.5 * (a - 8.5), 0.5 * (a + 8.5)
    x = mid + half * _NODES
    s = np.sqrt(max(1.0 - rho * rho, 1e-12))
    return float(np.sum(half * _W * norm_pdf(x) * ndtr((b - rho * x) / s)))


def stulz_min_call(S1, S2, K, v1, v2, c12, T, r, q1=0.0, q2=0.0):
    """Stulz (1982) European call on the minimum of two assets (scalar inputs)."""
    s1, s2 = np.sqrt(v1), np.sqrt(v2)
    rho = c12 / (s1 * s2)
    s = np.sqrt(max(v1 + v2 - 2 * c12, 1e-12))
    rt = np.sqrt(T)
    d = (np.log(S1 / S2) + (q2 - q1 + 0.5 * s * s) * T) / (s * rt)
    y1 = (np.log(S1 / K) + (r - q1 + 0.5 * v1) * T) / (s1 * rt)
    y2 = (np.log(S2 / K) + (r - q2 + 0.5 * v2) * T) / (s2 * rt)
    r1, r2 = (rho * s2 - s1) / s, (rho * s1 - s2) / s
    return (S1 * np.exp(-q1 * T) * bvn_cdf(y1, -d, r1)
            + S2 * np.exp(-q2 * T) * bvn_cdf(y2, d - s * rt, r2)
            - K * np.exp(-r * T) * bvn_cdf(y1 - s1 * rt, y2 - s2 * rt, rho))


def levy_moments(F, w, cov, T):
    """First two moments of sum_i w_i S_i(T) under correlated GBM."""
    a = np.asarray(w) * np.asarray(F)
    E = np.exp(np.asarray(cov) * T)
    return a.sum(-1), a, E


def levy_basket_call(S, w, K, cov, T, r, q=0.0):
    """Moment-matched lognormal ('Levy') basket call. APPROXIMATE: not the exact GBM price."""
    F = np.asarray(S) * np.exp((r - np.asarray(q)) * T)
    m1, a, E = levy_moments(F, w, cov, T)
    v = np.log(a @ E @ a / m1**2)
    return float(np.exp(-r * T) * black_forward(m1, K, v)[0])


def levy_basket_delta(S, w, K, cov, T, r, q=0.0):
    S = np.asarray(S, float)
    g = np.exp((r - np.asarray(q)) * T)
    F = S * g
    m1, a, E = levy_moments(F, w, cov, T)
    Ea = E @ a
    m2 = a @ Ea
    val, n1, n2, dv = black_forward(m1, K, np.log(m2 / m1**2))
    dF = np.asarray(w) * g
    # value depends on S through m1 and through the matched variance
    return np.exp(-r * T) * (n1 * dF + dv * (2 * dF * Ea / m2 - 2 * dF / m1))


def levy_basket_dcov(S, w, K, cov, T, r, q=0.0):
    """Matrix G with dP = sum_ij G_ij dCov_ij for the moment-matched basket price."""
    F = np.asarray(S) * np.exp((r - np.asarray(q)) * T)
    m1, a, E = levy_moments(F, w, cov, T)
    M = np.outer(a, a) * E
    m2 = M.sum()
    dv = black_forward(m1, K, np.log(m2 / m1**2))[3]
    return np.exp(-r * T) * dv * T * M / m2
