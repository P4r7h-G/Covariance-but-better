r"""Closed-form results behind Phase II. Derivations are in reports/phase2/theory.md.

Notation: s1, s2 volatilities, rho correlation, v = s1^2 + s2^2 - 2 rho s1 s2 the variance of the log price
ratio, w = v * tau total variance, x = log(F1/F2) log-moneyness.
"""
from __future__ import annotations

import numpy as np

from ..derivatives.analytic import black_forward, norm_pdf


def spread_variance(s1, s2, rho):
    """v = s1^2 + s2^2 - 2 rho s1 s2, written so that it stays accurate as rho -> 1."""
    return (s1 - s2) ** 2 + 2.0 * s1 * s2 * (1.0 - rho)


def dlogv_drho(s1, s2, rho):
    """d log v / d rho = -2 s1 s2 / v. For s1 = s2 this is -1/(1 - rho)."""
    return -2.0 * s1 * s2 / spread_variance(s1, s2, rho)


def shrinkage_relative_error(s1, s2, rho, rho_bar, lam):
    """(v_shrunk - v)/v when only the correlation moves: rho -> (1-lam) rho + lam rho_bar."""
    return -lam * (rho_bar - rho) * -dlogv_drho(s1, s2, rho)


def shrinkage_relative_error_bound(s1, s2, rho_bar, lam):
    """Limit of the relative error as rho -> 1. Finite unless s1 = s2."""
    gap = (s1 - s2) ** 2
    return np.inf if gap == 0 else 2.0 * lam * (1.0 - rho_bar) * s1 * s2 / gap


def sample_relative_variance(T: int) -> float:
    """Var(v_hat)/v^2 for the sample variance of T iid Gaussian returns, mean estimated. No rho in it."""
    return 2.0 / (T - 1)


def heavy_tail_relative_variance(T: int, kurtosis: float = 3.0) -> float:
    """Asymptotic Var(v_hat)/v^2 = (kurtosis - 1)/T for iid returns with finite fourth moment (3 = Gaussian)."""
    return (kurtosis - 1.0) / T


def known_vol_crlb_ratio(rho):
    """Ratio of the bivariate Gaussian Cramér-Rao bound for v when s1, s2 are KNOWN to the direct 2/T bound.

    Equals (1 + rho)^2 / (2 (1 + rho^2)), which tends to 1 as rho -> 1: knowing marginal volatilities gives
    almost zero extra Fisher information about the spread variance of a near-duplicate pair.
    """
    r = np.asarray(rho, float)
    return (1.0 + r) ** 2 / (2.0 * (1.0 + r**2))


def ewma_relative_variance(lam: float, T: int) -> float:
    """2 sum w_t^2 for normalised EWMA weights; tends to 2(1-lam)/(1+lam)."""
    w = lam ** np.arange(T)
    return float(2.0 * np.sum((w / w.sum()) ** 2))


def first_order_vs_exact_atm_error(s, rho, rho_bar, lam, tau):
    """Compare naive first-order Taylor relative price error (0.5 * dv/v) against exact ATM Margrabe relative error.

    Near rho -> 1, dv/v = lam (rho - rho_bar) / (1 - rho) is not small, so first-order Taylor severely overstates
    even the square-root price error sqrt(1 + dv/v) - 1.
    """
    from ..derivatives.analytic import margrabe
    v = spread_variance(s, s, rho)
    dv = 2.0 * lam * (np.asarray(rho, float) - rho_bar) * s * s
    rel_v = dv / v
    taylor_rel = 0.5 * rel_v
    sqrt_rel = np.sqrt(1.0 + rel_v) - 1.0
    exact_rel = margrabe(100.0, 100.0, v + dv, tau) / margrabe(100.0, 100.0, v, tau) - 1.0
    return rel_v, taylor_rel, sqrt_rel, exact_rel


def price_derivatives(F1, F2, v, tau):
    """Price and its first two derivatives in v. C'' < 0 exactly when d1 d2 < 1."""
    w = np.asarray(v, float) * tau
    c, _, _, dw = black_forward(F1, F2, w)
    s = np.sqrt(w)
    d1 = np.log(np.asarray(F1, float) / F2) / s + 0.5 * s
    return c, dw * tau, dw * tau**2 * (d1 * (d1 - s) - 1.0) / (2.0 * w)


def delta_method_moments(F1, F2, v, tau, bias_v, var_v):
    """Second-order price bias and first-order price variance from the moments of the variance error."""
    _, c1, c2 = price_derivatives(F1, F2, v, tau)
    return c1 * bias_v + 0.5 * c2 * (var_v + bias_v**2), c1**2 * var_v


def atm_shrinkage_price_error(S, s, rho, rho_bar, lam, tau):
    """At the money, equal vols: S/sqrt(2 pi) (sqrt((v + D) tau) - sqrt(v tau)), D = 2 lam (rho - rho_bar) s^2.

    Bounded by S sqrt(D tau / (2 pi)) as rho -> 1, although the relative error diverges.
    """
    v, d = 2 * s * s * (1 - rho), 2 * lam * (rho - rho_bar) * s * s
    return S * (np.sqrt((v + d) * tau) - np.sqrt(v * tau)) / np.sqrt(2 * np.pi)


def optimal_scalar_shrinkage(V, B2):
    """Fixed target with known bias^2 B2: (intensity, MSE relative to the unshrunk estimator)."""
    return V / (V + B2), B2 / (V + B2)


# int_0^1 u sqrt(1-u) (1+u)^(-3/2) du, from E[phi(d)^2 d^2] along an at-the-money path. Exactly pi - 3.
MISHEDGE = np.pi - 3.0


def discrete_hedge_variance(S, v, tau, n):
    """P&L variance of an at-the-money option hedged n times with the TRUE variance: S^2 v tau / (8 n)."""
    return S**2 * v * tau / (8.0 * n)


def mishedge_variance(S, v, tau, log_error):
    """Extra P&L variance from hedging with variance v exp(e): S^2 v tau e^2 I / (8 pi), to second order in e."""
    return S**2 * v * tau * log_error**2 * MISHEDGE / (8.0 * np.pi)


def hedge_rmse_inflation(log_error, n):
    """sqrt(1 + n e^2 I / pi): hedging RMSE relative to hedging with the true variance. Free of rho, v, tau."""
    return np.sqrt(1.0 + n * np.square(log_error) * MISHEDGE / np.pi)


def atm_delta_error(d, log_error):
    """First-order delta error, -phi(d) d e / 2, for small total variance (d1 ~ d2 ~ d)."""
    return -0.5 * norm_pdf(d) * d * log_error
