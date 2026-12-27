"""Correlated Monte Carlo pricing with common random numbers.

The same matrix of standard normals is reused for every covariance estimate being compared,
so differences between estimators are not driven by simulation noise. Reference prices use an
independent, larger draw and always carry a standard error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .analytic import black_forward
from .contracts import Contract, Market, payoff


@dataclass(frozen=True)
class MCResult:
    price: float
    stderr: float
    n: int


def sobol_normals(n: int, dim: int, seed: int) -> np.ndarray:
    """Scrambled Sobol points mapped to N(0,1). ``n`` must be a power of two."""
    u = qmc.Sobol(dim, scramble=True, seed=np.random.default_rng(seed)).random(n)
    return ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def psd_sqrt(cov: np.ndarray) -> np.ndarray:
    """L with L L' = cov. Cholesky, falling back to an eigen root for singular matrices."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(cov)
        return U * np.sqrt(np.maximum(w, 0.0))


def terminal_prices(mkt: Market, cov: np.ndarray, T: float, Z: np.ndarray, with_log: bool = False):
    """Terminal prices; optionally also log(S_T / forward), which the control variate reuses."""
    L = psd_sqrt(np.asarray(cov) * T)
    X = Z @ L.T - 0.5 * np.diag(cov) * T
    ST = mkt.forward(T) * np.exp(X)
    return (ST, X) if with_log else ST


def _geometric_control(c: Contract, mkt: Market, cov: np.ndarray, logrel: np.ndarray):
    """Geometric-basket control variate and its exact discounted mean."""
    T = c.maturity
    F = mkt.forward(T)[c.idx]
    a = np.asarray(c.weights) * F
    m, om = a.sum(), a / a.sum()
    V = c.sub(cov)
    X = logrel[:, c.idx] @ om
    var = float(om @ V @ om) * T
    mean = -0.5 * float(om @ np.diag(V)) * T
    disc = np.exp(-mkt.r * T)
    cv = disc * np.maximum(m * np.exp(X) - c.strike, 0.0)
    exact = disc * float(black_forward(m * np.exp(mean + 0.5 * var), c.strike, var)[0])
    return cv, exact


def mc_price(c: Contract, mkt: Market, cov: np.ndarray, Z: np.ndarray, paths: tuple | None = None,
             control_variate: bool = True) -> MCResult:
    """Monte Carlo price. The standard error treats draws as i.i.d., so it is conservative for Sobol."""
    ST, logrel = paths if paths is not None else terminal_prices(mkt, cov, c.maturity, Z, with_log=True)
    y = np.exp(-mkt.r * c.maturity) * payoff(c, ST)
    if c.kind == "basket" and control_variate:
        cv, exact = _geometric_control(c, mkt, cov, logrel)
        vc = cv.var()
        b = float(np.cov(y, cv, bias=True)[0, 1] / vc) if vc > 0 else 0.0
        y = y - b * (cv - exact)
    return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y))), len(y))


def mc_delta(c: Contract, mkt: Market, cov: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Pathwise deltas for calls, exchange, spread and basket contracts."""
    ST = terminal_prices(mkt, cov, c.maturity, Z)
    X = ST[:, c.idx]
    live = payoff(c, ST) > 0
    w = {"call": np.ones(1), "exchange": np.array([1.0, -1.0]), "spread": np.array([1.0, -1.0])}.get(c.kind)
    if c.kind == "basket":
        w = np.asarray(c.weights)
    if w is None:
        raise ValueError("pathwise delta not implemented for worst-of")
    return np.exp(-mkt.r * c.maturity) * (live[:, None] * X * w).mean(0) / np.asarray(mkt.spot)[c.idx]
