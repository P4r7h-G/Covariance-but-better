"""Return simulators with known, valid conditional covariance paths.

``SimulatedMarket.true_cov`` and ``average_cov`` exist for evaluation and for explicitly labelled
oracle comparisons only. Estimators are always called with the ``returns`` array alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import TRADING_DAYS

REGIMES = (
    "independent",
    "constant_corr",
    "sector_block",
    "factor",
    "high_corr_pairs",
    "student_t",
    "tv_factor_vol",
    "corr_switch",
    "shock",
)
DYNAMIC_REGIMES = ("tv_factor_vol", "corr_switch", "shock")


@dataclass
class SimulatedMarket:
    """Daily returns plus the hidden covariance path in factor form.

    cov_t = B diag(fv_t) B' + diag(D)      (tv_factor_vol, and constant factor regimes)
    cov_t = states[state_t]                (all other regimes)
    """

    regime: str
    returns: np.ndarray
    states: np.ndarray | None = None
    state: np.ndarray | None = None
    B: np.ndarray | None = None
    fv: np.ndarray | None = None
    D: np.ndarray | None = None

    def true_cov(self, t: int) -> np.ndarray:
        """ORACLE: daily conditional covariance of returns[t]."""
        if self.states is not None:
            return self.states[self.state[t]]
        return (self.B * self.fv[t]) @ self.B.T + np.diag(self.D)

    def average_cov(self, t0: int, t1: int) -> np.ndarray:
        """ORACLE: average daily conditional covariance over returns[t0:t1]."""
        if self.states is not None:
            w = np.bincount(self.state[t0:t1], minlength=len(self.states)) / (t1 - t0)
            return np.tensordot(w, self.states, axes=1)
        return (self.B * self.fv[t0:t1].mean(0)) @ self.B.T + np.diag(self.D)

    def variances(self, t0: int, t1: int) -> np.ndarray:
        """ORACLE: per-asset daily conditional variances, shape (t1-t0, N)."""
        if self.states is not None:
            return np.diagonal(self.states, axis1=1, axis2=2)[self.state[t0:t1]]
        return self.fv[t0:t1] @ (self.B**2).T + self.D


def _vols(rng, n):
    """Heterogeneous daily volatilities, roughly 15%-50% annualised."""
    return np.clip(np.exp(rng.normal(np.log(0.27), 0.28, n)), 0.12, 0.6) / np.sqrt(TRADING_DAYS)


def _equicorr(n, rho):
    R = np.full((n, n), float(rho))
    np.fill_diagonal(R, 1.0)
    return R


def _block_corr(n, within, across, size):
    g = np.arange(n) // size
    R = np.where(g[:, None] == g[None, :], within, across).astype(float)
    np.fill_diagonal(R, 1.0)
    return R


def _factor_loadings(rng, n, k=3):
    """Correlation-scale loadings: a market factor plus weaker style factors."""
    B = np.column_stack([rng.uniform(0.35, 0.75, n)] + [rng.normal(0, 0.25, n) for _ in range(k - 1)])
    s = np.sqrt((B**2).sum(1))
    return B * np.minimum(1.0, 0.9 / s)[:, None]


def _assert_valid(cov):
    if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov)[0] < -1e-12:
        raise ValueError("simulated covariance is not PSD")


def simulate(regime: str, n: int, T: int, H: int, rng: np.random.Generator) -> SimulatedMarket:
    """Simulate T history days followed by H future days."""
    total = T + H
    vol = _vols(rng, n)
    DD = np.outer(vol, vol)

    if regime == "tv_factor_vol":
        L = _factor_loadings(rng, n)
        phi, sd = 0.98, 0.55  # persistence and stationary sd of factor log variance
        h = np.empty((total, 3))
        h[0] = rng.normal(0, sd, 3)
        eta = rng.normal(0, sd * np.sqrt(1 - phi**2), (total, 3))
        for t in range(1, total):
            h[t] = phi * h[t - 1] + eta[t]
        fv = np.exp(h - 0.5 * sd**2)          # unconditional factor variance is one
        B, D = L * vol[:, None], (1 - (L**2).sum(1)) * vol**2
        r = (rng.standard_normal((total, 3)) * np.sqrt(fv)) @ B.T + rng.standard_normal((total, n)) * np.sqrt(D)
        out = SimulatedMarket(regime, r, B=B, fv=fv, D=D)
        _assert_valid(out.true_cov(0))
        return out

    state = np.zeros(total, dtype=int)
    if regime == "independent":
        states = [np.diag(vol**2)]
    elif regime == "constant_corr":
        states = [_equicorr(n, 0.4) * DD]
    elif regime == "sector_block":
        states = [_block_corr(n, 0.65, 0.25, 5) * DD]
    elif regime in ("factor", "student_t"):
        L = _factor_loadings(rng, n)
        R = L @ L.T
        np.fill_diagonal(R, 1.0)
        states = [R * DD]
    elif regime == "high_corr_pairs":
        states = [_block_corr(n, 0.92, 0.3, 2) * DD]
    elif regime == "corr_switch":
        states = [_equicorr(n, 0.2) * DD, _equicorr(n, 0.7) * DD]
        s = int(rng.random() < 0.5)
        for t in range(total):
            if rng.random() < 1 / 80:         # mean regime length: 80 days
                s = 1 - s
            state[t] = s
    elif regime == "shock":
        base = _block_corr(n, 0.5, 0.25, 5)
        stressed = _equicorr(n, 0.75)
        states = [base * DD, stressed * DD * 4.0]   # volatility doubles, correlations jump
        # shock hits between 40 days before and 20 days after the estimation date
        state[T + int(rng.integers(-40, 21)):] = 1
    else:
        raise ValueError(f"unknown regime {regime!r}")

    states = np.array(states)
    for c in states:
        _assert_valid(c)
    Z = rng.standard_normal((total, n))
    if regime == "student_t":
        nu = 5.0                              # multivariate t rescaled so cov equals the state matrix
        Z = Z * np.sqrt((nu - 2) / rng.chisquare(nu, total))[:, None]
    r = np.empty((total, n))
    for k, c in enumerate(states):
        m = state == k
        r[m] = Z[m] @ np.linalg.cholesky(c).T
    return SimulatedMarket(regime, r, states=states, state=state)
