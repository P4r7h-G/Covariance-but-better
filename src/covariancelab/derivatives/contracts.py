"""Contract definitions and a single pricing / delta entry point.

Prices are model values under multivariate geometric Brownian motion with a known
annualised covariance matrix. They are never market prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import analytic as an

KINDS = ("call", "exchange", "spread", "basket", "worst_of")


@dataclass(frozen=True)
class Market:
    """Spots, risk-free rate and continuous dividend yields."""

    spot: np.ndarray
    r: float = 0.03
    q: np.ndarray | float = 0.0

    def div(self) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.q, float), np.shape(self.spot))

    def forward(self, T: float) -> np.ndarray:
        return np.asarray(self.spot) * np.exp((self.r - self.div()) * T)


@dataclass(frozen=True)
class Contract:
    """European contract.

    call:     (S_i - K)^+                assets=(i,)
    exchange: (S_i - S_j)^+              assets=(i, j)
    spread:   (S_i - S_j - K)^+          assets=(i, j), K >= 0
    basket:   (sum w_i S_i - K)^+        assets, weights
    worst_of: (min_i S_i - K)^+          assets; closed form for two assets
    """

    kind: str
    assets: tuple[int, ...]
    maturity: float
    strike: float = 0.0
    weights: tuple[float, ...] | None = None
    name: str = ""
    family: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown contract kind {self.kind!r}")
        if self.kind == "basket" and (self.weights is None or len(self.weights) != len(self.assets)):
            raise ValueError("basket needs one weight per asset")
        if self.kind in ("exchange", "spread") and len(self.assets) != 2:
            raise ValueError(f"{self.kind} needs two assets")

    @property
    def idx(self) -> np.ndarray:
        return np.asarray(self.assets)

    def sub(self, cov: np.ndarray) -> np.ndarray:
        """Covariance block of the contract's own assets."""
        return np.asarray(cov)[np.ix_(self.idx, self.idx)]

    def direction(self, mkt: Market) -> np.ndarray:
        """Log-return weights whose variance is the contract's leading risk driver."""
        F = mkt.forward(self.maturity)[self.idx]
        if self.kind == "call":
            return np.ones(1)
        if self.kind == "exchange":
            return np.array([1.0, -1.0])
        if self.kind == "spread":  # Kirk linearisation
            return np.array([1.0, -F[1] / (F[1] + self.strike)])
        if self.kind == "basket":
            a = np.asarray(self.weights) * F
            return a / a.sum()
        return np.ones(len(self.assets)) / len(self.assets)


def payoff(c: Contract, ST: np.ndarray) -> np.ndarray:
    """Terminal payoff. ``ST`` has assets of the full universe on its last axis."""
    X = np.asarray(ST)[..., c.idx]
    if c.kind == "call":
        v = X[..., 0] - c.strike
    elif c.kind == "exchange":
        v = X[..., 0] - X[..., 1]
    elif c.kind == "spread":
        v = X[..., 0] - X[..., 1] - c.strike
    elif c.kind == "basket":
        v = X @ np.asarray(c.weights) - c.strike
    else:
        v = X.min(-1) - c.strike
    return np.maximum(v, 0.0)


def price(c: Contract, mkt: Market, cov: np.ndarray, basket: str = "levy") -> float:
    """Closed-form / quadrature price for an annualised covariance matrix.

    Baskets use the APPROXIMATE moment-matched formula here; research pricing errors for
    baskets use :func:`covariancelab.derivatives.montecarlo.mc_price` instead.
    """
    S, q, V, T, r = np.asarray(mkt.spot)[c.idx], mkt.div()[c.idx], c.sub(cov), c.maturity, mkt.r
    if c.kind == "call":
        return float(an.bs_call(S[0], c.strike, V[0, 0], T, r, q[0]))
    if c.kind == "exchange":
        return float(an.margrabe(S[0], S[1], max(an.exchange_variance(V[0, 0], V[1, 1], V[0, 1]), 0), T, q[0], q[1]))
    if c.kind == "spread":
        return float(an.spread_call(S[0], S[1], c.strike, V[0, 0], V[1, 1], V[0, 1], T, r, q[0], q[1]))
    if c.kind == "basket":
        if basket != "levy":
            raise ValueError("use mc_price for Monte Carlo basket prices")
        return an.levy_basket_call(S, np.asarray(c.weights), c.strike, V, T, r, q)
    if len(c.assets) != 2:
        raise ValueError("closed-form worst-of is available for two assets only; use mc_price")
    return float(an.stulz_min_call(S[0], S[1], c.strike, V[0, 0], V[1, 1], V[0, 1], T, r, q[0], q[1]))


def delta(c: Contract, mkt: Market, cov: np.ndarray, T: float | None = None) -> np.ndarray:
    """Deltas with respect to the contract's own assets (ordered as ``c.assets``)."""
    T = c.maturity if T is None else T
    S, q, V, r = np.asarray(mkt.spot, float)[c.idx], mkt.div()[c.idx], c.sub(cov), mkt.r
    if c.kind == "call":
        return np.array([float(an.bs_delta(S[0], c.strike, V[0, 0], T, r, q[0]))])
    if c.kind == "exchange":
        v = max(an.exchange_variance(V[0, 0], V[1, 1], V[0, 1]), 0)
        return np.array([float(x) for x in an.margrabe_deltas(S[0], S[1], v, T, q[0], q[1])])
    if c.kind == "spread":
        _, a, b = an.spread_call(S[0], S[1], c.strike, V[0, 0], V[1, 1], V[0, 1], T, r, q[0], q[1], with_delta=True)
        return np.array([float(a), float(b)])
    if c.kind == "basket":
        return an.levy_basket_delta(S, np.asarray(c.weights), c.strike, V, T, r, q)
    out = np.empty(len(S))
    for i in range(len(S)):
        h = 1e-4 * S[i]
        up, dn = np.array(mkt.spot, float), np.array(mkt.spot, float)
        up[c.idx[i]] += h
        dn[c.idx[i]] -= h
        cc = Contract(c.kind, c.assets, T, c.strike, c.weights)
        out[i] = (price(cc, Market(up, r, mkt.q), cov) - price(cc, Market(dn, r, mkt.q), cov)) / (2 * h)
    return out
