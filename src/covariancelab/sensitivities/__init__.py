"""Sensitivities of option values to covariance and correlation parameters.

Convention: G is symmetric and dP = sum_{ij} G_ij dCov_ij over ALL (i, j). The derivative with
respect to a unique off-diagonal parameter is therefore 2 G_ij; :func:`to_vech` applies this.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..derivatives import analytic as an
from ..derivatives.contracts import Contract, Market, price


@dataclass(frozen=True)
class Sensitivity:
    """Sensitivity stored on the contract's own asset block."""

    idx: np.ndarray
    G: np.ndarray

    def dot(self, M: np.ndarray) -> np.ndarray:
        """<G, M> for one matrix or a stack of matrices."""
        return np.einsum("ij,...ij->...", self.G, np.asarray(M)[..., self.idx[:, None], self.idx])

    def full(self, n: int) -> np.ndarray:
        out = np.zeros((n, n))
        out[np.ix_(self.idx, self.idx)] = self.G
        return out


def to_vech(G: np.ndarray) -> np.ndarray:
    """Sensitivities to unique covariance parameters (upper triangle, row-major)."""
    i, j = np.triu_indices(G.shape[0])
    return np.where(i == j, 1.0, 2.0) * G[i, j]


def psd_safe_step(cov: np.ndarray, h: float) -> float:
    """Largest step <= h keeping cov +/- step*(E_ij + E_ji) PSD (perturbation has spectral norm 1)."""
    lmin = float(np.linalg.eigvalsh(cov)[0])
    return min(h, 0.5 * lmin)


def fd_sensitivity(f, cov: np.ndarray, rel_step: float = 1e-4) -> np.ndarray:
    """Central finite differences of scalar f(cov) that never leave the PSD cone."""
    n = cov.shape[0]
    h = psd_safe_step(cov, rel_step * float(np.mean(np.diag(cov))))
    if h < 1e-12:
        raise np.linalg.LinAlgError("covariance is numerically singular; use mixture_derivative")
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            E = np.zeros((n, n))
            E[i, j] = E[j, i] = 1.0
            d = (f(cov + h * E) - f(cov - h * E)) / (2 * h)
            G[i, j] = G[j, i] = d if i == j else 0.5 * d
    return G


def mixture_derivative(f, cov: np.ndarray, other: np.ndarray, eps: float = 1e-4) -> float:
    """One-sided derivative along (1-e) cov + e*other. PSD for any PSD ``other``, even if cov is singular."""
    return (f((1 - eps) * cov + eps * other) - f(cov)) / eps


def price_sensitivity(c: Contract, mkt: Market, cov: np.ndarray) -> Sensitivity:
    """Covariance-space sensitivities. Baskets use the moment-matched approximation."""
    S, q, V, T, r = np.asarray(mkt.spot)[c.idx], mkt.div()[c.idx], c.sub(cov), c.maturity, mkt.r
    if c.kind == "call":
        G = np.array([[float(an.bs_dvar(S[0], c.strike, V[0, 0], T, r, q[0]))]])
    elif c.kind == "exchange":
        v = max(an.exchange_variance(V[0, 0], V[1, 1], V[0, 1]), 1e-12)
        G = float(an.margrabe_dvar(S[0], S[1], v, T, q[0], q[1])) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    elif c.kind == "basket":
        G = an.levy_basket_dcov(S, np.asarray(c.weights), c.strike, V, T, r, q)
    else:
        local = Contract(c.kind, tuple(range(len(c.assets))), T, c.strike, c.weights)
        m = Market(S, r, q)
        G = fd_sensitivity(lambda A: price(local, m, A), V)
    return Sensitivity(c.idx, G)


def correlation_sensitivity(G: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """dP/drho_ij (unique pairs, upper triangle matrix) holding marginal volatilities fixed."""
    out = 2.0 * G * np.outer(vol, vol)
    return np.triu(out, 1)


def effective_directions(G: np.ndarray) -> float:
    """Participation ratio of squared unique-parameter sensitivities (1 = one parameter matters)."""
    g2 = to_vech(G) ** 2
    s = g2.sum()
    return float(s**2 / np.sum(g2**2)) if s > 0 else float("nan")


def matrix_rank_directions(G: np.ndarray) -> float:
    """Participation ratio of the eigenvalues of G: how many portfolio variances are involved."""
    w = np.linalg.eigvalsh(G) ** 2
    s = w.sum()
    return float(s**2 / np.sum(w**2)) if s > 0 else float("nan")


def gaussian_error_variance(G: np.ndarray, cov: np.ndarray, T: int) -> float:
    """Var(<G,S>) = 2 tr(G Sigma G Sigma)/(T-1) for the sample covariance of T Gaussian returns."""
    A = G @ cov
    return float(2.0 * np.sum(A * A.T) / (T - 1))
