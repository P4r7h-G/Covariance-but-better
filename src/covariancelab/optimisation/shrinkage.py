r"""Optimal intensity for Sigma(l) = (1-l) S + l F under quadratic losses.

For a linear functional g'vech(.) (first-order price error) with S unbiased and F fixed,

    E[(g'(Sigma(l) - Sigma))^2] = (1-l)^2 V + l^2 B^2,   V = Var(g's),  B = g'(f - sigma)
    l* = V / (V + B^2).

With an estimated target the cross-covariance matters: writing the loss as c - 2 l n + l^2 d,

    n = Var(g's) - Cov(g's, g'f),     d = E[(g'(f - s))^2],     l* = clip(n / d, 0, 1).

A sum of such losses (Frobenius: one per matrix entry; book: one per contract) has the same form with
n and d summed. A single contract has ONE term, so its plug-in d is a single squared normal-like
variable: the intensity is extremely noisy. This is one-dimensional shrinkage, where no estimator
dominates the unshrunk one (Stein), and it is the main theoretical reason for a null result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quadratic:
    """Loss c - 2 l n + l^2 d with the scale c equal to the loss of the unshrunk estimator."""

    n: float
    d: float
    scale: float

    def argmin(self, default: float = 0.0) -> float:
        """Constrained minimiser on [0, 1]; ``default`` if the loss does not depend on l."""
        if not np.isfinite(self.d) or self.d <= 1e-14 * max(abs(self.scale), 1e-300):
            return float(default)
        return float(np.clip(self.n / self.d, 0.0, 1.0))


def _jack(a, b):
    """Delete-block jackknife covariance of two stacks (blocks on axis 0), summed over other axes."""
    J = a.shape[0]
    return (J - 1) / J * float(np.sum((a - a.mean(0)) * (b - b.mean(0))))


def frobenius_quadratic(S, F, S_jk, F_jk) -> Quadratic:
    V = _jack(S_jk, S_jk)
    return Quadratic(V - _jack(S_jk, F_jk), float(np.sum((F - S) ** 2)), V)


def projection_quadratic(s, f, s_jk, f_jk) -> Quadratic:
    """Same, for functionals. ``s`` may be a scalar or a vector of functionals; losses are summed."""
    V = _jack(s_jk, s_jk)
    return Quadratic(V - _jack(s_jk, f_jk), float(np.sum((np.asarray(f) - np.asarray(s)) ** 2)), V)


def cv_quadratic(s_tr, f_tr, s_val) -> Quadratic:
    """Out-of-block loss sum_k (s_tr + l (f_tr - s_tr) - s_val)^2."""
    a, b = s_tr - s_val, f_tr - s_tr
    return Quadratic(-float(np.sum(a * b)), float(np.sum(b * b)), float(np.sum(a * a)))


def combine(parts: list[tuple[float, Quadratic]]) -> Quadratic:
    """Weighted sum after dividing each loss by its own scale."""
    n = d = 0.0
    for w, q in parts:
        if q.scale > 0:
            n += w * q.n / q.scale
            d += w * q.d / q.scale
    return Quadratic(n, d, 1.0)


def price_oracle_intensity(G, Sigma, F, T: int) -> float:
    """ORACLE (uses the true covariance): V/(V+B^2) for Gaussian returns and a fixed target."""
    A = G @ Sigma
    V = 2.0 * float(np.sum(A * A.T)) / (T - 1)
    B2 = float(np.sum(G * (F - Sigma))) ** 2
    return V / (V + B2) if V + B2 > 0 else 0.0


def frobenius_oracle_intensity(Sigma, F, T: int) -> float:
    """ORACLE: the same formula for Frobenius loss."""
    V = float(np.trace(Sigma) ** 2 + np.sum(Sigma**2)) / (T - 1)
    B2 = float(np.sum((F - Sigma) ** 2))
    return V / (V + B2) if V + B2 > 0 else 0.0
