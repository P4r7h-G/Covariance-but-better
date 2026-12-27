"""Markets that contain one highly correlated focal pair (assets 0 and 1) inside a larger universe.

One replicate is one :class:`Draw` of standard normals and structural parameters. Every design cell is a
deterministic transform of that draw, so all correlation levels, regimes, universe sizes and windows of a
replicate use common random numbers. Replicates are the only independent units: inference resamples them.

Returns are built in factor form,

    r_i = s_i sqrt(G_t) [ l_i' f + sqrt(rho_p - |l_i|^2) g_p + sqrt(1 - rho_p) e_i ],

which is a valid covariance matrix for every rho_p >= |l_i|^2 by construction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import TRADING_DAYS
from .theory import spread_variance

SPLITS = {"development": 101, "validation": 102, "confirmation": 103}
T_MAX, H_MAX, N_MAX = 504, 126, 100
COMMON = 0.35                    # squared loading of the focal assets on the market-wide factors
VOLS = {1.0: (0.25, 0.25), 1.5: (0.20, 0.30)}
STRUCTURES = ("equi", "factor", "peers")
REGIMES = ("static", "student_t", "sv", "rho_switch")
SV_PHI, SV_SD = 0.98, 0.6        # daily persistence and stationary sd of common log variance
SWITCH_DAYS, SWITCH_MULT = 80, 4.0
NU = 5.0

_UNLOCKED = False


def unlock_confirmation(protocol_sha256: str) -> None:
    """Called only by the confirmation command after it has verified the sealed protocol."""
    global _UNLOCKED
    if not protocol_sha256:
        raise RuntimeError("a verified protocol hash is required")
    _UNLOCKED = True


@dataclass(frozen=True)
class Cell:
    stage: str
    structure: str
    regime: str
    rho: float
    vr: float = 1.0
    n: int = 25
    T: int = 252
    H: int = 63

    @property
    def key(self) -> str:
        return f"{self.stage}|{self.structure}|{self.regime}|{self.rho:g}|{self.vr:g}|{self.n}|{self.T}|{self.H}"


@dataclass
class Draw:
    vol: np.ndarray
    B: np.ndarray
    comm: np.ndarray
    f: np.ndarray
    g: np.ndarray
    e: np.ndarray
    logvar: np.ndarray
    chi: np.ndarray
    state: np.ndarray
    peer: np.ndarray


@dataclass
class Panel:
    """``returns`` is all an estimator may see (sliced to its window). The rest is for evaluation only."""

    returns: np.ndarray
    t0: int
    true_var: np.ndarray         # daily true variance of the focal log price ratio
    s1: float
    s2: float
    scale: np.ndarray            # daily variance multiplier

    def average_variance(self, t: int, h: int) -> float:
        """ORACLE: annualised average variance of the focal spread over days [t, t+h)."""
        return float(self.true_var[t: t + h].mean() * TRADING_DAYS)


def make_draw(seed: int, split: str, rep: int) -> Draw:
    if split == "confirmation" and not _UNLOCKED:
        raise PermissionError("confirmation data are sealed: use `phase2 confirm` after the protocol is committed")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), SPLITS[split], int(rep)]))
    n, L = N_MAX, T_MAX + H_MAX
    vol = np.clip(np.exp(rng.normal(np.log(0.27), 0.28, n)), 0.12, 0.6)
    B = np.column_stack([rng.uniform(0.35, 0.75, n), rng.normal(0, 0.25, (n, 2))])
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    comm, peer = rng.uniform(0.15, 0.6, n), rng.standard_normal(n // 2)
    f, g, e = rng.standard_normal((L, 3)), rng.standard_normal((L, n // 2)), rng.standard_normal((L, n))
    h = np.empty(L)
    h[0] = rng.normal(0, SV_SD)
    eta = rng.normal(0, SV_SD * np.sqrt(1 - SV_PHI**2), L)
    for t in range(1, L):
        h[t] = SV_PHI * h[t - 1] + eta[t]
    flips = rng.random(L) < 1.0 / SWITCH_DAYS
    state = (int(rng.random() < 0.5) + np.cumsum(flips)) % 2
    return Draw(vol, B, comm, f, g, e, h - 0.5 * SV_SD**2, rng.chisquare(NU, L), state, peer)


def decoupled_rho(rho: float) -> float:
    """Second state of the correlation-switch regime: idiosyncratic variance x4, floored at the common part."""
    return max(COMMON, 1.0 - SWITCH_MULT * (1.0 - rho))


def peer_rhos(rho: float, z: np.ndarray, dispersion: float) -> np.ndarray:
    return 1.0 - np.clip((1.0 - rho) * np.exp(dispersion * z), 5e-4, 1.0 - COMMON)


def build(c: Cell, d: Draw, dispersion: float) -> Panel:
    n, L = c.n, T_MAX + H_MAX
    s = d.vol[:n].copy()
    s[:2] = VOLS[c.vr]
    if c.structure == "equi":
        load = np.zeros((n, 3))
        load[:, 0] = np.sqrt(COMMON)
    else:
        load = d.B[:n] * np.sqrt(d.comm[:n])[:, None]
        load[:2] = d.B[0] * np.sqrt(COMMON)
    npairs = 1 + ((n - 2) // 4 if c.structure == "peers" else 0)
    rho_p = np.full(npairs, c.rho)
    if npairs > 1:
        rho_p[1:] = peer_rhos(c.rho, d.peer[1:npairs], dispersion)
        for p in range(1, npairs):
            load[2 * p: 2 * p + 2] = d.B[2 * p] * np.sqrt(COMMON)
    path = np.full(L, c.rho)
    if c.regime == "rho_switch":
        path = np.where(d.state == 1, decoupled_rho(c.rho), c.rho)
    c2 = (load**2).sum(1)
    x = d.f @ load.T + np.sqrt(1 - c2) * d.e[:, :n]
    for p in range(npairs):
        r = path[:, None] if p == 0 else rho_p[p]
        ix = slice(2 * p, 2 * p + 2)
        x[:, ix] = (d.f @ load[ix].T + np.sqrt(np.maximum(r - COMMON, 0)) * d.g[:, [p]] + np.sqrt(1 - r) * d.e[:, ix])
    G = np.exp(d.logvar) if c.regime == "sv" else np.ones(L)
    mult = np.sqrt(G) * (np.sqrt((NU - 2) / d.chi) if c.regime == "student_t" else 1.0)
    X = x * mult[:, None] * s / np.sqrt(TRADING_DAYS)
    return Panel(X, T_MAX, G * spread_variance(s[0], s[1], path) / TRADING_DAYS, s[0], s[1], G)


def true_correlation(c: Cell, d: Draw, dispersion: float) -> np.ndarray:
    """ORACLE: unconditional state-0 correlation matrix, for validity tests."""
    n = c.n
    z = build(Cell(c.stage, c.structure, "static", c.rho, c.vr, n, c.T, c.H), _basis_draw(d, n), dispersion)
    s = d.vol[:n].copy()
    s[:2] = VOLS[c.vr]
    M = z.returns[: 3 + N_MAX // 2 + n] / s * np.sqrt(TRADING_DAYS)
    return M.T @ M


def _basis_draw(d: Draw, n: int) -> Draw:
    """Feed unit vectors through the return equation, so the loading matrix can be read off exactly."""
    L, k = T_MAX + H_MAX, N_MAX // 2
    I = np.eye(L)
    e = np.zeros((L, N_MAX))
    e[3 + k: 3 + k + n, :n] = np.eye(n)
    return Draw(d.vol, d.B, d.comm, I[:, :3], I[:, 3: 3 + k], e, d.logvar, d.chi, d.state, d.peer)
