"""Spread-variance estimates for the focal pair (columns 0 and 1) from one common information set.

Every estimator receives the same T x N window and the forecast horizon, nothing else, and returns the
average DAILY variance of r_0 - r_1. Matrix estimators come from the unchanged version 1 registry. Each has
two readings:

    v        a' C a with the estimator's own volatilities
    v_match  its correlation combined with SAMPLE volatilities, to isolate the correlation effect

Direct estimators have no separate volatilities, so both readings coincide.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..covariance import dynamic
from ..covariance.registry import Workspace, estimate
from ..derivatives.contracts import Contract, Market
from ..state_space import forecast_average_variance
from .dcc import dcc_garch_cov_invariant

# version 1 options chosen on version 1 VALIDATION data (never on its sealed test)
V1_OPTS = {"combined_alpha": 0.75}
EWMAS = (0.94, 0.97, 0.99)

MATRIX = {
    "sample": "Sample covariance",
    "lw_identity": "Ledoit-Wolf linear, scaled-identity target",
    "lw_cc": "Ledoit-Wolf linear, constant-correlation target",
    "nls": "Ledoit-Wolf 2020 analytical nonlinear",
    "factor_pca": "PCA factor (Bai-Ng count)",
    "dcc": "DCC-GARCH (all-pairs composite)",
    "ds_combined": "Derivative-specific shrinkage (version 1 choice)",
    "ds_price_cv": "Derivative-specific shrinkage (block CV)",
}
DIRECT = {"direct_sample": "Direct sample spread variance", "direct_garch": "Direct GARCH spread variance"}
for _l in EWMAS:
    MATRIX[f"ewma_{_l:g}"] = f"EWMA covariance ({_l:g})"
    DIRECT[f"direct_ewma_{_l:g}"] = f"Direct EWMA spread variance ({_l:g})"
CANDIDATES = {
    "c1_gated_log": "C1 gated log-variance shrinkage",
    "c2_peer_eb": "C2 empirical-Bayes shrinkage to peer pairs",
    "c3_combo": "C3 log average of sample and GARCH",
    "c4_kalman": "C4 Kalman log-variance filter on the spread",
    "c5_combo_eb": "C5 peer shrinkage of C3",
}
LABELS = {**MATRIX, **DIRECT, **CANDIDATES, "oracle": "ORACLE true variance"}
IDENTICAL = {"sample": "direct_sample", **{f"ewma_{l:g}": f"direct_ewma_{l:g}" for l in EWMAS}}
GARCH_FAMILY = ("dcc", "direct_garch")


@dataclass
class Estimates:
    v: dict[str, float]
    v_match: dict[str, float]
    info: dict[str, float]


def peer_shrink(log_v: float, S: np.ndarray, T: int, own_var: float, width: float = np.log(4.0), min_peers: int = 3):
    """Shrink log v toward the mean of log(v_p / (s_i s_j)) over other tightly linked pairs in the window.

    Peers are pairs of assets that are each other's most correlated partner, excluding the focal pair, whose
    normalised spread variance is within a factor of four of the focal pair's. With between-peer variance tau2 the
    target error is tau2 + Var(log s1 s2) + tau2 / K and the weight on the own estimate is
    error / (error + own_var). Returns (log v, weight on own estimate, number of peers).
    """
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    base = np.log(d[0] * d[1])
    a0 = np.log(max(2.0 * (S[0, 0] + S[1, 1] - 2 * S[0, 1]) / 2.0, 1e-300)) - base
    Q = R[2:, 2:].copy()
    np.fill_diagonal(Q, -2.0)
    if len(Q) < 2:
        return log_v, 1.0, 0
    nn = Q.argmax(1)
    i = np.flatnonzero((nn[nn] == np.arange(len(nn))) & (np.arange(len(nn)) < nn))
    j = nn[i]
    si, sj = d[2:][i], d[2:][j]
    a = np.log(np.maximum((si**2 + sj**2 - 2 * Q[i, j] * si * sj) / (si * sj), 1e-300))
    a = a[np.abs(a - a0) < width]
    K = len(a)
    if K < min_peers:
        return log_v, 1.0, K
    r = float(np.clip(R[0, 1], -1, 1))
    noise = (1 + r) ** 2 / T                       # sampling variance of a peer's normalised log variance
    tau2 = max(float(a.var(ddof=1)) - noise, 0.0)
    err = tau2 * (1 + 1 / K) + noise / K + (1 + r * r) / T
    w = err / (err + own_var)
    return w * log_v + (1 - w) * (a.mean() + base), float(w), K


def _pair(C):
    return float(C[0, 0] + C[1, 1] - 2 * C[0, 1])


def estimate_all(X: np.ndarray, H: int, kalman_block: int = 5) -> Estimates:
    X = np.asarray(X, float)
    T, n = X.shape
    pair = Contract("exchange", (0, 1), H / 252.0, family="exchange")
    w = Workspace(X, [pair], Market(np.full(n, 100.0), 0.0, 0.0), H, V1_OPTS)
    S = w.S
    s1, s2 = np.sqrt(S[0, 0]), np.sqrt(S[1, 1])
    v, m, info = {}, {}, {}
    for name in MATRIX:
        if name.startswith("ewma"):
            C = dynamic.ewma_cov(X[:, :2], float(name.split("_")[1]))
        elif name == "dcc":
            C, _ = dcc_garch_cov_invariant(X, H)
        else:
            e = estimate(name, w)
            C = e.for_contract(0)
            if "lambda" in e.info:
                info[f"lambda_{name}"] = float(np.atleast_1d(e.info["lambda"])[0])
        v[name] = _pair(C)
        r = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
        m[name] = float((s1 - s2) ** 2 + 2 * s1 * s2 * (1 - r))
    x = np.ascontiguousarray(X[:, 0] - X[:, 1])
    v["direct_sample"] = float(np.var(x, ddof=1))
    for l in EWMAS:
        k = l ** np.arange(T - 1, -1, -1)
        v[f"direct_ewma_{l:g}"] = float(np.sum(k * x**2) / k.sum())
    v["direct_garch"] = dynamic.garch_average_variance(x, H)

    # candidates, fixed before any development result was seen (reports/phase2/development_log.md)
    ls = np.log(v["direct_sample"])
    y = x - x.mean()
    kurt = float(np.mean(y**4) / np.mean(y**2) ** 2)
    own = max(kurt - 1.0, 1.0) / (T - 1)                              # delta-method Var(log v_hat), fat tails allowed
    lt = np.log(max(_pair(w.F_cc), 1e-300))
    g = own / (own + (lt - ls) ** 2)
    v["c1_gated_log"] = float(np.exp((1 - g) * ls + g * lt))
    p, wt, K = peer_shrink(ls, S, T, own)
    v["c2_peer_eb"] = float(np.exp(p))
    lc = 0.5 * (ls + np.log(v["direct_garch"]))
    v["c3_combo"] = float(np.exp(lc))
    v["c4_kalman"] = forecast_average_variance(x, H, kalman_block)[0]
    v["c5_combo_eb"] = float(np.exp(peer_shrink(lc, S, T, own)[0]))
    for k in (*DIRECT, *CANDIDATES):
        m[k] = v[k]
    info.update(gate=g, peer_weight=wt, peers=float(K), rho_sample=float(S[0, 1] / (s1 * s2)))
    return Estimates(v, m, info)
