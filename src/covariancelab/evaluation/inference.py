"""Paired inference: replicate bootstrap, block bootstrap, equivalence tests and Holm correction.

The effect is a mean log RMSE ratio, log(RMSE_a / RMSE_b), averaged with equal weight over design cells
and payoff families. Negative values favour estimator a. Percent changes are exp(effect) - 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1)), 1.0)
    out = np.empty_like(p)
    out[o] = adj
    return out


def expected_shortfall(pnl, level: float = 0.95) -> float:
    """Mean loss in the worst (1-level) tail, reported as a positive number."""
    x = np.sort(np.asarray(pnl, float))
    k = max(1, int(np.ceil((1 - level) * len(x))))
    return float(-x[:k].mean())


def _summary(stat: float, draws: np.ndarray, margin: float, alpha: float) -> dict:
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    B, m = len(draws), np.log1p(margin)
    p = lambda bad: (1 + np.sum(bad)) / (B + 1)
    c = draws - stat                            # centred draws approximate sampling error
    one = p(c <= stat)                          # H0: no improvement (effect >= 0)
    return {
        "effect": stat, "pct": np.expm1(stat), "pct_lo": np.expm1(lo), "pct_hi": np.expm1(hi),
        "p_improve": one,
        "p_two_sided": min(1.0, 2 * min(one, p(c >= stat))),
        "p_practical": p(c <= stat - np.log1p(-margin)),          # H0: improvement smaller than the margin
        "p_equivalence": max(p(c >= stat + m), p(c <= stat - m)),  # TOST within +/- margin
    }


def pooled_log_rmse_ratio(A: list[np.ndarray], B: list[np.ndarray], draws: int = 2000, seed: int = 0,
                          margin: float = 0.05, alpha: float = 0.05) -> dict:
    """Bootstrap inference for the pooled log RMSE ratio.

    A[c], B[c]: arrays (replicates, families) of squared errors in design cell c. Replicates are resampled
    jointly across families and estimators within each cell, preserving the pairing.
    """
    rng = np.random.default_rng(seed)
    stat, boot, k = 0.0, np.zeros(draws), 0
    for a, b in zip(A, B):
        n = len(a)
        W = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
        stat += 0.5 * np.log(a.mean(0) / b.mean(0)).sum()
        boot += 0.5 * np.log((W @ a) / (W @ b)).sum(1)
        k += a.shape[1]
    return _summary(float(stat / k), boot / k, margin, alpha)


def paired_bootstrap(df: pd.DataFrame, a: str, b: str, families, value="sq_err",
                     cells=("stage", "regime", "n", "T", "H", "m"), **kw) -> dict:
    """Run :func:`pooled_log_rmse_ratio` from a long table with columns estimator, family, rep and ``value``."""
    d = df[df["estimator"].isin([a, b]) & df["family"].isin(list(families))]
    A, B = [], []
    for _, g in d.groupby(list(cells), sort=True):
        p = g.pivot_table(index="rep", columns=["estimator", "family"], values=value)
        A.append(p[a].to_numpy())
        B.append(p[b].to_numpy())
    out = pooled_log_rmse_ratio(A, B, **kw)
    return {"a": a, "b": b, "cells": len(A), "replicates": int(sum(len(x) for x in A)), **out}


def block_bootstrap_indices(n: int, block: int, draws: int, rng) -> np.ndarray:
    """Circular moving-block bootstrap indices, shape (draws, n)."""
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, (draws, k))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def block_log_ratio(a: np.ndarray, b: np.ndarray, block: int, draws: int = 5000, seed: int = 0,
                    margin: float = 0.05, alpha: float = 0.05) -> dict:
    """Log RMSE ratio for one dated panel (dates, contracts) of squared errors, resampling blocks of dates."""
    a, b = (np.asarray(x, float).reshape(len(x), -1) for x in (a, b))
    ix = block_bootstrap_indices(len(a), block, draws, np.random.default_rng(seed))
    f = lambda x: x.mean(0)
    stat = float(np.mean(0.5 * np.log(f(a) / f(b))))
    boot = np.array([np.mean(0.5 * np.log(f(a[i]) / f(b[i]))) for i in ix])
    return {"dates": len(a), "block": block, **_summary(stat, boot, margin, alpha)}
