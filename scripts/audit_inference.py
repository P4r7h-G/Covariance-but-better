"""Audit check 1: recompute version 1 intervals from raw per-replicate files with independent code.

Nothing is imported from covariancelab. The unit is the simulation replicate, nested in a design cell
(regime x asset count). Families within a replicate share the path and the estimation sample, and all
estimators share both, so a replicate is resampled as a whole.

Effect: mean over cells and families of log(RMSE_a / RMSE_b).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables/phase2_audit"
FAM = ["exchange_within", "exchange_across", "spread", "basket_equal", "basket_concentrated"]
B = 10000


def load(table):
    fs = sorted((ROOT / "results/raw/research/test").glob(f"core_*__{table}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def cube(d, value="sq_err"):
    """dict estimator -> array (cell, replicate, family); cells ordered by regime then n."""
    d = d[d.family.isin(FAM)]
    out = {}
    for e, g in d.groupby("estimator"):
        s = g.set_index(["regime", "n", "rep", "family"])[value].unstack("family")[FAM].sort_index()
        cells = s.index.droplevel("rep").unique()
        out[e] = np.stack([s.loc[c].to_numpy() for c in cells])
        out.setdefault("_cells", list(cells))
    return out


def effect(a, b):
    return 0.5 * np.log(a.mean(1) / b.mean(1))            # (cell, family)


def influence(a, b):
    """Per-replicate influence on the pooled effect, one row per cell."""
    C, n, K = a.shape
    return 0.5 * (a / a.mean(1, keepdims=True) - b / b.mean(1, keepdims=True)).sum(2) / (C * K)


def analyse(x, a, b, rng, metric):
    A, D = x[a], x[b]
    C, n, K = A.shape
    est = effect(A, D).mean()
    boot = np.zeros(B)
    ind = np.zeros(B)
    for c in range(C):
        W = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
        boot += 0.5 * np.log((W @ A[c]) / (W @ D[c])).sum(1)
        for k in range(K):                                   # WRONG on purpose: families resampled independently
            V = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
            ind += 0.5 * np.log((V @ A[c][:, k]) / (V @ D[c][:, k]))
    boot, ind = boot / (C * K), ind / (C * K)
    inf = influence(A, D)
    se_if = np.sqrt((inf.var(1, ddof=1) / n).sum())
    # delete-one jackknife, exact recomputation
    sa, sb = A.sum(1, keepdims=True), D.sum(1, keepdims=True)
    loo = 0.5 * np.log(((sa - A) / (n - 1)) / ((sb - D) / (n - 1))).sum(2)          # (cell, rep)
    jk = np.sqrt((((n - 1) / n) * ((loo - loo.mean(1, keepdims=True)) ** 2).sum(1)).sum()) / (C * K)
    # regimes as the random unit
    reg = np.array([c[0] for c in x["_cells"]])
    byreg = np.array([effect(A, D)[reg == r].mean() for r in dict.fromkeys(reg)])
    R = len(byreg)
    rb = byreg[rng.integers(0, R, (B, R))].mean(1)
    pc = lambda v: 100 * np.expm1(v)
    q = lambda v: pc(np.quantile(v, [0.025, 0.975]))
    loro = [pc(np.delete(byreg, i).mean()) for i in range(R)]
    return {"metric": metric, "a": a, "b": b, "cells": C, "replicates": C * n, "pct": pc(est),
            "cluster_lo": q(boot)[0], "cluster_hi": q(boot)[1],
            "if_lo": pc(est - 1.96 * se_if), "if_hi": pc(est + 1.96 * se_if),
            "jack_lo": pc(est - 1.96 * jk), "jack_hi": pc(est + 1.96 * jk),
            "independent_family_lo": q(ind)[0], "independent_family_hi": q(ind)[1],
            "se_cluster": boot.std(), "se_if": se_if, "se_jack": jk, "se_independent_family": ind.std(),
            "regime_boot_lo": q(rb)[0], "regime_boot_hi": q(rb)[1], "regimes_favouring_a": int((byreg < 0).sum()), "regimes": R,
            "leave_one_regime_min": min(loro), "leave_one_regime_max": max(loro)}


def historical(rng):
    d = pd.read_parquet(ROOT / "results/raw/historical/walk_forward.parquet")
    d = d[d.period == "test"]
    old = pd.read_csv(ROOT / "results/tables/historical/comparisons.csv")
    prot = json.loads((ROOT / "results/metadata/historical/protocol.json").read_text())
    rows = []
    for metric, col in (("pricing", "price_error"), ("hedging", "pnl_1")):
        for a, b in ((prot["derivative_specific"], "lw_cc"), (prot["derivative_specific"], prot["strongest_conventional"])):
            X = {e: d[d.estimator == e].assign(sq=lambda t: t[col] ** 2).groupby(["date", "family"])["sq"].mean().unstack()[FAM].sort_index().to_numpy()
                 for e in (a, b)}
            n = len(X[a])
            f = lambda ix: (0.5 * np.log(X[a][ix].mean(0) / X[b][ix].mean(0))).mean()
            est = f(np.arange(n))
            o = old[(old.a == a) & (old.b == b) & (old.metric == metric) & (old.cost_bps == 0)].iloc[0]
            for block in (1, 3, 6, 12):
                k = int(np.ceil(n / block))
                st = rng.integers(0, n, (B, k))
                ix = ((st[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n]
                t = np.array([f(i) for i in ix])
                c = t - est
                rows.append({"metric": metric, "a": a, "b": b, "block_dates": block, "dates": n, "pct": 100 * np.expm1(est),
                             "lo": 100 * np.expm1(np.quantile(t, 0.025)), "hi": 100 * np.expm1(np.quantile(t, 0.975)),
                             "basic_lo": 100 * np.expm1(2 * est - np.quantile(t, 0.975)), "basic_hi": 100 * np.expm1(2 * est - np.quantile(t, 0.025)),
                             "p_improve": (1 + (c <= est).sum()) / (B + 1),
                             "v1_pct": 100 * o.pct, "v1_lo": 100 * o.pct_lo, "v1_hi": 100 * o.pct_hi, "v1_p_holm": o.p_holm})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(424242)
    pr = cube(load("pricing"))
    h = load("hedging")
    h = h[h.rebalance == 1].assign(sq_err=lambda t: t.pnl0**2)
    hd = cube(h)
    rows = [analyse(pr, "ds_combined", b, rng, "pricing") for b in ("lw_cc", "dcc", "abl_000", "abl_100", "frob_jack", "sample")]
    rows += [analyse(pr, "abl_000", "dcc", rng, "pricing"), analyse(pr, "abl_100", "dcc", rng, "pricing")]
    rows += [analyse(hd, "ds_combined", b, rng, "hedging") for b in ("lw_cc", "dcc", "sample")]
    df = pd.DataFrame(rows)
    v1 = {}
    p = pd.read_csv(ROOT / "results/tables/research/primary.csv")
    s = pd.read_csv(ROOT / "results/tables/research/secondary.csv")
    for r in p.itertuples():
        v1[("pricing", r.a, r.b)] = (100 * r.pct, 100 * r.pct_lo, 100 * r.pct_hi)
    for r in s[s.metric == "hedging"].itertuples():
        v1[("hedging", r.a, r.b)] = (100 * r.pct, 100 * r.pct_lo, 100 * r.pct_hi)
    for i, c in enumerate(("v1_pct", "v1_lo", "v1_hi")):
        df[c] = [v1.get((m, a, b), (np.nan,) * 3)[i] for m, a, b in zip(df.metric, df.a, df.b)]
    df.to_csv(OUT / "intervals.csv", index=False)
    hist = historical(rng)
    hist.to_csv(OUT / "historical_intervals.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(df[["metric", "a", "b", "pct", "v1_lo", "v1_hi", "cluster_lo", "cluster_hi", "if_lo", "if_hi", "jack_lo", "jack_hi"]].round(2).to_string())
    print(df[["metric", "a", "b", "se_cluster", "se_jack", "se_independent_family", "regime_boot_lo", "regime_boot_hi", "regimes_favouring_a",
              "leave_one_regime_min", "leave_one_regime_max"]].round(4).to_string())
    print(hist.round(3).to_string())


if __name__ == "__main__":
    main()
