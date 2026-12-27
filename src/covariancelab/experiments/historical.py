"""Chronological walk-forward study on observed equity returns and synthetic contracts.

For each start date the estimators see the previous ``window`` returns only. Two outcomes are scored:

* model price error: price at the forecast covariance minus price at the covariance REALISED over the
  option's life. It measures covariance forecasting in option-price units, not error against a market price.
* delta-hedging P&L on the realised path. All estimators share the premium (the realised-covariance price),
  so differences come from hedge ratios. That premium is only known afterwards: this is not a tradable P&L.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import TRADING_DAYS
from ..config import Paths, environment, load_config, now, source_hash, write_json
from ..covariance.registry import DEFAULTS, Workspace, estimate, labels
from ..derivatives.contracts import Contract, Market, payoff, price
from ..evaluation.inference import block_log_ratio, expected_shortfall, holm
from ..hedging import delta_path, hedge_pnl, hold_between_rebalances
from .replicate import DT

R = 0.02
ESTS = ["sample", "lw_identity", "lw_cc", "nls", "ewma", "dcc", "factor_pca", "direct_garch", "rmt_clip", "factor_mp",
        "kalman_factor", "ds_price", "ds_price_cv", "ds_hedge", "ds_combined", "ds_book", *[f"abl_{i:03b}" for i in range(8)]]


def contract_specs(sectors: dict[str, str], cols: list[str], H: int) -> list[Contract]:
    """Fixed book: one same-sector pair per sector, cross-sector pairs, spreads and two baskets."""
    by = {}
    for i, c in enumerate(cols):
        by.setdefault(sectors[c], []).append(i)
    g = [v for v in by.values() if len(v) >= 2]
    tau, n = H * DT, len(cols)
    within = [(v[0], v[1]) for v in g]
    across = [(g[i][0], g[(i + 1) % len(g)][1]) for i in range(len(g))]
    book = [Contract("exchange", p, tau, family="exchange_within") for p in within]
    book += [Contract("exchange", p, tau, family="exchange_across") for p in across]
    book += [Contract("spread", p, tau, 5.0, family="spread") for p in within + across]
    w = 0.6 ** np.arange(len(g))
    conc = np.zeros(n)
    conc[[v[0] for v in g]] = w / w.sum()
    book += [Contract("basket", tuple(range(n)), tau, 100.0, tuple(np.full(n, 1 / n)), family="basket_equal"),
             Contract("basket", tuple(range(n)), tau, 100.0, tuple(conc), family="basket_concentrated")]
    return book


def _one(args):
    from threadpoolctl import threadpool_limits
    X, date, s, T, H, every, sectors, cols, opts = args
    with threadpool_limits(1):
        n = X.shape[1]
        book = contract_specs(sectors, cols, H)
        spot0 = np.full(n, 100.0)
        fut = X[s: s + H]
        S = spot0 * np.exp(np.vstack([np.zeros(n), np.cumsum(fut, axis=0)]))
        realised = fut.T @ fut / H * TRADING_DAYS        # evaluation only
        mkt = Market(spot0, R, 0.0)
        ref = np.array([price(c, mkt, realised) for c in book])
        mats = {e: [[] for _ in book] for e in ESTS}
        for d in range(0, H, every):
            rem = H - d
            live = [Contract(c.kind, c.assets, rem * DT, c.strike, c.weights, family=c.family) for c in book]
            w = Workspace(X[s + d - T: s + d].copy(), live, Market(S[d].copy(), R, 0.0), rem, opts)
            for e in ESTS:
                est = estimate(e, w)
                for i in range(len(book)):
                    mats[e][i].append(est.for_contract(i) * TRADING_DAYS)
        owner, rows = np.arange(H) // every, []
        for i, c in enumerate(book):
            pay = float(payoff(c, S[-1]))
            for e in ESTS:
                D = delta_path(c, S, mats[e][i], owner, R, 0.0, DT)
                row = {"date": date, "contract": i, "family": c.family, "estimator": e,
                       "price_error": price(c, mkt, mats[e][i][0]) - ref[i], "reference": ref[i]}
                for f in (1, 5):
                    p, fv, to = hedge_pnl(S[:, c.idx], hold_between_rebalances(D, f), ref[i], pay, R, 0.0, DT)
                    row.update({f"pnl_{f}": p, f"fv_turnover_{f}": fv, f"turnover_{f}": to})
                rows.append(row)
    return pd.DataFrame(rows)


def _panel(d, e, col):
    return d[d.estimator == e].pivot(index="date", columns="contract", values=col).sort_index()


def _compare(d, a, b, metric, kw, bps=0.0):
    out = []
    for e in (a, b):
        x = _panel(d, e, "price_error") if metric == "pricing" else (
            _panel(d, e, "pnl_1") - bps * 1e-4 * _panel(d, e, "fv_turnover_1"))
        fam = d.drop_duplicates("contract").set_index("contract")["family"]
        out.append((x**2).T.groupby(fam).mean().T.to_numpy())          # date x family mean squared error
    return {"a": a, "b": b, "metric": metric, "cost_bps": bps, **block_log_ratio(out[0], out[1], **kw)}


def run_historical(config, download=False, sample=False, prices=None) -> int:
    from ..data.historical import clean_prices, load_csv, load_prices
    cfg = load_config(config)
    if sample:
        from ..data.sample import load_sample
        px, meta = load_sample()
        sectors, name = meta["sectors"], "historical_sample"
        src = {"source": "bundled SYNTHETIC sample", **{k: meta[k] for k in ("generator", "seed")}}
        periods = {"development": ["2016-01-01", "2017-06-30"], "validation": ["2017-07-01", "2018-12-31"],
                   "test": ["2019-01-01", "2020-12-31"]}
    else:
        px, src = load_csv(prices) if prices else load_prices(cfg, download)
        sectors = {t: s for s, ts in cfg["universe"].items() for t in ts}
        px = px[[c for c in px.columns if c in sectors]]
        if px.shape[1] < 10:
            raise RuntimeError("fewer than 10 price columns match the configured universe")
        name, periods = cfg["name"], cfg["periods"]
    P = Paths(name).make()
    px, quality = clean_prices(px, cfg["max_missing"])
    write_json(P.meta / "data_quality.json", {"source": src, "checks": quality, "universe": sectors})
    ret = np.log(px).diff().dropna()
    X, dates, cols = ret.to_numpy(), ret.index, list(ret.columns)
    T, H = cfg["window"], cfg["horizon"]

    # options and candidates come from the simulation study's validation split, never from this test period
    sel_file = Paths("research").meta / "selection.json"
    sel = json.loads(sel_file.read_text()) if sel_file.exists() else {
        "options": DEFAULTS, "strongest_conventional": "nls", "derivative_specific": "ds_combined"}
    starts = [s for s in range(T, len(X) - H + 1, cfg["step"])]
    t0 = time.perf_counter()
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[v] = "1"
    jobs = [(X[s - T: s + H], dates[s], T, T, H, cfg["reestimate_every"], sectors, cols, sel["options"]) for s in starts]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        df = pd.concat(ex.map(_one, jobs, chunksize=4), ignore_index=True)
    df["period"] = None
    ends = {dates[s]: dates[s + H - 1] for s in starts}
    for k, (a, b) in periods.items():       # the whole option life must fall inside the period
        a, b = pd.Timestamp(str(a)), pd.Timestamp(str(b))
        df.loc[(df.date >= a) & (df.date.map(ends) <= b), "period"] = k
    df.to_parquet(P.raw / "walk_forward.parquet")

    # benchmark choice on the validation period, then one evaluation on the test period
    val = df[df.period == "validation"]
    fam_mse = (val.assign(sq=val.price_error**2).groupby(["estimator", "family"])["sq"].mean())
    score = (0.5 * np.log(fam_mse)).groupby("estimator").mean().sort_values()
    conv = score[["sample", "lw_identity", "lw_cc", "nls", "ewma", "dcc", "factor_pca", "direct_garch", "rmt_clip",
                  "factor_mp"]].idxmin()
    ds = score[["ds_price", "ds_price_cv", "ds_hedge", "ds_combined", "ds_book"]].idxmin()
    prot = {"frozen_utc": now(), "derivative_specific": ds, "strongest_conventional": conv, "options": sel["options"],
            "primary": f"{ds} vs lw_cc and vs {conv}: pricing-unit forecast error, test period, circular block bootstrap",
            "block_dates": cfg["analysis"]["block_dates"], "periods": periods,
            "note": "all periods are computed in one pass; selection reads the validation period only"}
    f = write_json(P.meta / "protocol.json", prot)
    prot_hash = hashlib.sha256(f.read_bytes()).hexdigest()

    kw = {"block": cfg["analysis"]["block_dates"], "draws": cfg["analysis"]["bootstrap_draws"],
          "margin": cfg["analysis"]["margin"]}
    test = df[df.period == "test"]
    pairs = [(ds, "lw_cc"), (ds, conv), ("abl_111", conv), ("abl_111", "lw_cc"), ("abl_010", "abl_000"),
             ("abl_100", "abl_000"), ("abl_001", "abl_000"), ("kalman_factor", "ewma"), ("kalman_factor", "dcc"),
             ("sample", "lw_cc")]
    rows = [_compare(test, a, b, m, kw) for m in ("pricing", "hedging") for a, b in dict.fromkeys(pairs) if a != b]
    rows += [_compare(test, a, b, "hedging", kw, bps) for bps in (5.0, 10.0) for a, b in dict.fromkeys(pairs[:2]) if a != b]
    c = pd.DataFrame(rows)
    c["p_holm"] = holm(c.p_improve)
    c.to_csv(P.tables / "comparisons.csv", index=False)
    summ = []
    for (per, e, fam), g in df.dropna(subset=["period"]).groupby(["period", "estimator", "family"]):
        for bps in (0.0, 5.0, 10.0):
            p = g.pnl_1 - bps * 1e-4 * g.fv_turnover_1
            summ.append({"period": per, "estimator": e, "label": labels()[e], "family": fam, "cost_bps": bps,
                         "price_rmse": np.sqrt(np.mean(g.price_error**2)), "price_bias": g.price_error.mean(),
                         "hedge_mean": p.mean(), "hedge_sd": p.std(), "hedge_rmse": np.sqrt(np.mean(p**2)),
                         "expected_shortfall_95": expected_shortfall(p), "turnover": g.turnover_1.mean(),
                         "cost": bps * 1e-4 * g.fv_turnover_1.mean(), "dates": g.date.nunique()})
    pd.DataFrame(summ).to_csv(P.tables / "summary.csv", index=False)
    score.rename("mean_log_rmse").reset_index().to_csv(P.tables / "validation_ranking.csv", index=False)
    write_json(P.meta / "run.json", {
        "run": name, "finished_utc": now(), "wall_seconds": time.perf_counter() - t0, "config": {k: v for k, v in cfg.items()},
        "data": src, "returns": {"rows": len(X), "assets": len(cols), "first": str(dates[0].date()), "last": str(dates[-1].date())},
        "start_dates": len(starts), "dates_by_period": df.groupby("period").date.nunique().to_dict(), "protocol_sha256": prot_hash,
        "random_seeds": {"bootstrap": 0}, "source_sha256": source_hash(), "environment": environment(),
        "labels": "contracts are synthetic; no market option prices were used"})
    print(c[["metric", "cost_bps", "a", "b", "pct", "pct_lo", "pct_hi", "p_improve", "p_holm"]].to_string(float_format="%.4f"))
    print("selected on validation:", ds, "| strongest conventional:", conv)
    return 0
