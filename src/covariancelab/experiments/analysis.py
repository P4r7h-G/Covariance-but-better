"""Turn sealed-test results into tables. Nothing here changes estimators or protocol."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..config import Paths, now, write_json
from ..covariance.registry import ABLATION, REGISTRY, labels
from ..evaluation.inference import expected_shortfall, holm, paired_bootstrap
from ..simulation import DYNAMIC_REGIMES
from .pipeline import FAMILIES, pooled_score, verify_protocol
from .runner import load

COSTS = (0.0, 5.0, 10.0, 25.0)     # basis points per unit traded value
SHOW = ["pct", "pct_lo", "pct_hi"]


def _hedge_sq(h: pd.DataFrame, bps: float, rebalance: int) -> pd.DataFrame:
    d = h[h.rebalance == rebalance].copy()
    d["pnl"] = d.pnl0 - bps * 1e-4 * d.fv_turnover
    d["sq_err"] = d.pnl**2
    return d


def verdict(rows: list[dict], margin: float) -> str:
    if not all(r["p_improve"] < 0.05 for r in rows):
        return "not supported"
    return "supported" if all(-r["pct"] >= margin for r in rows) else "small"


def analyse(cfg: dict, P: Paths) -> dict:
    h = verify_protocol(P)
    prot = json.loads((P.meta / "protocol.json").read_text())
    margin, draws = prot["practical_threshold"], prot["bootstrap_draws"]
    kw = {"draws": draws, "margin": margin}
    sel = prot["selection"]
    ds, conv = sel["derivative_specific"], sel["strongest_conventional"]
    pr, mx, dg, hd = (load(P, "test", t) for t in ("pricing", "matrix", "diagnostics", "hedging"))
    core = pr[pr.stage == "core"]
    lab = labels()
    save = lambda df, name: df.to_csv(P.tables / f"{name}.csv", index=False)

    # ---- confirmatory -----------------------------------------------------------------
    prim = [{"id": c["id"], **paired_bootstrap(core, c["a"], c["b"], FAMILIES, **kw)} for c in prot["primary_comparisons"]]
    save(pd.DataFrame(prim), "primary")
    hd0 = _hedge_sq(hd, 0.0, 1)
    sec = []
    for c in prot["secondary"]:
        d = hd0 if c.get("metric") == "hedging" else core
        if c.get("regimes"):
            d = d[d.regime.isin(c["regimes"])]
        if not len(d):
            continue
        sec.append({"id": c["id"], "claim": c["claim"], "metric": c.get("metric", "pricing"),
                    **paired_bootstrap(d, c["a"], c["b"], FAMILIES, **kw)})
    sec = pd.DataFrame(sec)
    sec["p_holm"] = holm(sec.p_improve)
    sec["outcome"] = np.where(sec.p_holm < 0.05, np.where(-sec.pct >= margin, "improves (practical)", "improves (small)"),
                              np.where(sec.pct_lo > 0, np.where(sec.p_equivalence < 0.05, "worse (within margin)", "worse"),
                                       np.where(sec.p_equivalence < 0.05, "equivalent within margin", "not established")))
    save(sec, "secondary")

    # ---- pre-specified sensitivity -------------------------------------------------------
    rows = []
    for c in prot["primary_comparisons"]:
        for r in core.regime.unique():
            rows.append({"cut": "without_regime", "level": r,
                         **paired_bootstrap(core[core.regime != r], c["a"], c["b"], FAMILIES, **kw)})
        for col in ("regime", "n"):
            for v, g in core.groupby(col):
                rows.append({"cut": col, "level": v, **paired_bootstrap(g, c["a"], c["b"], FAMILIES, **kw)})
        for f in [*FAMILIES, "worst_of"]:
            rows.append({"cut": "family", "level": f, **paired_bootstrap(core, c["a"], c["b"], [f], **kw)})
        for stage, cols in (("windows", ["T"]), ("contracts", ["H", "m"])):
            for v, g in pr[pr.stage == stage].groupby(cols):
                rows.append({"cut": stage, "level": ",".join(f"{a}={b:g}" for a, b in zip(cols, v)),
                             **paired_bootstrap(g, c["a"], c["b"], FAMILIES, **kw)})
    save(pd.DataFrame(rows), "sensitivity")

    # ---- all estimators ---------------------------------------------------------------------
    score = pooled_score(core)
    rows = []
    for e in [x for x in REGISTRY if x in score.index]:
        for b in dict.fromkeys(["lw_cc", conv]):
            if e != b:
                rows.append({**paired_bootstrap(core, e, b, FAMILIES, **kw), "label": lab[e], "group": REGISTRY[e]["group"], "scope": "all"})
    st = core[~core.regime.isin(DYNAMIC_REGIMES)]
    for e in ("oracle_lambda_price", "oracle_lambda_frob", ds):      # same scope, so the oracle gap is like for like
        rows.append({**paired_bootstrap(st, e, "lw_cc", FAMILIES, **kw), "label": lab[e] + " (static regimes)",
                     "group": "ORACLE" if "oracle" in e else REGISTRY[e]["group"], "scope": "static"})
    save(pd.DataFrame(rows), "all_estimators")
    save(pd.concat([pooled_score(g).rename("mean_log_rmse").reset_index().assign(regime=r) for r, g in core.groupby("regime")]),
         "score_by_regime")
    summ = pr.groupby(["stage", "regime", "n", "T", "H", "m", "family", "estimator"]).agg(
        bias=("err", "mean"), mae=("abs_err", "mean"), mse=("sq_err", "mean"), rel_mae=("rel_abs_err", "mean"),
        first_order_mse=("first_order_sq", "mean"), nonlinear_mse=("nonlinear_sq", "mean"),
        var_bias=("var_err", "mean"), var_mse=("var_sq", "mean"), delta_mse=("delta_sq", "mean"),
        lambda_mean=("lambda", "mean"), lambda_sd=("lambda", "std"), replicates=("rep", "nunique")).reset_index()
    summ["rmse"] = np.sqrt(summ.mse)
    save(summ, "pricing_summary")

    # ---- covariance losses ----------------------------------------------------------------------
    ms = mx.replace([np.inf], np.nan).groupby(["stage", "regime", "n", "T", "estimator"]).agg(
        frobenius=("frob_rel", "mean"), stein=("stein", "mean"), log_score=("log_score", "mean"),
        condition_median=("condition", "median"), min_eig_rel=("min_eig_rel", "min")).reset_index()
    save(ms, "covariance_losses")
    c = ms[ms.stage == "core"]
    piv = c.pivot_table(index=["regime", "n"], columns="estimator", values="frobenius")
    cov_rank = pd.DataFrame({"frobenius_vs_lw_cc_pct": np.expm1((0.5 * np.log(piv)).sub(0.5 * np.log(piv["lw_cc"]), axis=0).mean()),
                             "pricing_vs_lw_cc_pct": np.expm1(score - score["lw_cc"])}).dropna().reset_index(names="estimator")
    cov_rank = cov_rank[~cov_rank.estimator.str.contains("oracle")]     # oracles exist in static regimes only: not comparable here
    save(cov_rank, "frobenius_vs_pricing")

    # ---- ablation ----------------------------------------------------------------------------------
    rows = []
    for metric, d in (("pricing", core), ("hedging", hd0)):
        have = set(d.estimator)
        for e, l in ABLATION.items():
            if e != "abl_000" and e in have and "abl_000" in have:
                rows.append({"metric": metric, "components": l, **paired_bootstrap(d, e, "abl_000", FAMILIES, **kw)})
        if metric == "pricing":
            for scope, g in (("static", st), ("dynamic", core[core.regime.isin(DYNAMIC_REGIMES)])):
                if len(g):
                    rows += [{"metric": f"pricing_{scope}", "components": l, **paired_bootstrap(g, e, "abl_000", FAMILIES, **kw)}
                             for e, l in ABLATION.items() if e != "abl_000"]
    save(pd.DataFrame(rows), "ablation")

    # ---- what explains the gain? (exploratory, static regimes) ---------------------------------------
    keys = ["regime", "n", "family"]
    pv = st[st.family.isin(FAMILIES)].pivot_table(index=keys, columns="estimator", values="sq_err")
    ex = dg[(dg.stage == "core") & dg.family.isin(FAMILIES) & ~dg.regime.isin(DYNAMIC_REGIMES)].groupby(keys).agg(
        eff_directions=("eff_directions", "mean"), error_sd=("error_sd_first_order", "mean"), price=("price", "mean"),
        lambda_price_oracle=("lambda_price_oracle", "mean"), lambda_frob_oracle=("lambda_frob_oracle", "mean"))
    ex["gain_pct"] = np.expm1(0.5 * np.log(pv[ds] / pv["lw_cc"]))
    ex["oracle_gain_pct"] = np.expm1(0.5 * np.log(pv["oracle_lambda_price"] / pv["lw_cc"]))
    lw = st[(st.estimator == "lw_cc") & st.family.isin(FAMILIES)].groupby(keys)["lambda"].mean()
    ex["lw_lambda"] = lw
    ex["intensity_gap"] = ex.lambda_price_oracle - ex.lw_lambda
    ex["relative_error_sd"] = ex.error_sd / ex.price
    ex = ex.reset_index()
    save(ex, "explanation_cells")
    y = np.log1p(ex.gain_pct)
    z = lambda s: (s - s.mean()) / s.std()
    X = pd.DataFrame({"log_eff_directions": z(np.log(ex.eff_directions)), "relative_error_sd": z(ex.relative_error_sd),
                      "abs_intensity_gap": z(ex.intensity_gap.abs())})
    rows = []
    for name, cols in {"concentration only": ["log_eff_directions"], "error size only": ["relative_error_sd"],
                       "intensity gap only": ["abs_intensity_gap"], "all": list(X)}.items():
        f = sm.OLS(y, sm.add_constant(X[cols])).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ex.regime)[0]})
        for k in cols:
            rows.append({"model": name, "term": k, "coef_per_sd": f.params[k], "se_clustered": f.bse[k],
                         "r2": f.rsquared, "cells": len(ex), "clusters": ex.regime.nunique()})
    save(pd.DataFrame(rows), "explanation_regressions")

    # ---- first-order (delta-method) accuracy ------------------------------------------------------------
    d = core[core.estimator.isin(["sample", "lw_cc", ds, conv]) & core.family.isin([*FAMILIES, "call"])]
    fo = d.groupby(["family", "estimator"]).agg(actual=("sq_err", "mean"), first=("first_order_sq", "mean"),
                                                resid=("nonlinear_sq", "mean")).pow(0.5).reset_index()
    fo["residual_share"] = fo.resid / fo.actual
    save(fo.rename(columns={"actual": "actual_rmse", "first": "first_order_rmse", "resid": "residual_rmse"}), "first_order")

    # ---- hedging --------------------------------------------------------------------------------------------
    rows, cmp_ = [], []
    for f in (1, 5):
        for b in COSTS:
            d = _hedge_sq(hd, b, f)
            cost = b * 1e-4
            g = d.groupby(["regime", "family", "estimator"])
            t = g.agg(mean_pnl=("pnl", "mean"), sd_pnl=("pnl", "std"), mse=("sq_err", "mean"), turnover=("turnover", "mean"),
                      paths=("pnl", "size")).reset_index()
            t["expected_shortfall_95"] = g["pnl"].apply(expected_shortfall).to_numpy()
            t["rmse"], t["mean_cost"] = np.sqrt(t.mse), cost * g["fv_turnover"].mean().to_numpy()
            rows.append(t.assign(rebalance=f, cost_bps=b))
            for e in [x for x in hd.estimator.unique() if x not in ("lw_cc", "oracle_cov")]:
                cmp_.append({"rebalance": f, "cost_bps": b, "scope": "all", **paired_bootstrap(d, e, "lw_cc", FAMILIES, **kw)})
            cmp_.append({"rebalance": f, "cost_bps": b, "scope": "all", **paired_bootstrap(d, "oracle_cov", "lw_cc", FAMILIES, **kw)})
            for r, gg in d.groupby("regime"):
                cmp_.append({"rebalance": f, "cost_bps": b, "scope": r, **paired_bootstrap(gg, ds, "lw_cc", FAMILIES, **kw)})
                if conv != "lw_cc":
                    cmp_.append({"rebalance": f, "cost_bps": b, "scope": r, **paired_bootstrap(gg, ds, conv, FAMILIES, **kw)})
            if conv != "lw_cc":
                cmp_.append({"rebalance": f, "cost_bps": b, "scope": "all", **paired_bootstrap(d, ds, conv, FAMILIES, **kw)})
    hs = pd.concat(rows, ignore_index=True)
    save(hs, "hedging_summary")
    cmp_ = pd.DataFrame(cmp_)
    save(cmp_, "hedging_comparisons")
    keep = list(dict.fromkeys([ds, "lw_cc", conv, "abl_111", "oracle_cov"]))
    small = hd[(hd.rebalance == 1) & hd.estimator.isin(keep)][["regime", "n", "rep", "estimator", "family", "pnl0", "fv_turnover"]]
    small.astype({"pnl0": "float32", "fv_turnover": "float32"}).to_parquet(P.tables / "hedging_paths.parquet", index=False)
    ps, hsq = pooled_score(core), pooled_score(hd0.assign(stage="core"))
    j = pd.DataFrame({"pricing_vs_lw_cc_pct": np.expm1(ps - ps["lw_cc"]), "hedging_vs_lw_cc_pct": np.expm1(hsq - hsq["lw_cc"])}
                     ).dropna().reset_index(names="estimator")
    save(j, "pricing_vs_hedging")

    out = {"analysed_utc": now(), "protocol_sha256": h, "primary_verdict": verdict(prim, margin),
           "derivative_specific": ds, "strongest_conventional": conv,
           "best_estimator_on_test_exploratory": str(score.drop([x for x in score.index if "oracle" in x]).idxmin()),
           "pricing_hedging_rank_correlation": float(j.iloc[:, 1].corr(j.iloc[:, 2], method="spearman")),
           "tables": sorted(p.name for p in P.tables.glob("*.csv"))}
    write_json(P.meta / "analysis.json", out)
    print(pd.DataFrame(prim)[["id", "a", "b", *SHOW, "p_improve", "p_practical"]].to_string())
    print("primary verdict:", out["primary_verdict"])
    print(sec[["id", "claim", *SHOW, "p_holm", "outcome"]].to_string())
    return out
