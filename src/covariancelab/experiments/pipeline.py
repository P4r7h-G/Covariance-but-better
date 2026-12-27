"""Validation selection, frozen protocol and the sealed test run."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..config import Paths, cells, now, write_json
from ..covariance.registry import DEFAULTS, REGISTRY
from .runner import load, run_split

FAMILIES = ["exchange_within", "exchange_across", "spread", "basket_equal", "basket_concentrated"]
HEDGE_BASE = ["sample", "lw_cc", "nls", "factor_pca", "ewma", "dcc", "direct_garch", "kalman_factor", "ds_combined",
              "abl_111"]
VARIANTS = {
    "ewma_lambda": ("ewma", [0.94, 0.97, 0.99]),
    "combined_alpha": ("ds_combined", [0.25, 0.5, 0.75]),
    "kalman_block": ("kalman_factor", [1, 5, 10]),
}


def variant_names() -> dict[str, dict[str, object]]:
    return {o: {(base if v == DEFAULTS[o] else f"{base}@{o}={v}"): v for v in vals}
            for o, (base, vals) in VARIANTS.items()}


def validation_estimators() -> list[str]:
    extra = [n for d in variant_names().values() for n in d if "@" in n]
    return list(REGISTRY) + extra


def pooled_score(df: pd.DataFrame, families=FAMILIES, value="sq_err") -> pd.Series:
    """Equal-weight mean over cells and families of log RMSE, per estimator."""
    d = df[df.family.isin(families)]
    m = d.groupby(["stage", "regime", "n", "T", "H", "m", "family", "estimator"])[value].mean()
    return (0.5 * np.log(m)).groupby("estimator").mean().sort_values()


def run_validation(cfg: dict, P: Paths) -> dict:
    only = [c for c in cells(cfg) if c.stage == "core"]
    run_split(cfg, "validation", validation_estimators(), HEDGE_BASE, {}, P, only=only)
    score = pooled_score(load(P, "validation", "pricing"))
    opts = {}
    for o, names in variant_names().items():
        opts[o] = names[score[list(names)].idxmin()]
    group = lambda g: [k for k, v in REGISTRY.items() if v["group"] in g]
    pick = lambda names: str(score[names].idxmin())
    ew = {n for d in variant_names().values() for n in d}
    pool = [n for n in group(("conventional", "rmt")) if n not in ew]
    best_ewma = min(variant_names()["ewma_lambda"], key=lambda n: score[n])
    conv = pick(pool + [best_ewma]).split("@")[0]
    ds_pool = [n for n in group(("derivative",)) if n != "ds_combined"]
    best_comb = min(variant_names()["combined_alpha"], key=lambda n: score[n])
    sel = {"recorded_utc": now(), "data": "validation split, core stage", "criterion": "mean log pricing RMSE",
           "options": {**DEFAULTS, **opts}, "strongest_conventional": conv,
           "derivative_specific": pick(ds_pool + [best_comb]).split("@")[0],
           "best_individual_component": pick(["abl_100", "abl_010", "abl_001"])}
    t = score.rename("mean_log_rmse").reset_index()
    t["pct_vs_lw_cc"] = np.expm1(t.mean_log_rmse - score["lw_cc"])
    t.to_csv(P.tables / "validation_ranking.csv", index=False)
    write_json(P.meta / "selection.json", sel)
    return sel


def build_protocol(cfg: dict, sel: dict) -> dict:
    ds, conv, best = sel["derivative_specific"], sel["strongest_conventional"], sel["best_individual_component"]
    dyn = ["tv_factor_vol", "corr_switch", "shock"]
    sec = [
        {"id": "S1", "claim": "RMT alone improves pricing", "a": "abl_100", "b": "abl_000"},
        {"id": "S2", "claim": "Kalman alone improves pricing", "a": "abl_010", "b": "abl_000"},
        {"id": "S3", "claim": "Derivative weighting alone improves pricing (factor target)", "a": "abl_001", "b": "abl_000"},
        {"id": "S4", "claim": "Full pipeline beats best single component", "a": "abl_111", "b": best},
        {"id": "S5", "claim": "Full pipeline beats strongest conventional", "a": "abl_111", "b": conv},
        {"id": "S6", "claim": "Kalman factor model beats EWMA in dynamic regimes", "a": "kalman_factor", "b": "ewma", "regimes": dyn},
        {"id": "S7", "claim": "Kalman factor model beats DCC-GARCH in dynamic regimes", "a": "kalman_factor", "b": "dcc", "regimes": dyn},
        {"id": "S8", "claim": "Hedge-sensitive beats price-sensitive intensity", "a": "ds_hedge", "b": "ds_price"},
        {"id": "S9", "claim": "Direct GARCH beats DCC-GARCH in dynamic regimes", "a": "direct_garch", "b": "dcc", "regimes": dyn},
        {"id": "S10", "claim": "Derivative-specific lowers hedging RMSE vs Ledoit-Wolf", "a": ds, "b": "lw_cc", "metric": "hedging"},
        {"id": "S11", "claim": "Derivative-specific lowers hedging RMSE vs strongest conventional", "a": ds, "b": conv, "metric": "hedging"},
        {"id": "S12", "claim": "Full pipeline lowers hedging RMSE vs strongest conventional", "a": "abl_111", "b": conv, "metric": "hedging"},
    ]
    return {
        "title": "CovarianceLab confirmatory protocol", "run": cfg["name"], "frozen_utc": now(),
        "primary_hypothesis": f"Derivative-specific shrinkage ({ds}) has lower pricing RMSE than BOTH Ledoit-Wolf "
                              f"constant-correlation shrinkage (lw_cc) and the strongest conventional estimator ({conv}).",
        "primary_comparisons": [{"id": "P1", "a": ds, "b": "lw_cc"}, {"id": "P2", "a": ds, "b": conv}],
        "primary_metric": "log ratio of pricing RMSE against independent reference prices, averaged with equal weight "
                          "over core cells and payoff families",
        "families": FAMILIES, "excluded_families": {"call": "negative control: target preserves variances",
                                                    "worst_of": "optional extension, exploratory"},
        "primary_cells": "stage == core", "practical_threshold": cfg["analysis"]["margin"],
        "test": "paired bootstrap of replicates within cells; one-sided alpha = 0.05 for each comparison. Both must "
                "pass (intersection-union), so no multiplicity correction is needed for the primary claim.",
        "decision_rule": {"supported": "both p_improve < 0.05 and both point improvements >= threshold",
                          "small": "both p_improve < 0.05 but at least one improvement below threshold",
                          "not supported": "otherwise"},
        "secondary": sec, "secondary_correction": "Holm across all secondary comparisons, alpha = 0.05",
        "equivalence": "TOST within +/- threshold reported for every comparison; non-rejection is not equivalence",
        "sensitivity": ["each regime left out in turn", "results by regime, N and family"],
        "hedging_metric": "RMSE of terminal hedging P&L, daily rebalancing, zero cost, core cells, "
                          "families as above, identical paths and premiums",
        "selection": sel, "replications": cfg["replications"], "master_seed": cfg["master_seed"],
        "bootstrap_draws": cfg["analysis"]["bootstrap_draws"],
        "exploratory": "everything not listed above, including windows and contracts stages",
    }


def freeze_protocol(cfg: dict, P: Paths, sel: dict) -> str:
    """Write the protocol once. An existing protocol is never overwritten."""
    f, rec = P.meta / "protocol.json", P.meta / "protocol_seal.json"
    if not f.exists():
        if (P.raw / "test").exists() and any((P.raw / "test").iterdir()):
            raise RuntimeError("test results exist without a frozen protocol; refusing to write one afterwards")
        write_json(f, build_protocol(cfg, sel))
        write_json(rec, {"file": "protocol.json", "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                         "sealed_utc": now()})
    return verify_protocol(P)


def verify_protocol(P: Paths) -> str:
    seal = json.loads((P.meta / "protocol_seal.json").read_text())
    h = hashlib.sha256((P.meta / "protocol.json").read_bytes()).hexdigest()
    if h != seal["sha256"]:
        raise RuntimeError("protocol.json was changed after it was sealed")
    return h


def run_test(cfg: dict, P: Paths) -> dict:
    """Single evaluation of the sealed test split. Interrupted runs resume; finished runs are not repeated."""
    h = verify_protocol(P)
    prot = json.loads((P.meta / "protocol.json").read_text())
    sel = prot["selection"]
    log = P.meta / "test_access_log.json"
    entries = json.loads(log.read_text()) if log.exists() else []
    entries.append({"utc": now(), "protocol_sha256": h})
    write_json(log, entries)
    hedge = list(dict.fromkeys([*HEDGE_BASE, sel["strongest_conventional"], sel["derivative_specific"]]))
    return run_split(cfg, "test", list(REGISTRY), hedge, sel["options"], P)
