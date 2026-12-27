"""Turn stored variance estimates into pricing, forecasting and hedging results with replicate-bootstrap intervals.

Cells of one replicate share random numbers, so a replicate is resampled as a whole: the same bootstrap weights
apply to every cell, contract and estimator. Contracts and cells are never treated as independent observations.

Units: price errors in basis points (bp) of spot; ``vol_pts`` = price error / vega, in points of spread volatility.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Paths, now, write_json
from ..derivatives.analytic import margrabe
from ..evaluation.inference import expected_shortfall
from .estimators import CANDIDATES, DIRECT, EWMAS, IDENTICAL, LABELS, MATRIX
from .run import CELL_COLS, DT, Q, load, load_cells
from .theory import MISHEDGE, delta_method_moments, price_derivatives

MONEYNESS = {"0.95": 0.95, "atm": 1.0, "1.05": 1.05, "z-1": -1.0, "z+1": 1.0}     # z = in standard deviations of log ratio
SMALL_TIME_VALUE_BP = 1.0
COSTS = (0.0, 2.0, 5.0, 10.0)


@dataclass
class Data:
    cells: pd.DataFrame          # index = position on axis 0
    est: list[str]
    v: np.ndarray                # cell x replicate x estimator, annualised
    vm: np.ndarray               # same, with sample volatilities
    true: np.ndarray             # cell x replicate

    def ix(self, names):
        return [self.est.index(n) for n in names]

    def where(self, **kw) -> np.ndarray:
        """Boolean cell mask; values may be scalars or lists."""
        m = np.ones(len(self.cells), bool)
        for k, x in kw.items():
            m &= self.cells[k].isin(x if isinstance(x, (list, tuple, set)) else [x]).to_numpy()
        return m


def get_data(cfg: dict, tag: str) -> Data:
    df = load(cfg, tag, "variance")
    c = load_cells(cfg, tag)
    names = sorted(df.estimator.cat.categories)
    df = df.sort_values(["cell", "rep", "estimator"], kind="stable")
    C, E = len(c), len(names)
    n = len(df) // (C * E)
    if len(df) != C * E * n:
        raise ValueError("incomplete variance results")
    sh = (C, n, E)
    v, vm = df.v.to_numpy().reshape(sh), df.v_match.to_numpy().reshape(sh).copy()
    # Direct estimators have no separate volatilities, so both readings agree by definition. This also repairs the
    # stored v_match of the first development and validation runs, which was misordered (development log, entry 2).
    same = [i for i, e in enumerate(names) if e in DIRECT or e in CANDIDATES]
    vm[..., same] = v[..., same]
    return Data(c.reset_index(drop=True), names, v, vm,
                df.v_true.to_numpy().reshape(sh)[:, :, 0])


def forwards(key: str, true: np.ndarray, tau: np.ndarray):
    m = MONEYNESS[key]
    return 100.0 * (np.exp(m * np.sqrt(true * tau)) if key.startswith("z") else m * np.ones_like(true))


def price_errors(D: Data, key: str = "atm", matched: bool = False):
    """(error, reference price, time value, vega) in bp of spot; vega per unit of spread volatility."""
    tau = (D.cells.H.to_numpy() * DT)[:, None]
    F1 = forwards(key, D.true, tau)
    V = D.vm if matched else D.v
    ref = margrabe(F1, 100.0, D.true, tau, Q, Q)
    err = margrabe(F1[..., None], 100.0, V, tau[..., None], Q, Q) - ref[..., None]
    disc = np.exp(-Q * tau)
    _, c1, _ = price_derivatives(F1, 100.0, D.true, tau)
    vega = disc * c1 * 2 * np.sqrt(D.true)
    return err * 100, ref * 100, (ref - disc * np.maximum(F1 - 100.0, 0)) * 100, vega * 100


def summarise_cells(D: Data, matched: bool = False, keys=tuple(MONEYNESS)) -> pd.DataFrame:
    out = []
    le = np.log((D.vm if matched else D.v) / D.true[..., None])
    for key in keys:
        err, ref, tv, vega = price_errors(D, key, matched)
        n = err.shape[1]
        small = tv.mean(1) < SMALL_TIME_VALUE_BP
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            volp = np.where(small[:, None, None], 0.0, 100 * err / vega[..., None])
        for j, e in enumerate(D.est):
            x = err[..., j]
            f = D.cells[CELL_COLS].copy()
            f["estimator"], f["moneyness"], f["reading"] = e, key, "sample_vols" if matched else "native"
            f["ref_bp"], f["time_value_bp"], f["percent_unreliable"] = ref.mean(1), tv.mean(1), small
            f["bias_bp"], f["sd_bp"] = x.mean(1), x.std(1, ddof=1)
            f["rmse_bp"], f["mae_bp"] = np.sqrt((x**2).mean(1)), np.abs(x).mean(1)
            f["bias_share"] = x.mean(1) ** 2 / np.maximum((x**2).mean(1), 1e-300)
            f["rmse_se_bp"] = (x**2).std(1, ddof=1) / np.sqrt(n) / (2 * f.rmse_bp)
            f["rel_rmse"] = np.where(small, np.nan, f.rmse_bp / ref.mean(1))
            f["vol_pts_rmse"] = np.where(small, np.nan, np.sqrt((volp[..., j] ** 2).mean(1)))
            f["var_bias_rel"] = (np.exp(le[..., j]) - 1).mean(1)
            f["log_var_rmse"] = np.sqrt((le[..., j] ** 2).mean(1))
            f["qlike"] = (np.exp(-le[..., j]) + le[..., j] - 1).mean(1)
            f["replicates"] = n
            out.append(f)
    return pd.concat(out, ignore_index=True)


def decomposition(D: Data, names) -> pd.DataFrame:
    """Bias-variance split of at-the-money price error, with the second-order delta-method prediction."""
    err, *_ = price_errors(D, "atm")
    tau = D.cells.H.to_numpy() * DT
    rows = []
    for e in names:
        j = D.est.index(e)
        dv = D.v[..., j] - D.true
        t = D.true.mean(1)
        b, var = delta_method_moments(100.0, 100.0, t, tau, dv.mean(1), dv.var(1, ddof=1))
        f = D.cells[CELL_COLS].copy()
        f["estimator"] = e
        f["bias2"], f["variance"] = err[..., j].mean(1) ** 2, err[..., j].var(1, ddof=1)
        f["mse"] = f.bias2 + f.variance
        f["delta_bias2"], f["delta_variance"] = (100 * b) ** 2, 1e4 * var
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


# ---- replicate bootstrap ------------------------------------------------------------------------------------

def weights(n: int, draws: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws) / n


def compare(ea: np.ndarray, eb: np.ndarray, W: np.ndarray, contrast: np.ndarray | None = None,
            pct_ok: np.ndarray | None = None) -> dict:
    """Paired comparison of errors (cell x replicate). Negative values favour a.

    log ratio and absolute difference of RMSE are averaged with equal weight over cells. ``contrast`` optionally
    gives cell weights that sum to zero (difference of average log ratios between two groups of cells). Cells outside
    ``pct_ok`` (option almost worthless apart from intrinsic value) count in the difference but not in the ratio.
    """
    a2, b2 = ea**2, eb**2
    ra, rb = np.sqrt(a2.mean(1)), np.sqrt(b2.mean(1))
    Ba, Bb = np.sqrt(W @ a2.T), np.sqrt(W @ b2.T)              # draws x cells
    k = np.full(len(ra), 1 / len(ra)) if contrast is None else contrast
    ok = np.ones(len(ra), bool) if pct_ok is None else np.asarray(pct_ok)
    d, BD = float((ra - rb) @ k), (Ba - Bb) @ k
    if ok.any():
        kr = k[ok] if ok.all() or contrast is not None else k[ok] / k[ok].sum()
        lr, BL = float(np.log(ra[ok] / rb[ok]) @ kr), np.log(Ba[:, ok] / Bb[:, ok]) @ kr
    else:
        lr, BL = np.nan, np.full(len(BD), np.nan)
    q = lambda x: np.quantile(x, [0.025, 0.05, 0.95, 0.975])
    L, A = q(BL), q(BD)
    B = len(BL)
    if np.all(np.isfinite(BL)):
        # Percentile-bootstrap p-values inverting the exact same bootstrap distribution as the percentile CIs.
        p_a_better = float((np.sum(BL >= 0.0) + 1) / (B + 1))
        p_a_worse = float((np.sum(BL <= 0.0) + 1) / (B + 1))
        p_two_sided = float(min(1.0, 2.0 * min(p_a_better, p_a_worse)))
    else:
        p_a_better = p_a_worse = p_two_sided = float("nan")
    return {"cells": len(ra), "cells_in_pct": int(ok.sum()), "replicates": ea.shape[1], "log_ratio": lr, "log_ratio_se": float(BL.std(ddof=1)),
            "pct": np.expm1(lr), "pct_lo": np.expm1(L[0]), "pct_hi": np.expm1(L[3]), "pct_lo90": np.expm1(L[1]),
            "pct_hi90": np.expm1(L[2]), "diff_bp": d, "diff_se": float(BD.std(ddof=1)), "diff_lo": A[0], "diff_hi": A[3],
            "diff_lo90": A[1], "diff_hi90": A[2], "p_a_better": p_a_better, "p_a_worse": p_a_worse,
            "p_two_sided": p_two_sided, "rmse_a": float(ra.mean()), "rmse_b": float(rb.mean())}


def strongest_direct(rank: pd.Series) -> str:
    return str(rank[[k for k in DIRECT if k in rank.index]].idxmin())


def ranking(D: Data, high: float) -> pd.Series:
    """Selection criterion: mean log at-the-money RMSE over core cells with rho >= ``high``."""
    m = D.where(stage="core") & (D.cells.rho >= high).to_numpy()
    err = price_errors(D, "atm")[0][m]
    return pd.Series(np.log(np.sqrt((err**2).mean(1))).mean(0), index=D.est).sort_values()


def pick(rank: pd.Series) -> dict:
    ew = min(EWMAS, key=lambda l: rank[f"direct_ewma_{l:g}"])
    keep = [k for k in rank.index if not k.startswith(("ewma_", "direct_ewma_")) or k.endswith(f"_{ew:g}")]
    r = rank[keep]
    conv = [k for k in ("sample", "lw_identity", "lw_cc", "nls", "factor_pca", "dcc", f"ewma_{ew:g}")]
    return {"ewma_lambda": ew, "strongest_direct": strongest_direct(r), "strongest_matrix": str(r[conv].idxmin()),
            "candidate": str(r[list(CANDIDATES)].idxmin())}


def main_estimators(sel: dict) -> list[str]:
    ew = f"{sel['ewma_lambda']:g}"
    return ["sample", "lw_identity", "lw_cc", "nls", "factor_pca", f"ewma_{ew}", "dcc", "ds_combined", "ds_price_cv",
            "direct_sample", f"direct_ewma_{ew}", "direct_garch", *CANDIDATES]


def comparisons(D: Data, sel: dict, W: np.ndarray, key: str = "atm", matched: bool = False) -> pd.DataFrame:
    """Every main estimator against the direct sample variance and the strongest direct benchmark, by scope."""
    err, _, tv, _ = price_errors(D, key, matched)
    ok = tv.mean(1) >= SMALL_TIME_VALUE_BP
    c, core = D.cells, D.where(stage="core")
    hi = core & (c.rho >= 0.9).to_numpy()
    scopes = {"core, rho>=0.90": hi, "core, rho<0.90": core & ~hi}
    scopes.update({f"rho={r:g}": core & D.where(rho=r) for r in sorted(c.rho[core].unique())})
    for col in ("structure", "regime", "vr"):
        scopes.update({f"rho>=0.90, {col}={x}": hi & D.where(**{col: x}) for x in c[col][core].unique()})
    for st, col in (("size", "n"), ("window", "T"), ("maturity", "H")):
        s = D.where(stage=st) & (c.rho >= 0.9).to_numpy()
        scopes.update({f"rho>=0.90, {col}={x}": s & D.where(**{col: int(x)}) for x in c[col][s].unique()})
    rows = []
    for name, m in scopes.items():
        for b in dict.fromkeys(["direct_sample", sel["strongest_direct"]]):
            for a in main_estimators(sel):
                if a == b or IDENTICAL.get(a) == b:
                    continue
                r = compare(err[m][..., D.est.index(a)], err[m][..., D.est.index(b)], W, pct_ok=ok[m])
                rows.append({"scope": name, "moneyness": key, "reading": "sample_vols" if matched else "native", "a": a, "b": b,
                             "label": LABELS[a], "same_as": IDENTICAL.get(a, ""), **r})
    return pd.DataFrame(rows)


# ---- hedging --------------------------------------------------------------------------------------------------

def hedge_arrays(cfg: dict, tag: str, rebalance: int = 1):
    h = load(cfg, tag, "hedging")
    h = h[h.rebalance == rebalance].sort_values(["cell", "rep", "estimator"])
    names = sorted(h.estimator.unique())
    ids = np.sort(h.cell.unique())
    n = len(h) // (len(ids) * len(names))
    sh = (len(ids), n, len(names))
    return load_cells(cfg, tag).loc[ids].reset_index(drop=True), names, *(h[k].to_numpy().reshape(sh) for k in
                                                                       ("pnl0", "fv_turnover", "turnover"))


def hedging_tables(cfg: dict, tag: str, sel: dict, W: np.ndarray, D: Data):
    summ, comp, th = [], [], []
    keep = [*main_estimators(sel), "oracle"]
    for f in cfg["hedge"]["rebalance"]:
        c, names, P, FV, TO = hedge_arrays(cfg, tag, f)
        for bps in COSTS:
            X = (P - bps * 1e-4 * FV) * 100                                    # bp of spot
            for e in keep:
                j = names.index(e)
                x = X[..., j]
                g = c[CELL_COLS].copy()
                g["estimator"], g["rebalance"], g["cost_bps"] = e, f, bps
                g["mean_bp"], g["sd_bp"], g["rmse_bp"] = x.mean(1), x.std(1, ddof=1), np.sqrt((x**2).mean(1))
                g["es95_bp"] = [expected_shortfall(y) for y in x]
                g["turnover"], g["cost_bp"] = TO[..., j].mean(1) / 100, bps * 1e-4 * FV[..., j].mean(1) * 100
                summ.append(g)
            for scope, m in {"rho>=0.90": c.rho >= 0.9, "rho<0.90": c.rho < 0.9, **{f"rho={r:g}": c.rho == r for r in c.rho.unique()},
                             **{f"rho>=0.90, regime={r}": (c.rho >= 0.9) & (c.regime == r) for r in c.regime.unique()}}.items():
                m = m.to_numpy()
                for b in dict.fromkeys(["direct_sample", sel["strongest_direct"], "oracle"]):
                    for a in keep:
                        if a == b or IDENTICAL.get(a) == b:
                            continue
                        r = compare(X[m][..., names.index(a)], X[m][..., names.index(b)], W)
                        comp.append({"scope": scope, "rebalance": f, "cost_bps": bps, "a": a, "b": b, **r})
        # theory: RMSE inflation over the oracle hedge = sqrt(1 + n E[e^2] (pi - 3)/pi)
        full = D.cells.reset_index().merge(c, on=CELL_COLS)["index"].to_numpy()
        for e in keep[:-1]:
            le2 = (np.log(D.v[full][..., D.est.index(e)] / D.true[full]) ** 2).mean(1)
            g = c[CELL_COLS].copy()
            g["estimator"], g["rebalance"], g["log_var_rmse"] = e, f, np.sqrt(le2)
            g["predicted_inflation"] = np.sqrt(1 + (c.H / f) * le2 * MISHEDGE / np.pi)
            g["actual_inflation"] = np.sqrt((P[..., names.index(e)] ** 2).mean(1) / (P[..., names.index("oracle")] ** 2).mean(1))
            th.append(g)
    return pd.concat(summ), pd.DataFrame(comp), pd.concat(th)


def analyse(cfg: dict, tag: str, sel: dict | None = None) -> dict:
    """Write all tables for one split. Without ``sel`` the split's own ranking supplies the comparisons."""
    if tag.startswith("confirm") and sel is None:
        raise RuntimeError("confirmation analysis must use the sealed selection")
    P = Paths(cfg["name"]).make()
    T = P.tables / tag
    T.mkdir(parents=True, exist_ok=True)
    D = get_data(cfg, tag)
    rank = ranking(D, cfg["analysis"]["high_rho"])
    own = pick(rank)
    sel = sel or own
    W = weights(D.v.shape[1], cfg["analysis"]["bootstrap_draws"])
    r = rank.rename("mean_log_rmse").reset_index().rename(columns={"index": "estimator"})
    r["label"] = r.estimator.map(LABELS)
    r["pct_vs_direct_sample"] = np.expm1(r.mean_log_rmse - rank["direct_sample"])
    r["same_as"] = r.estimator.map(IDENTICAL).fillna("")
    r.to_csv(T / "ranking.csv", index=False)
    cellt = pd.concat([summarise_cells(D), summarise_cells(D, True, ("atm",))])
    cellt.to_parquet(T / "pricing_cells.parquet", index=False)
    decomposition(D, main_estimators(sel)).to_csv(T / "decomposition.csv", index=False)
    pd.concat([comparisons(D, sel, W, k) for k in MONEYNESS] + [comparisons(D, sel, W, "atm", True)]
              ).to_csv(T / "pricing_comparisons.csv", index=False)
    info = load(cfg, tag, "info").merge(load_cells(cfg, tag).reset_index(), on="cell")
    info.drop(columns=["cell", "rep"]).groupby(CELL_COLS).mean().reset_index().to_csv(T / "intensities.csv", index=False)
    s, c, th = hedging_tables(cfg, tag, sel, W, D)
    s.to_csv(T / "hedging_summary.csv", index=False)
    c.to_csv(T / "hedging_comparisons.csv", index=False)
    th.to_csv(T / "hedging_theory.csv", index=False)
    out = {"tag": tag, "analysed_utc": now(), "replicates": int(D.v.shape[1]), "cells": len(D.cells), "selection_used": sel,
           "own_ranking_choice": own, "status": "CONFIRMATORY" if tag == "confirmation" else "NOT CONFIRMATORY",
           "matrix_estimators": list(MATRIX), "identical_pairs": IDENTICAL}
    write_json(P.meta / f"analysis_{tag}.json", out)
    return out
