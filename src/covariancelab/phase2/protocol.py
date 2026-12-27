"""Pre-registered Phase II protocol: build, seal, rehearse, and (once) confirm.

``draft`` uses development and validation output only. ``confirm`` is the single entry point that can unlock the
confirmation seeds and sealed 2020-2026 pair prices; it refuses to run unless the sealed files match and are
committed to git.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Paths, load_config, now, source_hash, write_json
from ..evaluation.inference import holm
from . import analysis as an
from .estimators import IDENTICAL, LABELS
from .run import run_split

Z90 = 1.6449 + 1.2816                # one-sided 5% test with 90% power
DECISION_FILES = ("simulate.py", "estimators.py", "run.py", "analysis.py", "protocol.py",
                  "theory.py", "pairs.py", "pricing.py", "dcc.py")


def _sha(b: bytes) -> str:
    """SHA-256 after normalising CRLF line endings to LF (audit item m6)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(Path(path).read_bytes())


def _masks(D, prot):
    c = D.cells
    core = D.where(stage="core")
    return core & c.rho.isin(prot["primary_correlations"]).to_numpy(), core & c.rho.isin(prot["reference_correlations"]).to_numpy()


def _dispersion(ea: np.ndarray, eb: np.ndarray, cells: pd.DataFrame, mask: np.ndarray, W: np.ndarray) -> dict:
    """Per-structure, per-regime, per-cell, and leave-one-group-out dispersion (audit item M2)."""
    keep = ("pct", "pct_lo", "pct_hi", "pct_lo90", "pct_hi90", "diff_bp", "diff_lo", "diff_hi",
            "diff_lo90", "diff_hi90", "p_a_better", "p_a_worse", "p_two_sided")
    by_struct = {}
    for st in sorted(cells.structure[mask].unique()):
        g = mask & (cells.structure == st).to_numpy()
        r = an.compare(ea[g], eb[g], W)
        by_struct[str(st)] = {k_: r[k_] for k_ in keep}

    by_reg = {}
    for reg in sorted(cells.regime[mask].unique()):
        g = mask & (cells.regime == reg).to_numpy()
        r = an.compare(ea[g], eb[g], W)
        by_reg[str(reg)] = {k_: r[k_] for k_ in keep}

    # Leave-one-regime-out (LORO) and leave-one-structure-out (LOSO) pooled point ranges
    loro = []
    for reg in sorted(cells.regime[mask].unique()):
        g = mask & (cells.regime != reg).to_numpy()
        if g.any():
            loro.append(an.compare(ea[g], eb[g], W)["pct"])
    loso = []
    for st in sorted(cells.structure[mask].unique()):
        g = mask & (cells.structure != st).to_numpy()
        if g.any():
            loso.append(an.compare(ea[g], eb[g], W)["pct"])

    # Per-cell RMSE dispersion across the masked primary cells
    ra = np.sqrt((ea[mask] ** 2).mean(1))
    rb = np.sqrt((eb[mask] ** 2).mean(1))
    cell_pct = ra / rb - 1.0
    cell_diff = ra - rb
    q25, q50, q75 = np.quantile(cell_pct, [0.25, 0.50, 0.75])
    cell_disp = {
        "n_cells": int(len(cell_pct)),
        "pct_min": float(np.min(cell_pct)),
        "pct_q25": float(q25),
        "pct_median": float(q50),
        "pct_q75": float(q75),
        "pct_max": float(np.max(cell_pct)),
        "pct_iqr": float(q75 - q25),
        "pct_sd": float(np.std(cell_pct, ddof=1)),
        "diff_bp_min": float(np.min(cell_diff)),
        "diff_bp_median": float(np.median(cell_diff)),
        "diff_bp_max": float(np.max(cell_diff)),
        "share_cells_a_better": float(np.mean(cell_pct < 0.0)),
        "share_cells_a_worse": float(np.mean(cell_pct > 0.0)),
        "regimes_a_better": int(sum(1 for v in by_reg.values() if v["pct"] < 0)),
        "regimes_a_worse": int(sum(1 for v in by_reg.values() if v["pct"] > 0)),
        "structures_a_better": int(sum(1 for v in by_struct.values() if v["pct"] < 0)),
        "structures_a_worse": int(sum(1 for v in by_struct.values() if v["pct"] > 0)),
        "loro_pct_range": [float(min(loro)), float(max(loro))] if loro else [],
        "loso_pct_range": [float(min(loso)), float(max(loso))] if loso else [],
    }
    return {"by_structure": by_struct, "by_regime": by_reg, "dispersion": cell_disp}


def _tost_p(ea: np.ndarray, eb: np.ndarray, W: np.ndarray, margin: float) -> float:
    """Percentile-bootstrap TOST p-value matching the 90% percentile CI against [-margin, +margin]."""
    Ba = np.sqrt(W @ (ea ** 2).T)
    Bb = np.sqrt(W @ (eb ** 2).T)
    BL = np.log(Ba / Bb).mean(1)
    B = len(BL)
    p_lo = (np.sum(BL <= np.log1p(-margin)) + 1) / (B + 1)
    p_hi = (np.sum(BL >= np.log1p(margin)) + 1) / (B + 1)
    return float(max(p_lo, p_hi))


def evaluate(D, prot: dict, W: np.ndarray, hedge=None) -> dict:
    """Apply the protocol's tests to one split. The same code serves validation, rehearsal and confirmation."""
    err, ref, tv, _ = an.price_errors(D, "atm")
    hi, lo = _masks(D, prot)
    E = lambda n: err[..., D.est.index(n)]
    p1, p2 = prot["primary"], prot["key_secondary"]
    a, b = p1["a"], p1["b"]
    main = an.compare(E(a)[hi], E(b)[hi], W)
    k = np.where(hi, 1 / hi.sum(), 0) - np.where(lo, 1 / lo.sum(), 0)
    slope = an.compare(E(a), E(b), W, contrast=k)
    A = E(a)[hi]
    share = float(np.mean(A.mean(1) ** 2) / np.mean((A**2).mean(1)))
    disp1 = _dispersion(E(a), E(b), D.cells, hi, W)
    by = disp1["by_structure"]
    h1 = {"absolute": all(r["diff_lo90"] > p1["min_absolute_bp"] for r in by.values()),
          "relative": all(r["pct_lo90"] > p1["min_relative"] for r in by.values()),
          "grows_with_correlation": bool(slope["pct_lo90"] > 0)}
    ok1 = all(h1.values())
    s = an.compare(E(p2["a"])[hi], E(p2["b"])[hi], W)
    disp2 = _dispersion(E(p2["a"]), E(p2["b"]), D.cells, hi, W)
    m = p2["min_relative"]
    p_tost = _tost_p(E(p2["a"])[hi], E(p2["b"])[hi], W, m)
    better = bool(s["pct_hi90"] < 0)
    big = s["pct"] <= -m and s["diff_bp"] <= -p2["min_absolute_bp"]
    outcome2 = ("meaningfully better" if better and big else "better, but below the meaningful size" if better else
                "equivalent within the margin" if s["pct_lo90"] > -m and s["pct_hi90"] < m else
                "worse" if s["pct_lo90"] > 0 else "inconclusive")
    verdict = ("primary hypothesis not supported: no disproportionate shrinkage error shown" if not ok1 else
               "genuine shrinkage error, and the targeted estimator adds value beyond direct estimation"
               if outcome2 == "meaningfully better" else
               "genuine shrinkage error; whether the targeted estimator improves on direct estimation is unresolved"
               if outcome2 == "inconclusive" else
               "genuine shrinkage error, but the remedy is direct (or unshrunk) estimation: version 1's gain was an advantage over an "
               "unnecessarily general benchmark")
    rows = []
    for t in prot["secondary"]:
        if t["metric"] == "pricing":
            r = an.compare(E(t["a"])[hi], E(t["b"])[hi], W)
        else:
            hc, names, X = hedge
            mm = hc.rho.isin(prot["primary_correlations"]).to_numpy()
            r = an.compare(X[mm][..., names.index(t["a"])], X[mm][..., names.index(t["b"])], W)
        # Percentile-bootstrap p-value inverted from the exact same bootstrap draws as the 95% CI (audit item M3)
        rows.append({**t, **r})
    sec = pd.DataFrame(rows)
    sec["p_holm"] = holm(sec.p_two_sided)
    sec["direction"] = np.where(sec.p_holm < 0.05, np.where(sec.pct < 0, "a better", "a worse"), "not established")
    return {"H1": {**main, "bias_share_of_mse": share, "slope_pct": slope["pct"], "slope_lo90": slope["pct_lo90"],
                   "by_structure": disp1["by_structure"], "by_regime": disp1["by_regime"],
                   "dispersion": disp1["dispersion"], "conditions": h1, "supported": ok1},
            "H2": {**s, "p_tost": p_tost, "by_structure": disp2["by_structure"], "by_regime": disp2["by_regime"],
                   "dispersion": disp2["dispersion"], "outcome": outcome2, "confirmatory": ok1},
            "verdict": verdict, "secondary": sec}


def evaluate_real_pairs(pairs_tables_dir, prot: dict) -> dict:
    """Apply the pre-registered real-pair confirmatory rules with per-category and per-pair dispersion (M2, M3)."""
    T = Path(pairs_tables_dir)
    rp = prot["real_pairs"]
    blk = int(rp["primary_block_dates"])
    blocks = [int(b) for b in rp.get("block_dates_reported", [6, 12, 15])]
    hi = pd.read_csv(T / "eligible_high_rho_comparisons.csv")
    mod = pd.read_csv(T / "eligible_moderate_rho_comparisons.csv")
    all_ = pd.read_csv(T / "eligible_all_comparisons.csv")

    def row(df, a, b, outcome, block):
        r = df[(df.a == a) & (df.b == b) & (df.outcome == outcome) & (df.block_dates == block)]
        return r.iloc[0].to_dict() if len(r) else {}

    def by_block(df, a, b, outcome):
        return {str(bl): row(df, a, b, outcome, bl) for bl in blocks}

    def category_rows(a, b, outcome):
        out = {}
        for cat in ("related_etfs", "share_classes", "same_sector", "etf_index", "dual_listings", "model_does_not_apply"):
            p = T / f"{cat}_comparisons.csv"
            if p.exists():
                r = row(pd.read_csv(p), a, b, outcome, blk)
                if r:
                    out[cat] = r
        return out

    def pair_disp_summary(prefix, a, b):
        p = T / f"{prefix}_pair_dispersion.csv"
        if not p.exists():
            return {}
        d = pd.read_csv(p)
        d = d[(d.a == a) & (d.b == b) & (d.outcome == "price_error_bp")]
        if d.empty:
            return {}
        return {
            "n_pairs": int(len(d)),
            "share_a_better": float((d["pct"] < 0).mean()),
            "share_a_worse": float((d["pct"] > 0).mean()),
            "pct_min": float(d["pct"].min()),
            "pct_median": float(d["pct"].median()),
            "pct_max": float(d["pct"].max()),
            "diff_bp_min": float(d["diff_bp"].min()),
            "diff_bp_median": float(d["diff_bp"].median()),
            "diff_bp_max": float(d["diff_bp"].max()),
            "pairs": d[["category", "slot", "contracts", "rmse_a", "rmse_b", "pct", "diff_bp"]].to_dict("records"),
        }

    p1, p2 = rp["primary"], rp["key_secondary"]
    r_hi = row(hi, p1["a"], p1["b"], "price_error_bp", blk)
    r_mod = row(mod, p1["a"], p1["b"], "price_error_bp", blk)
    h1_real = {
        "absolute": bool(r_hi and r_hi["diff_lo90"] > p1["min_absolute_bp"]),
        "relative": bool(r_hi and r_hi["pct_lo90"] > p1["min_relative"]),
        "larger_than_moderate_rho": bool(r_hi and r_mod and r_hi["pct"] > r_mod["pct"]),
    }
    ok1 = all(h1_real.values())
    r_h2 = row(hi, p2["a"], p2["b"], "price_error_bp", blk)
    r_h2_all = row(all_, p2["a"], p2["b"], "price_error_bp", blk)
    m = p2["min_relative"]
    better = bool(r_h2 and r_h2["pct_hi90"] < 0)
    big = bool(r_h2 and r_h2["pct"] <= -m and r_h2["diff_bp"] <= -p2["min_absolute_bp"])
    outcome2 = ("meaningfully better" if better and big else "better, but below the meaningful size" if better else
                "equivalent within the margin" if r_h2 and r_h2["pct_lo90"] > -m and r_h2["pct_hi90"] < m else
                "worse" if r_h2 and r_h2["pct_lo90"] > 0 else "inconclusive")
    r_hedge = row(hi, p1["a"], p1["b"], "pnl_1_bp", blk)
    return {
        "block_dates_primary": blk,
        "block_dates_reported": blocks,
        "H1_real": {**r_hi, "moderate_rho_pct": r_mod.get("pct"),
                    "by_block_dates": by_block(hi, p1["a"], p1["b"], "price_error_bp"),
                    "by_category": category_rows(p1["a"], p1["b"], "price_error_bp"),
                    "pair_dispersion_high_rho": pair_disp_summary("eligible_high_rho", p1["a"], p1["b"]),
                    "pair_dispersion_all": pair_disp_summary("eligible_all", p1["a"], p1["b"]),
                    "conditions": h1_real, "supported": ok1},
        "H2_real": {**r_h2, "eligible_all_pct": r_h2_all.get("pct"),
                    "by_block_dates": by_block(hi, p2["a"], p2["b"], "price_error_bp"),
                    "by_category": category_rows(p2["a"], p2["b"], "price_error_bp"),
                    "pair_dispersion_high_rho": pair_disp_summary("eligible_high_rho", p2["a"], p2["b"]),
                    "pair_dispersion_all": pair_disp_summary("eligible_all", p2["a"], p2["b"]),
                    "outcome": outcome2, "confirmatory": ok1},
        "hedging_lw_cc_high_rho": r_hedge,
    }


def hedge_input(cfg, tag):
    c, names, P, _, _ = an.hedge_arrays(cfg, tag, 1)
    return c, names, P * 100


def power(cfg: dict, prot: dict, tags=("development", "validation")) -> dict:
    """Replicates needed for 90% power, from the larger of the two splits' standard errors."""
    need = {}
    p1, p2 = prot["primary"], prot["key_secondary"]
    for tag in tags:
        D = an.get_data(cfg, tag)
        n = D.v.shape[1]
        W = an.weights(n, 2000, 1)
        r = evaluate(D, prot, W, hedge_input(cfg, tag))
        a, b = r["H1"], r["H2"]
        q = {"H1_absolute": Z90 * a["diff_se"] / max(a["diff_bp"] - p1["min_absolute_bp"], 1e-9),
             "H1_relative": Z90 * a["log_ratio_se"] / max(a["log_ratio"] - np.log1p(p1["min_relative"]), 1e-9),
             "H2_detect_margin": Z90 * b["log_ratio_se"] / -np.log1p(-p2["min_relative"]),
             "H2_equivalence_if_equal": (1.6449 + 1.6449) * b["log_ratio_se"] / np.log1p(p2["min_relative"]),
             "H2_detect_1pct": Z90 * b["log_ratio_se"] / -np.log1p(-0.01)}
        for k, x in q.items():
            need[k] = max(need.get(k, 0), int(np.ceil(n * x**2)))
    return need


def draft(cfg: dict, replicates: int, pairs_cfg: dict | None = None) -> dict:
    """Write protocol.json covering both simulation confirmation and sealed 2020-2026 real pairs.

    The selection comes from validation data only; screening uses open development data (2010-07-01 to 2015-12-31)
    only. All file hashes normalise CRLF to LF (audit item m6).
    """
    from . import pairs as pairs_mod
    P = Paths(cfg["name"])
    if (P.meta / "protocol_seal.json").exists():
        raise RuntimeError("the protocol is already sealed")
    p_path = P.root / "configs" / "phase2_pairs.yaml"
    if pairs_cfg is None and p_path.exists():
        pairs_cfg = load_config(p_path)
    cfg_path = P.root / "configs" / cfg["_path"]
    cfg_sha = _file_sha(cfg_path) if cfg_path.exists() else cfg["_sha256"]
    pairs_sha = _file_sha(p_path) if p_path.exists() else (pairs_cfg["_sha256"] if pairs_cfg else None)

    # Compute exact open-period screening counts dynamically (never touches sealed data)
    screen_df = pairs_mod.screen_pairs(pairs_cfg) if pairs_cfg else pd.DataFrame()
    if len(screen_df):
        elig_df = screen_df[screen_df["eligibility"] == "eligible"]
        elig_count = int(len(elig_df))
        elig_hi_count = int((elig_df["rho_stratum"] == "high").sum())
        elig_mod_count = int((elig_df["rho_stratum"] == "moderate").sum())
        mdna_count = int((screen_df["eligibility"] == "model_does_not_apply").sum())
        async_count = int((screen_df["eligibility"] == "descriptive_asynchronous").sum())
        late_count = int((screen_df["eligibility"] == "descriptive_late_start").sum())
        miss_count = int((screen_df["eligibility"] == "missing_data").sum())
        by_cat = {
            cat: {
                "eligible": int((g["eligibility"] == "eligible").sum()),
                "eligible_high_rho": int(((g["eligibility"] == "eligible") & (g["rho_stratum"] == "high")).sum()),
                "eligible_moderate_rho": int(((g["eligibility"] == "eligible") & (g["rho_stratum"] == "moderate")).sum()),
                "model_does_not_apply": int((g["eligibility"] == "model_does_not_apply").sum()),
                "descriptive_asynchronous": int((g["eligibility"] == "descriptive_asynchronous").sum()),
                "descriptive_late_start": int((g["eligibility"] == "descriptive_late_start").sum()),
                "missing_data": int((g["eligibility"] == "missing_data").sum()),
            }
            for cat, g in screen_df.groupby("category")
        }
        eligible_high_pairs = sorted(elig_df[elig_df["rho_stratum"] == "high"]["pair"].tolist())
    else:
        elig_count = elig_hi_count = elig_mod_count = mdna_count = async_count = late_count = miss_count = 0
        by_cat, eligible_high_pairs = {}, []

    sel = an.pick(an.ranking(an.get_data(cfg, "validation"), cfg["analysis"]["high_rho"]))
    cand, direct = sel["candidate"], sel["strongest_direct"]
    ew = f"{sel['ewma_lambda']:g}"
    benchmarks = [
        {"id": "direct_sample", "label": LABELS["direct_sample"], "algebraically_identical_to": "sample"},
        {"id": "lw_identity", "label": LABELS["lw_identity"]},
        {"id": "lw_cc", "label": LABELS["lw_cc"]},
        {"id": "nls", "label": LABELS["nls"]},
        {"id": "factor_pca", "label": LABELS["factor_pca"]},
        {"id": f"direct_ewma_{ew}", "label": LABELS[f"direct_ewma_{ew}"], "algebraically_identical_to": f"ewma_{ew}"},
        {"id": "dcc", "label": LABELS["dcc"]},
        {"id": "direct_garch", "label": LABELS["direct_garch"]},
        {"id": "ds_combined", "label": LABELS["ds_combined"]},
        {"id": "ds_price_cv", "label": LABELS["ds_price_cv"]},
        {"id": "oracle", "label": LABELS["oracle"], "infeasible": True},
    ]
    sw = [str(pairs_cfg["screen"]["start"]), str(pairs_cfg["screen"]["end"])] if pairs_cfg else ["2010-07-01", "2015-12-31"]
    prot = {
        "title": "CovarianceLab Phase II: shrinkage and exchange options on highly correlated assets",
        "primary_correlations": [0.95, 0.98, 0.99],
        "reference_correlations": [0.5, 0.7],
        "metric": "price RMSE of at-the-money exchange options; equal weight per core cell; mean log ratio and mean difference in bp of spot",
        "benchmarks": benchmarks,
        "candidates_screened": ["c1_gated_log", "c2_peer_eb", "c3_combo", "c4_kalman", "c5_combo_eb"],
        "selection_rule": "lowest mean log ATM price RMSE across core validation cells with rho >= 0.90 (never v1 sealed test or Phase II confirmation)",
        "primary": {
            "a": "lw_cc", "b": "direct_sample", "min_absolute_bp": 5.0, "min_relative": 0.10,
            "claim": "shrinkage toward constant correlation adds a meaningful pricing error for highly correlated pairs, in every "
                     "market structure, and proportionally more than for moderately correlated pairs",
        },
        "key_secondary": {
            "a": cand, "b": direct, "min_absolute_bp": 0.5, "min_relative": 0.05,
            "equivalence_margin_relative": 0.05, "tested_only_if": "primary supported",
            "claim": "the targeted estimator beats the strongest direct variance estimate",
        },
        "secondary": [
            {"id": "S1", "metric": "pricing", "a": "lw_identity", "b": "direct_sample", "claim": "the other Ledoit-Wolf target also adds error"},
            {"id": "S2", "metric": "pricing", "a": "nls", "b": "direct_sample", "claim": "nonlinear shrinkage also adds error"},
            {"id": "S3", "metric": "pricing", "a": "ds_combined", "b": direct, "claim": "version 1's method differs from direct estimation"},
            {"id": "S4", "metric": "pricing", "a": "dcc", "b": direct, "claim": "a multivariate GARCH model differs from direct estimation"},
            {"id": "S5", "metric": "hedging", "a": "lw_cc", "b": "direct_sample", "claim": "shrinkage also worsens daily hedging"},
            {"id": "S6", "metric": "hedging", "a": cand, "b": direct, "claim": "the targeted estimator changes daily hedging error"},
        ],
        "inference_and_dispersion": {
            "bootstrap_method": "percentile bootstrap CIs paired with exact percentile-inverted p-values from the same bootstrap draws (no mixing with basic or normal-approx p-values; audit item M3)",
            "dispersion_reporting": "All primary and key-secondary simulation claims report pooled CIs PLUS per-structure, per-regime, per-cell quantiles/shares, and leave-one-regime-out / leave-one-structure-out ranges (audit item M2). Real-pair claims report pooled CIs PLUS per-category, per-pair dispersion, leave-one-pair-out ranges, and top-5 start-date concentration.",
        },
        "multiplicity": {
            "primary_and_key_secondary": "hierarchical gatekeeping: H2 is confirmatory only if H1 passes all three conditions at one-sided alpha = 0.05",
            "secondary_S1_to_S6": "Holm-Bonferroni step-down adjustment on percentile-bootstrap two-sided p-values at family-wise alpha = 0.05",
            "equivalence_H2": "TOST via 90% percentile replicate-bootstrap CI (5% each tail) and matching percentile TOST p-value within +/- 5% relative RMSE margin",
        },
        "decision_rules": {
            "genuine_weakness_remedied_by_direct": "Simulation H1 supported AND real-pair H1_real supported AND H2 not meaningfully better (equivalent within +/-5% or below 0.5 bp / 5%)",
            "genuine_weakness_plus_targeted_gain": "Simulation H1 supported AND real-pair H1_real supported AND H2 meaningfully better (>5% AND >0.5 bp, one-sided alpha=0.05)",
            "simulation_specific_advantage": "Simulation H1 supported BUT real-pair H1_real fails on eligible high-rho pairs (2020-2026) under block_dates=12",
            "primary_not_supported": "Simulation H1 fails (any structure below 5 bp or 10% relative, or correlation slope <= 0)",
            "unresolved_targeted_gain": "Simulation H1 supported AND H2 90% CI straddles the +/-5% margin without establishing superiority or equivalence",
        },
        "audit_compliance": {
            "M1_spread_quadrature": "Phase II simulation and real-pair runs price exchange options (K=0) via exact closed-form Margrabe formulas (verified < 3.3e-14 price / < 1.9e-13 delta vs QuantLib/mpmath). For any nonzero-strike spread option, phase2/pricing.py implements kink-split composite Gauss-Legendre quadrature (spread_call_accurate), verified < 1.6e-14 abs error vs all 720 audit mpmath references and < 1e-14 up to rho=0.9999.",
            "M2_dispersion": "Per-structure, per-regime, per-cell, LORO/LOSO, per-category, and per-pair/LOPO dispersion reported alongside pooled CIs.",
            "M3_bootstrap_consistency": "Both replicate bootstrap (B=10,000) and real-pair moving-block bootstrap (B=5,000; primary block_dates=12, with 6 and 15 reported) invert the exact same percentile bootstrap distribution for CIs and p-values.",
            "m1_mc_draws": "Phase II scores closed-form Margrabe prices only (no Monte Carlo scoring). phase2/pricing.py provides per_replicate_sobol_normals keyed to (master_seed, split, cell_key, rep, role) for any future MC extension.",
            "m2_basket_hedging": "Phase II hedges two-asset exchange options only using exact analytical Margrabe deltas (zero Levy approximation). Any future basket extension must use pathwise control-variate MC deltas.",
            "m3_dcc_order_invariance": "Phase II DCC uses phase2/dcc.py (all-pairs composite likelihood over all N*(N-1)/2 unordered pairs with canonical column sorting), algebraically and numerically invariant to asset column permutation (< 1e-15).",
            "m6_line_ending_hashes": "All protocol, config, and Phase II source SHA-256 hashes normalise CRLF to LF before hashing.",
        },
        "real_pairs": {
            "confirmation_period": [str(x) for x in pairs_cfg["periods"]["confirmation"]] if pairs_cfg else ["2020-01-01", "2026-11-30"],
            "config_sha256": pairs_sha,
            "data_root_sealed": "data/raw/phase2/export/sealed",
            "split_adjustment_note": "Yahoo closes already include splits; exported CSVs set split=1.0 to avoid double-counting",
            "variance_ratio_rule": {
                "screen_window": sw,
                "k_days": int(pairs_cfg["screen"]["k_days"]) if pairs_cfg else 21,
                "max_variance_ratio": float(pairs_cfg["screen"]["max_variance_ratio"]) if pairs_cfg else 2.0,
                "min_returns": int(pairs_cfg["screen"]["min_returns"]) if pairs_cfg else 252,
                "high_rho_threshold": float(pairs_cfg["screen"]["high_rho_threshold"]) if pairs_cfg else 0.90,
                "eligible_count": elig_count,
                "eligible_high_rho_count": elig_hi_count,
                "eligible_high_rho_pairs": eligible_high_pairs,
                "eligible_moderate_rho_count": elig_mod_count,
                "model_does_not_apply_count": mdna_count,
                "asynchronous_descriptive_count": async_count,
                "late_start_descriptive_count": late_count,
                "missing_data_count": miss_count,
                "by_category": by_cat,
                "rule": f"Pairs with development-period ({sw[0]} to {sw[1]}, matching reports/phase2/pair_data.md) daily-to-21-day per-day spread variance ratio < 2.0, synchronous close, tradable, and >=252 returns are eligible; pairs with ratio >= 2.0 are reported separately as 'model does not apply'.",
            },
            "index_dividend_rule": "Use total-return indices (^SP500TR, ^RUTTR) with total-return ETFs; compare price-only ETF returns against price indices (QQQ/^NDX, DIA/^DJI). Indices are untradable (variance forecasts only, no hedging).",
            "asynchronous_dual_listings_rule": "Non-Toronto cross-time-zone dual listings (London, Europe, Sydney, Tokyo) are descriptive only (1, 5, 10, 21-day horizons side by side) and excluded from confirmatory tests.",
            "bootstrap_draws": 5000,
            "block_dates_reported": [6, 12, 15],
            "primary_block_dates": 12,
            "primary": {
                "a": "lw_cc", "b": "direct_sample", "stratum": "eligible_high_rho",
                "min_absolute_bp": 5.0, "min_relative": 0.10,
                "claim": "On sealed 2020-2026 eligible high-correlation real pairs (2010-07..2015-12 screen: vr21 < 2, dev rho >= 0.90), lw_cc adds >5 bp and >10% pricing RMSE over direct_sample under 12-start block bootstrap, and proportionally more than on eligible moderate-correlation pairs.",
            },
            "key_secondary": {
                "a": cand, "b": direct, "stratum": "eligible_high_rho",
                "min_absolute_bp": 0.5, "min_relative": 0.05,
                "claim": "On sealed 2020-2026 eligible high-correlation real pairs, the selected targeted estimator beats direct_garch by >5% and >0.5 bp.",
            },
        },
        "selection": sel,
        "bootstrap_draws": 10000,
        "config_sha256": cfg_sha,
        "line_endings": "all hashes computed after normalising CRLF to LF",
        "master_seed": cfg["master_seed"],
        "seed_rule": "SeedSequence([master_seed, 103, replicate])",
        "single_run_rule": "Confirmation seeds and sealed 2020-2026 pair prices are opened at most once after protocol_seal.json and protocol.md are committed to git; hypotheses_confirmation.json blocks any repeat run.",
        "confirmation_replicates": int(replicates),
        "expected": {
            "primary": "supported",
            "key_secondary": "not meaningfully better (null expected; equivalent within +/-5%)",
            "real_pairs_primary": "supported on eligible_high_rho; model_does_not_apply reported separately",
        },
    }
    prot["power_replicates_needed"] = power(cfg, prot)
    md = P.root / "reports" / "phase2" / "protocol.md"
    if md.exists():
        prot["protocol_md_sha256"] = _file_sha(md)
    prot["code_sha256"] = code_hashes()
    write_json(P.meta / "protocol.json", prot)
    return prot


def code_hashes() -> dict[str, str]:
    d = Path(__file__).resolve().parent
    return {f: _file_sha(d / f) for f in DECISION_FILES}


def seal(P: Paths) -> dict:
    """Hash protocol.json, protocol.md, configs and decision code with LF normalisation.

    Never overwrites a seal once confirmation data exist.
    """
    if any((P.raw / "confirmation").glob("*")) if (P.raw / "confirmation").exists() else False:
        raise RuntimeError("confirmation output exists; the protocol can no longer change")
    md = P.root / "reports" / "phase2" / "protocol.md"
    cfg_hashes = {name: _file_sha(P.root / "configs" / name)
                  for name in ("phase2_research.yaml", "phase2_pairs.yaml")
                  if (P.root / "configs" / name).exists()}
    s = {"sealed_utc": now(),
         "protocol_json_sha256": _file_sha(P.meta / "protocol.json"),
         "protocol_md_sha256": _file_sha(md),
         "config_sha256": cfg_hashes,
         "code_sha256": code_hashes(),
         "package_source_sha256": source_hash(),
         "line_endings": "hashed with LF line endings",
         "status": "sealed, not run"}
    write_json(P.meta / "protocol_seal.json", s)
    return s


def verify(P: Paths) -> str:
    s = json.loads((P.meta / "protocol_seal.json").read_text())
    md = P.root / "reports" / "phase2" / "protocol.md"
    now_ = {"protocol_json_sha256": _file_sha(P.meta / "protocol.json"),
            "protocol_md_sha256": _file_sha(md),
            "code_sha256": code_hashes()}
    if "config_sha256" in s:
        now_["config_sha256"] = {name: _file_sha(P.root / "configs" / name)
                                 for name in s["config_sha256"]
                                 if (P.root / "configs" / name).exists()}
    bad = [k for k, v in now_.items() if s[k] != v]
    if bad:
        raise RuntimeError(f"changed after sealing: {bad}")
    return s["protocol_json_sha256"]


def _committed(P: Paths) -> bool:
    files = [str((P.meta / f).relative_to(P.root)) for f in ("protocol.json", "protocol_seal.json")] + [
        "reports/phase2/protocol.md", "configs/phase2_research.yaml", "configs/phase2_pairs.yaml"]
    ls = subprocess.run(["git", "ls-files", "--error-unmatch", *files], cwd=P.root, capture_output=True)
    st = subprocess.run(["git", "status", "--porcelain", "--", *files, "src/covariancelab/phase2"], cwd=P.root, capture_output=True, text=True)
    return ls.returncode == 0 and not st.stdout.strip()


def _write(P: Paths, tag: str, res: dict, extra: dict):
    T = P.tables / tag
    T.mkdir(parents=True, exist_ok=True)
    res["secondary"].to_csv(T / "secondary.csv", index=False)
    # Write tidy per-structure & per-regime dispersion table for H1 and H2 (audit item M2)
    drows = []
    for hyp in ("H1", "H2"):
        for dim in ("by_structure", "by_regime"):
            for grp, vals in res[hyp].get(dim, {}).items():
                drows.append({"hypothesis": hyp, "dimension": dim.replace("by_", ""), "group": grp, **vals})
    if drows:
        pd.DataFrame(drows).to_csv(T / "dispersion_H1_H2.csv", index=False)
    out = {**{k: v for k, v in res.items() if k != "secondary"}, **extra}
    write_json(P.meta / f"hypotheses_{tag}.json", out)
    return out


def apply_to(cfg: dict, tag: str, prot: dict, extra: dict) -> dict:
    an.analyse(cfg, tag, prot["selection"])
    D = an.get_data(cfg, tag)
    res = evaluate(D, prot, an.weights(D.v.shape[1], prot["bootstrap_draws"]), hedge_input(cfg, tag))
    return _write(Paths(cfg["name"]), tag, res, extra)


def rehearse(cfg: dict, reps: int = 10) -> dict:
    """Exercise the whole confirmation path on fresh DEVELOPMENT replicates (offset 100000). Not evidence."""
    P = Paths(cfg["name"])
    prot = json.loads((P.meta / "protocol.json").read_text())
    c = {**cfg, "replications": {"development": reps}, "rep_offset": 100000}
    run_split(c, "development", tag="rehearsal")
    return apply_to(cfg, "rehearsal", prot, {"status": "REHEARSAL on development seeds; not evidence", "utc": now()})


def confirm(cfg: dict, pairs_cfg: dict | None = None) -> dict:
    """Open the confirmation data. Runs once; an interrupted run resumes, a finished run is never repeated."""
    from . import pairs, simulate
    P = Paths(cfg["name"])
    h = verify(P)
    if not _committed(P):
        raise RuntimeError("commit protocol.json, protocol_seal.json, protocol.md, configs and src/covariancelab/phase2 first")
    if (P.meta / "hypotheses_confirmation.json").exists():
        raise RuntimeError("the confirmation analysis has already been run; it is not repeated")
    prot = json.loads((P.meta / "protocol.json").read_text())
    cfg_sha = _file_sha(P.root / "configs" / cfg["_path"]) if (P.root / "configs" / cfg["_path"]).exists() else cfg["_sha256"]
    if cfg_sha != prot["config_sha256"]:
        raise RuntimeError("the configuration differs from the sealed one")
    if pairs_cfg and prot.get("real_pairs", {}).get("config_sha256"):
        p_sha = _file_sha(P.root / "configs" / pairs_cfg["_path"]) if (P.root / "configs" / pairs_cfg["_path"]).exists() else pairs_cfg["_sha256"]
        if p_sha != prot["real_pairs"]["config_sha256"]:
            raise RuntimeError("the pairs configuration differs from the sealed one")
    log = P.meta / "confirmation_access_log.json"
    e = json.loads(log.read_text()) if log.exists() else []
    write_json(log, [*e, {"utc": now(), "protocol_sha256": h}])
    simulate.unlock_confirmation(h)
    c = {**cfg, "replications": {"confirmation": prot["confirmation_replicates"]}}
    run_split(c, "confirmation", token=h)
    out = apply_to(cfg, "confirmation", prot, {"status": "CONFIRMATORY", "protocol_sha256": h, "utc": now()})
    if pairs_cfg:
        pairs.run_pairs(pairs_cfg, "confirmation", prot["selection"])
        real_eval = evaluate_real_pairs(Paths(pairs_cfg["name"]).tables / "confirmation", prot)
        write_json(Paths(pairs_cfg["name"]).meta / "hypotheses_confirmation.json",
                   {**real_eval, "status": "CONFIRMATORY", "protocol_sha256": h, "utc": now()})
        out["real_pairs_confirmation"] = real_eval
    return out


def load_protocol(name: str = "phase2_research") -> dict:
    return json.loads((Paths(name).meta / "protocol.json").read_text())


__all__ = ["IDENTICAL", "LABELS", "evaluate", "evaluate_real_pairs", "power", "draft", "seal", "verify",
           "rehearse", "confirm", "load_config", "load_protocol"]
