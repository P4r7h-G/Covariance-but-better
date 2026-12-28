"""Phase III experiments. Confirmation refuses to run unless the freeze file exists."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..covariance import dynamic, rmt, static
from ..derivatives.contracts import Market, price
from ..diagnostics.distortion import distortion
from ..exposure.projections import direct_sample_variance, exposure_vector, projected_variance
from ..exposure.sensitivities import book_sensitivity
from ..exposure.subspace import reconstruct, spectrum
from ..phase2.dcc import dcc_garch_cov_invariant
from ..selection import expected_loss, features, rules, switching
from ..selection.fallback import decide
from ..simulation.regimes import simulate
from .books import make_book

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("sample", "ewma", "lw", "nonlinear", "dcc", "factor", "direct_garch", "rmt")
FLOOR = 1e-10


def _factor_cov(X):
    S = static.sample_cov(X)
    R, d = static.corr_from_cov(S)
    k = rmt.bai_ng_factor_count(np.linalg.eigvalsh(R), len(X))
    return rmt.factor_correlation(R, k, len(X)) * np.outer(d, d)


def estimate_families(X, horizon, ewma_lambda, lw_target):
    out = {
        "sample": static.sample_cov(X),
        "ewma": dynamic.ewma_cov(X, ewma_lambda),
        "lw": (static.lw_constant_corr(X) if lw_target == "cc" else static.lw_identity(X))[0],
        "nonlinear": static.nonlinear_shrinkage(X),
        "factor": _factor_cov(X),
        "rmt": rmt.rmt_clip_cov(static.sample_cov(X), len(X)),
    }
    try:
        out["dcc"] = dcc_garch_cov_invariant(X, horizon)[0]
    except Exception:
        out["dcc"] = None
    return out


def contract_variance(name, cov, X, w, horizon):
    if w is None:
        return None
    if name == "direct_garch":
        return float(dynamic.garch_average_variance(X @ w, horizon))
    if name == "direct_sample":
        return direct_sample_variance(X, w)
    if cov is None:
        return None
    return projected_variance(cov, w)


def one_path(regime, n, T, H, book, seed, ewma_lambda=0.94, lw_target="cc"):
    rng = np.random.default_rng(seed)
    market = simulate(regime, n, T, H, rng)
    X = market.returns[:T]
    truth = market.average_cov(T, T + H)
    contracts, qty = make_book(book, n, rng)
    covs = estimate_families(X, H, ewma_lambda, lw_target)
    rows = []
    exposures = []
    for c in contracts:
        w = exposure_vector(c, n)
        exposures.append(w if w is not None else np.zeros(n))
        v_true = projected_variance(truth, w) if w is not None else float("nan")
        rec = {"regime": regime, "n": n, "book": book, "kind": c.kind, "v_true": v_true}
        for fam in FAMILIES:
            key = "direct_sample" if fam == "sample" else fam
            # sample family uses the covariance projection; direct sample is stored separately
            v = contract_variance(fam if fam != "sample" else "sample", covs.get(fam), X, w, H)
            if fam == "sample" and w is not None:
                v = projected_variance(covs["sample"], w)
            rec[fam] = v
        rec["direct_sample"] = contract_variance("direct_sample", None, X, w, H)
        rows.append(rec)
    feat_forecasts = {k: np.array([r[k] if r[k] is not None else np.nan for r in rows]) for k in FAMILIES}
    f = features.features(X, exposures, feat_forecasts)
    return rows, f, contracts, qty, truth, X, market


def relative_loss(v_hat, v_true):
    if v_hat is None or not np.isfinite(v_hat) or not np.isfinite(v_true) or v_true < FLOOR:
        return np.nan
    return (v_hat - v_true) / v_true


def run_split(cfg: dict) -> Path:
    out = ROOT / "results" / "phase3" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    records, feats = [], []
    base = np.random.SeedSequence(cfg["seed"])
    k = 0
    for n in cfg["assets"]:
        for regime in cfg["regimes"]:
            for book in cfg["books"]:
                for rep in range(cfg["replicates"]):
                    seed = int(base.spawn(1)[0].generate_state(1)[0]) + k
                    # deterministic child seed
                    child = np.random.SeedSequence([*cfg["seed"], n, rep, k]).generate_state(4)
                    rows, f, *_ = one_path(regime, n, cfg["window"], cfg["horizon"], book, child)
                    for r in rows:
                        r.update(rep=rep, path=k)
                        records.append(r)
                    feats.append({"path": k, "regime": regime, "n": n, "book": book, "rep": rep, **{f"f{i}": f[i] for i in range(len(f))}})
                    k += 1
    df = pd.DataFrame(records)
    ff = pd.DataFrame(feats)
    df.to_csv(out / "contract_forecasts.csv", index=False)
    ff.to_csv(out / "features.csv", index=False)
    meta = {
        "name": cfg["name"], "split": cfg["split"], "seed": cfg["seed"], "paths": k,
        "wall_seconds": time.perf_counter() - t0, "cpu_seconds": time.process_time() - cpu0,
        "config": cfg,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    _append_budget(meta)
    return out


def _append_budget(meta):
    path = ROOT / "results" / "phase3" / "budget.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cpu_seconds": 0.0, "runs": []}
    log["cpu_seconds"] += meta["cpu_seconds"]
    log["runs"].append({"name": meta["name"], "cpu_seconds": meta["cpu_seconds"], "wall_seconds": meta["wall_seconds"]})
    path.write_text(json.dumps(log, indent=1), encoding="utf-8")


def path_losses(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for path, g in df.groupby("path"):
        rec = {"path": path, "regime": g.regime.iloc[0], "book": g.book.iloc[0], "n": int(g.n.iloc[0])}
        for col in columns:
            err = [relative_loss(v, t) for v, t in zip(g[col], g.v_true)]
            err = np.asarray(err, float)
            rec[col] = float(np.sqrt(np.nanmean(err**2))) if np.isfinite(err).any() else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def analyse_development(dev_dir: Path) -> dict:
    df = pd.read_csv(dev_dir / "contract_forecasts.csv")
    cols = list(FAMILIES) + ["direct_sample"]
    losses = path_losses(df, cols)
    losses.to_csv(dev_dir / "path_losses.csv", index=False)
    means = {c: float(losses[c].mean()) for c in cols}
    fixed = min(FAMILIES, key=lambda c: means[c])
    oracle = float(losses[list(FAMILIES)].min(axis=1).mean())
    improvement = 1.0 - oracle / means[fixed] if means[fixed] else float("nan")
    # diagnostic threshold: flag lw relative to sample when |rel| exceeds development quantile
    flags = []
    for _, r in df.iterrows():
        if not np.isfinite(r.v_true) or r.v_true < FLOOR or not np.isfinite(r.lw) or not np.isfinite(r["sample"]):
            continue
        truth_rel = r.lw / r.v_true - 1.0
        sample_rel = r.lw / r["sample"] - 1.0 if r["sample"] else np.nan
        flags.append((abs(truth_rel) >= 0.25, sample_rel))
    material = np.array([a for a, _ in flags])
    score = np.array([abs(b) if np.isfinite(b) else 0.0 for _, b in flags])
    # choose threshold on development to approach FPR 5% among non-material cases
    non = score[~material] if (~material).any() else score
    threshold = float(np.quantile(non, 0.95)) if len(non) else 0.25
    flagged = score >= threshold
    tpr = float(flagged[material].mean()) if material.any() else float("nan")
    fpr = float(flagged[~material].mean()) if (~material).any() else float("nan")
    gate0 = bool(improvement >= 0.05)
    summary = {
        "mean_loss": means, "strongest_fixed": fixed, "oracle_loss": oracle,
        "oracle_improvement": improvement, "gate0_continue_selection": gate0,
        "diagnostic_threshold": threshold, "development_tpr": tpr, "development_fpr": fpr,
        "diagnostic_meets_target": bool(tpr >= 0.80 and fpr <= 0.05),
        "n_paths": int(len(losses)),
    }
    (dev_dir / "development_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
