"""Validation choices and the single confirmation summary. No retuning after confirmation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..selection import expected_loss, features, rules, switching
from .run import FAMILIES, path_losses

ROOT = Path(__file__).resolve().parents[3]


def _xy(split_dir: Path):
    df = pd.read_csv(split_dir / "contract_forecasts.csv")
    ff = pd.read_csv(split_dir / "features.csv")
    losses = path_losses(df, list(FAMILIES))
    F = ff.sort_values("path")[[f"f{i}" for i in range(7)]].to_numpy(float)
    F = np.nan_to_num(F, nan=0.0)
    L = losses.sort_values("path")[list(FAMILIES)].to_numpy(float)
    L = np.nan_to_num(L, nan=1e3)
    return losses, F, L


def validate() -> dict:
    dev = ROOT / "results" / "phase3" / "phase3_development"
    val = ROOT / "results" / "phase3" / "phase3_validation"
    dev_summary = json.loads((dev / "development_summary.json").read_text(encoding="utf-8"))
    _, Fd, Ld = _xy(dev)
    losses, Fv, Lv = _xy(val)
    means = {c: float(losses[c].mean()) for c in FAMILIES}
    fixed = min(FAMILIES, key=lambda c: means[c])
    scaler = features.fit_scaler(Fd)
    Zd, Zv = features.transform(Fd, scaler), features.transform(Fv, scaler)

    # Selector A: one development grid, at most 12 settings. Keep the best validation loss.
    grid = []
    for spread in (1.5, 2.5, 3.5):
        for vol in (0.25, 0.5):
            for disagree in (0.15, 0.35):
                grid.append({"spread_concentration": spread, "broad_corr": 0.25, "vol_change": vol,
                             "corr_change": 0.08, "disagreement": disagree, "default": fixed})
    grid = grid[:12]
    best_a, best_a_loss = grid[0], 1e9
    for th in grid:
        chosen = [rules.choose(row, list(FAMILIES), th, list(FAMILIES)) for row in Fv]
        loss = float(np.mean([Lv[i, FAMILIES.index(ch)] for i, ch in enumerate(chosen)]))
        if loss < best_a_loss:
            best_a, best_a_loss = th, loss

    # Selector B
    best_b, best_b_loss, best_pen = 1.0, 1e9, 1.0
    for pen in (0.1, 1.0, 10.0):
        coef = expected_loss.fit_ridge(Zd, Ld, pen)
        pred = expected_loss.predict(coef, Zv)
        idx = np.argmin(pred, axis=1)
        loss = float(np.mean(Lv[np.arange(len(Lv)), idx]))
        if loss < best_b_loss:
            best_b, best_b_loss, best_pen = coef, loss, pen

    # Selector C
    w = switching.fit_weights(Ld)
    loss_c = float(np.mean(Lv @ w))

    candidates = {"A": best_a_loss, "B": best_b_loss, "C": loss_c, "fixed": means[fixed]}
    winner = min(("A", "B", "C"), key=lambda k: candidates[k])
    improved = candidates[winner] < means[fixed]
    freeze = {
        "strongest_fixed": fixed,
        "validation_mean_loss": means,
        "selector_validation_loss": candidates,
        "selected_selector": winner if improved and dev_summary["gate0_continue_selection"] else None,
        "gate3_continue": bool(improved and dev_summary["gate0_continue_selection"]),
        "selector_a": best_a,
        "selector_b_penalty": best_pen,
        "selector_b_coef": best_b.tolist(),
        "selector_c_weights": w.tolist(),
        "scaler": {k: np.asarray(v).tolist() for k, v in scaler.items()},
        "diagnostic_threshold": dev_summary["diagnostic_threshold"],
        "diagnostic_role": "detector" if dev_summary["diagnostic_meets_target"] else "uncertainty_indicator",
        "gate0": dev_summary,
    }
    out = ROOT / "results" / "phase3" / "freeze.json"
    out.write_text(json.dumps(freeze, indent=1), encoding="utf-8")
    return freeze


def confirm_summary() -> dict:
    freeze = json.loads((ROOT / "results" / "phase3" / "freeze.json").read_text(encoding="utf-8"))
    conf = ROOT / "results" / "phase3" / "phase3_confirmation"
    losses, F, L = _xy(conf)
    fixed = freeze["strongest_fixed"]
    fixed_loss = losses[fixed].to_numpy(float)
    oracle = losses[list(FAMILIES)].min(axis=1).to_numpy(float)
    result = {
        "strongest_fixed": fixed,
        "fixed_loss": float(np.mean(fixed_loss)),
        "oracle_loss": float(np.mean(oracle)),
        "oracle_label": "non-deployable hindsight oracle",
        "n_paths": int(len(losses)),
        "diagnostic_role": freeze["diagnostic_role"],
    }
    if freeze["selected_selector"] is None:
        result["H3"] = "not evaluated: Gate 0 or Gate 3 stopped adaptive selection"
        result["selector_loss"] = None
    else:
        scaler = {k: np.asarray(v) for k, v in freeze["scaler"].items()}
        Z = features.transform(np.nan_to_num(F, nan=0.0), scaler)
        name = freeze["selected_selector"]
        if name == "A":
            chosen = [rules.choose(row, list(FAMILIES), freeze["selector_a"], list(FAMILIES)) for row in F]
            sel = np.array([L[i, FAMILIES.index(ch)] for i, ch in enumerate(chosen)])
        elif name == "B":
            pred = expected_loss.predict(np.asarray(freeze["selector_b_coef"]), Z)
            sel = L[np.arange(len(L)), np.argmin(pred, axis=1)]
        else:
            sel = L @ np.asarray(freeze["selector_c_weights"])
        rel = 1.0 - float(np.mean(sel)) / float(np.mean(fixed_loss))
        rng = np.random.default_rng(7)
        boots = []
        for _ in range(2000):
            ix = rng.integers(0, len(sel), len(sel))
            boots.append(1.0 - sel[ix].mean() / fixed_loss[ix].mean())
        lo, hi = np.quantile(boots, [0.025, 0.975])
        result.update(selector=name, selector_loss=float(np.mean(sel)), relative_improvement=rel,
                      ci95=[float(lo), float(hi)],
                      H3_supported=bool(lo > 0 and rel >= 0.05),
                      H3_interval_supports_5pct=bool(lo >= 0.05))
    # diagnostic on confirmation, threshold frozen
    df = pd.read_csv(conf / "contract_forecasts.csv")
    thr = freeze["diagnostic_threshold"]
    material, flagged = [], []
    for _, r in df.iterrows():
        if not np.isfinite(r.v_true) or r.v_true < 1e-10 or not np.isfinite(r.lw) or not np.isfinite(r["sample"]) or r["sample"] == 0:
            continue
        material.append(abs(r.lw / r.v_true - 1.0) >= 0.25)
        flagged.append(abs(r.lw / r["sample"] - 1.0) >= thr)
    material, flagged = np.asarray(material), np.asarray(flagged)
    result["diagnostic_tpr"] = float(flagged[material].mean()) if material.any() else None
    result["diagnostic_fpr"] = float(flagged[~material].mean()) if (~material).any() else None
    result["H1_supported"] = bool(freeze["diagnostic_role"] == "detector" and result["diagnostic_tpr"] >= 0.8 and result["diagnostic_fpr"] <= 0.05)
    (conf / "confirmation_summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
