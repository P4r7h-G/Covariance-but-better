"""Run every Phase II design cell for a block of replicates. One worker job = one block, checkpointed on disk."""
from __future__ import annotations

import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .. import TRADING_DAYS
from ..config import Paths, environment, now, source_hash, write_json
from ..derivatives.analytic import margrabe, margrabe_deltas
from .estimators import LABELS, estimate_all
from .simulate import SPLITS, T_MAX, Cell, build, make_draw

R, Q, DT = 0.03, 0.01, 1.0 / TRADING_DAYS
CELL_COLS = ["stage", "structure", "regime", "rho", "vr", "n", "T", "H"]


def cells(cfg: dict) -> list[Cell]:
    out = []
    for stage, g in cfg["stages"].items():
        for st, rg, rho, vr, n, T, H in itertools.product(g["structure"], g["regime"], g["rho"], g.get("vr", [1.0]),
                                                           g.get("n", [25]), g.get("T", [252]), g.get("H", [63])):
            out.append(Cell(stage, st, rg, float(rho), float(vr), n, T, H))
    return out


def hedge_batch(S: np.ndarray, V: np.ndarray, owner: np.ndarray, premium: float, every: int):
    """Self-financing delta hedge of a short exchange option for many estimators on one path.

    S: (H+1, 2) prices; V: (estimators, re-estimation dates) annualised variances known on each date.
    Same accounting as :func:`covariancelab.hedging.hedge_pnl`; tests compare the two.
    """
    H = len(S) - 1
    tau = DT * np.arange(H, 0, -1)
    d1, d2 = margrabe_deltas(S[:H, 0], S[:H, 1], V[:, owner], tau, Q, Q)
    D = np.stack(np.broadcast_arrays(d1, d2), -1)[:, (np.arange(H) // every) * every]
    z = np.zeros((len(V), 1, 2))
    trades = np.diff(np.concatenate([z, D, z], axis=1), axis=1)
    g = np.exp(R * DT * np.arange(H, -1, -1))
    div = (D * S[1:]).sum(-1) * np.expm1(Q * DT)
    gross = np.abs(trades * S).sum(-1)
    pnl = premium * g[0] - (trades * S).sum(-1) @ g + div @ g[1:] - max(S[-1, 0] - S[-1, 1], 0.0)
    return pnl, gross @ g, gross.sum(1)


def run_rep(cs: list[Cell], cfg: dict, split: str, rep: int, keys: dict[Cell, int]):
    """Variance estimates and hedges for one replicate."""
    d = make_draw(cfg["master_seed"], split, rep)
    est, hed, inf = [], [], []
    hs = cfg.get("hedge", {})
    for c in cs:
        p = build(c, d, cfg["peer_dispersion"])
        t0 = p.t0
        E = estimate_all(p.returns[t0 - c.T: t0, : c.n].copy(), c.H)
        true = p.average_variance(t0, c.H)
        k = keys[c]
        names = list(E.v)
        est.append(pd.DataFrame({"cell": k, "rep": rep, "estimator": names, "v_true": true,
                                 "v": np.array(list(E.v.values())) * TRADING_DAYS,
                                 "v_match": np.array([E.v_match[n] for n in names]) * TRADING_DAYS}))
        inf.append({"cell": k, "rep": rep, **E.info})
        if c.stage in hs.get("stages", []) and c.structure in hs["structure"]:
            every = hs.get("reestimate_every", 21)
            V = [[*E.v.values()]]
            tr = [true]
            for s in range(every, c.H, every):
                e = estimate_all(p.returns[t0 + s - c.T: t0 + s, : c.n].copy(), c.H - s)
                V.append([*e.v.values()])
                tr.append(p.average_variance(t0 + s, c.H - s))
            V = np.vstack([np.array(V).T * TRADING_DAYS, tr])
            var = np.array([p.s1, p.s2]) ** 2 * p.scale[t0: t0 + c.H, None] * DT
            step = p.returns[t0: t0 + c.H, :2] + (R - Q) * DT - 0.5 * var
            S = 100.0 * np.exp(np.vstack([np.zeros(2), np.cumsum(step, axis=0)]))
            prem = float(margrabe(100.0, 100.0, true, c.H * DT, Q, Q))
            own = np.arange(c.H) // every
            for f in hs.get("rebalance", [1, 5]):
                pnl, fv, to = hedge_batch(S, V, own, prem, f)
                hed.append(pd.DataFrame({"cell": k, "rep": rep, "rebalance": f, "estimator": [*names, "oracle"],
                                         "pnl0": pnl, "fv_turnover": fv, "turnover": to, "premium": prem}))
    return pd.concat(est), (pd.concat(hed) if hed else None), pd.DataFrame(inf)


def _work(args):
    cs, cfg, split, reps, out, token = args
    from threadpoolctl import threadpool_limits
    if split == "confirmation":
        from .simulate import unlock_confirmation
        unlock_confirmation(token)
    t = time.perf_counter()
    keys = {c: i for i, c in enumerate(cs)}
    with threadpool_limits(1):
        parts = [run_rep(cs, cfg, split, r, keys) for r in reps]
    tag = f"{reps[0]:05d}"
    for j, name in ((2, "info"), (1, "hedging"), (0, "variance")):        # variance last: it marks completion
        fr = [p[j] for p in parts if p[j] is not None]
        if fr:
            df = pd.concat(fr, ignore_index=True)
            if "estimator" in df:
                df["estimator"] = df["estimator"].astype("category")
            tmp = out / f"{tag}__{name}.tmp"
            df.to_parquet(tmp)
            tmp.replace(out / f"{tag}__{name}.parquet")
    return reps[0], time.perf_counter() - t


def run_split(cfg: dict, split: str, tag: str | None = None, token: str = "") -> dict:
    """``tag`` names the output folder. A rehearsal passes split='development' with its own tag."""
    if split not in SPLITS:
        raise ValueError(split)
    tag = tag or split
    P = Paths(cfg["name"]).make()
    out = P.raw / tag
    out.mkdir(parents=True, exist_ok=True)
    cs, n, ch = cells(cfg), int(cfg["replications"][split]), int(cfg.get("chunk", 5))
    offset = int(cfg.get("rep_offset", 0))
    blocks = [list(range(a, min(a + ch, offset + n))) for a in range(offset, offset + n, ch)]
    todo = [b for b in blocks if not (out / f"{b[0]:05d}__variance.parquet").exists()]
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    code, start, t0, cpu = source_hash(), now(), time.perf_counter(), 0.0
    print(f"[{cfg['name']}/{tag}] {len(cs)} cells, {n} replicates, {len(todo)} blocks to run", flush=True)
    with ProcessPoolExecutor(int(cfg.get("workers", 4))) as ex:
        fs = [ex.submit(_work, (cs, cfg, split, b, out, token)) for b in todo]
        for i, f in enumerate(as_completed(fs), 1):
            cpu += f.result()[1]
            if i % 5 == 0 or i == len(todo):
                print(f"[{tag}] {time.perf_counter() - t0:6.0f}s {i}/{len(todo)}", flush=True)
    pd.DataFrame([{**{k: getattr(c, k) for k in CELL_COLS}, "cell": i} for i, c in enumerate(cs)]).to_parquet(out / "cells.parquet")
    meta = {"run": cfg["name"], "split": split, "tag": tag, "started_utc": start, "finished_utc": now(),
            "wall_seconds": time.perf_counter() - t0, "cpu_seconds": cpu, "cells": len(cs), "replicates": n,
            "blocks_run_now": len(todo), "master_seed": cfg["master_seed"],
            "seed_rule": f"SeedSequence([master_seed, {SPLITS[split]}, replicate]); cells share the draw",
            "boundaries": "estimation window = the T days before t0; evaluation = the H days from t0",
            "data_source": "synthetic (covariancelab.phase2.simulate)", "estimators": list(LABELS),
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "config_sha256": cfg["_sha256"],
            "source_sha256": code, "output": str(out.relative_to(P.root)), "environment": environment()}
    if todo:
        write_json(P.meta / f"run_{tag}.json", meta)
    return meta


def load(cfg: dict, tag: str, table: str) -> pd.DataFrame:
    out = Paths(cfg["name"]).raw / tag
    fs = sorted(out.glob(f"*__{table}.parquet"))
    if not fs:
        raise FileNotFoundError(f"no {table} results in {out}")
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    if "estimator" in df:
        df["estimator"] = df["estimator"].astype(str).astype("category")
    return df


def load_cells(cfg: dict, tag: str) -> pd.DataFrame:
    return pd.read_parquet(Paths(cfg["name"]).raw / tag / "cells.parquet").set_index("cell")
