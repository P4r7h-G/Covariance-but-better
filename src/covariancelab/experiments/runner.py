"""Parallel execution of a data split with per-cell checkpoints."""
from __future__ import annotations

import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from ..config import Paths, cells, environment, now, source_hash, write_json
from .replicate import Cell, run_replicate

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")


def _work(args):
    cell, split, reps, seed, ests, hedge, opts, paths, ref = args
    from threadpoolctl import threadpool_limits
    out = defaultdict(list)
    t = time.perf_counter()
    with threadpool_limits(1):
        for r in reps:
            for k, v in run_replicate(cell, split, r, seed, ests, hedge, opts, paths, ref).items():
                out[k].extend(v)
    return cell, {k: pd.DataFrame(v) for k, v in out.items()}, time.perf_counter() - t


def run_split(cfg: dict, split: str, estimators: list[str], hedge_estimators: list[str], opts: dict,
              paths: Paths, only: list[Cell] | None = None, tag: str | None = None) -> dict:
    """Run every design cell for one split. Finished cells are skipped, so interrupted runs resume."""
    tag = tag or split
    out = paths.make().raw / tag
    out.mkdir(parents=True, exist_ok=True)
    reps, chunk = int(cfg["replications"][split]), int(cfg.get("chunk", 10))
    mc = cfg.get("monte_carlo", {})
    todo = [c for c in (only or cells(cfg)) if not (out / f"{c.key}__pricing.parquet").exists()]
    jobs = [(c, split, list(range(a, min(a + chunk, reps))), cfg["master_seed"], estimators, hedge_estimators, opts,
             mc.get("paths", 4096), mc.get("reference_paths", 32768)) for c in todo for a in range(0, reps, chunk)]
    jobs.sort(key=lambda j: -j[0].n)
    for v in THREAD_VARS:                       # inherited by workers: one BLAS thread per process
        os.environ[v] = "1"
    need, got, cpu = defaultdict(int), defaultdict(list), defaultdict(float)
    for j in jobs:
        need[j[0]] += 1
    start, t0, done = now(), time.perf_counter(), 0
    code = source_hash()                        # hash the code as it was when the run started
    workers = int(cfg.get("workers", 4))
    print(f"[{tag}] {len(todo)} cells, {len(jobs)} jobs, {reps} replications, {workers} workers", flush=True)
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            for fut in as_completed([ex.submit(_work, j) for j in jobs]):
                cell, frames, sec = fut.result()
                got[cell].append(frames)
                cpu[cell] += sec
                done += 1
                if len(got[cell]) == need[cell]:
                    fs = got.pop(cell)
                    for k in sorted(fs[0], key=lambda x: x == "pricing"):   # pricing last: it marks completion
                        df = pd.concat([f[k] for f in fs], ignore_index=True)
                        sort = [c for c in ("rep", "estimator", "family", "rebalance") if c in df]
                        df.sort_values(sort, ignore_index=True).to_parquet(out / f"{cell.key}__{k}.parquet")
                    print(f"[{tag}] {time.perf_counter() - t0:7.0f}s {done}/{len(jobs)} {cell.key}", flush=True)
    wall = time.perf_counter() - t0
    meta = {"run": cfg["name"], "split": split, "tag": tag, "started_utc": start, "finished_utc": now(),
            "wall_seconds": wall, "cells_run_now": len(todo), "cells_total": len(only or cells(cfg)),
            "replications": reps, "master_seed": cfg["master_seed"],
            "seed_rule": "SeedSequence([master_seed, split id, crc32(cell key), crc32(rep)])",
            "estimators": estimators, "hedge_estimators": hedge_estimators, "options": opts, "monte_carlo": mc,
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "config_sha256": cfg["_sha256"],
            "source_sha256": code, "data_source": "synthetic (covariancelab.simulation)",
            "boundaries": "estimation window = days [0,T); evaluation = days [T,T+H)",
            "cpu_seconds_by_cell": {c.key: s for c, s in cpu.items()}, "output": str(out.relative_to(paths.root)),
            "environment": environment()}
    if todo:
        write_json(paths.meta / f"run_{tag}.json", meta)
    return meta


def load(paths: Paths, tag: str, table: str) -> pd.DataFrame:
    fs = sorted((paths.raw / tag).glob(f"*__{table}.parquet"))
    if not fs:
        raise FileNotFoundError(f"no {table} results in {paths.raw / tag}; run the experiment first")
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
