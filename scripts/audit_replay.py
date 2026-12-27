"""Audit check 7/4: re-run a sample of sealed version 1 replicates and compare them with the stored raw files.

A match shows that the code now in the repository is the code that produced the sealed results, which
file timestamps alone cannot show. Reads version 1 files only; writes to phase2_audit.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"pricing": ["estimator", "family"], "matrix": ["estimator"], "hedging": ["estimator", "family", "rebalance"]}


def one(args):
    from covariancelab.experiments.replicate import Cell, run_replicate
    regime, n, rep, meta = args
    cell = Cell("core", regime, n, 252, 63, 1.0, True)
    out = run_replicate(cell, "test", rep, meta["master_seed"], meta["estimators"], meta["hedge_estimators"],
                        meta["options"], meta["monte_carlo"]["paths"], meta["monte_carlo"]["reference_paths"])
    rows = []
    for table, keys in KEYS.items():
        old = pd.read_parquet(ROOT / f"results/raw/research/test/{cell.key}__{table}.parquet")
        old = old[old.rep == rep].set_index(keys).sort_index()
        new = pd.DataFrame(out[table]).set_index(keys).sort_index()
        num = [c for c in new.columns if new[c].dtype.kind == "f"]
        a, b = new.loc[old.index, num].to_numpy(float), old[num].to_numpy(float)
        same = np.isfinite(a) == np.isfinite(b)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-8)
        rows.append({"regime": regime, "n": n, "rep": rep, "table": table, "rows_old": len(old), "rows_new": len(new),
                     "finite_pattern_equal": bool(same.all()), "max_rel_diff": float(np.nanmax(np.where(np.isfinite(b), rel, 0)))})
    return rows


def main():
    meta = json.loads((ROOT / "results/metadata/research/run_test.json").read_text())
    regimes = ["independent", "constant_corr", "sector_block", "factor", "high_corr_pairs", "student_t", "tv_factor_vol",
               "corr_switch", "shock"]
    jobs = [(r, n, rep, meta) for r in regimes for n, rep in ((10, 0), (25, 137))] + [("high_corr_pairs", 100, 199, meta)]
    with ProcessPoolExecutor(3) as ex:
        df = pd.DataFrame([x for r in ex.map(one, jobs) for x in r])
    df.to_csv(ROOT / "results/tables/phase2_audit/sealed_replay.csv", index=False)
    print(df.groupby("table")[["max_rel_diff"]].max(), "\nreplicates", len(jobs), "all patterns equal", df.finite_pattern_equal.all(),
          "row counts equal", (df.rows_old == df.rows_new).all())


if __name__ == "__main__":
    main()
