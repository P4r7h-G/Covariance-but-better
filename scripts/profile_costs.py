"""Measure per-estimator runtime, Numba speed-ups and Monte Carlo accuracy.

Writes results/metadata/profiling.json. Usage: python scripts/profile_costs.py
"""
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from covariancelab.covariance import dynamic
from covariancelab.covariance.registry import REGISTRY, Estimate, Workspace, estimate
from covariancelab.derivatives import Market, mc_price, sobol_normals
from covariancelab.experiments.replicate import Cell, Q, R, make_book, run_replicate
from covariancelab.simulation import simulate

ROOT = Path(__file__).resolve().parents[1]


def best(f, k=5):
    out = []
    for _ in range(k):
        t = time.perf_counter()
        f()
        out.append(time.perf_counter() - t)
    return min(out)


def main():
    res = {"note": "single-threaded BLAS, best of repeated runs, seconds"}
    with threadpool_limits(1):
        rng = np.random.default_rng(0)
        x2 = rng.standard_normal(252) ** 2
        dynamic._garch_nll(x2, 1.0, 0.05, 0.9)
        jit = best(lambda: [dynamic._garch_nll(x2, 1.0, 0.05, 0.9) for _ in range(200)]) / 200
        py = best(lambda: dynamic._garch_nll.py_func(x2, 1.0, 0.05, 0.9))
        Zc = rng.standard_normal((252, 25))
        q0 = np.diag(np.corrcoef(Zc.T), 1).copy()
        dynamic._dcc_nll(Zc, q0, 0.03, 0.9)
        jd = best(lambda: dynamic._dcc_nll(Zc, q0, 0.03, 0.9))
        pd_ = best(lambda: dynamic._dcc_nll.py_func(Zc, q0, 0.03, 0.9), 2)
        res["numba"] = {"garch_loglik_python": py, "garch_loglik_numba": jit, "garch_speedup": py / jit,
                        "dcc_pair_loglik_python_n25": pd_, "dcc_pair_loglik_numba_n25": jd, "dcc_speedup": pd_ / jd}
        est = {}
        for n in (10, 25, 50, 100):
            sim = simulate("factor", n, 252, 63, np.random.default_rng(n))
            spot, book = make_book(n, 63, 1.0, np.random.default_rng(1))
            mkt = Market(spot, R, Q)
            for name in REGISTRY:
                f = lambda: estimate(name, Workspace(sim.returns[:252], book, mkt, 63))
                f()
                est.setdefault(name, {})[str(n)] = best(f, 3)
        res["estimator_seconds"] = est
        reps = {}
        for n in (10, 25, 50, 100):
            c = Cell("core", "factor", n, 252, hedge=True)
            hed = ["sample", "lw_cc", "ds_price", "dcc", "kalman_factor", "abl_111"]
            run_replicate(c, "train", 0, 999, list(REGISTRY), hed, {})
            reps[str(n)] = best(lambda: run_replicate(c, "train", 1, 999, list(REGISTRY), hed, {}), 2)
        res["replicate_seconds"] = reps
        # basket Monte Carlo accuracy: repeated scrambles at research settings vs each other
        mc = {}
        for n in (10, 100):
            C = simulate("factor", n, 5, 1, np.random.default_rng(n)).true_cov(0) * 252
            spot, book = make_book(n, 63, 1.0, np.random.default_rng(1))
            mkt = Market(spot, R, Q)
            for c in book[-2:]:
                for p in (4096, 32768):
                    v = [mc_price(c, mkt, C, sobol_normals(p, n, s)).price for s in range(12)]
                    mc[f"n{n}_{c.family}_{p}"] = {"mean": float(np.mean(v)), "sd_across_scrambles": float(np.std(v, ddof=1))}
        res["basket_mc"] = mc
    out = ROOT / "results" / "metadata" / "profiling.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "estimator_seconds"}, indent=1))
    for k, v in est.items():
        print(f"{k:18s}", {a: round(1e3 * b, 1) for a, b in v.items()}, "ms")


if __name__ == "__main__":
    main()
