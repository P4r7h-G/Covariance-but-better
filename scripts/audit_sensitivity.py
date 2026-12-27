"""Audit checks 1 and 5: two things that could have biased version 1's comparisons.

dcc   : is version 1's DCC (contiguous-pair composite likelihood, grid search) a weaker benchmark than the
        same model fitted by continuous optimisation or by the full Gaussian likelihood? N = 10, TRAIN split.
noise : every replicate shares one set of basket path draws, which a replicate bootstrap cannot see.
        Sealed replicates are repriced with other draws to measure how far the pooled effect moves.
"""
import json
import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import audit_benchmarks as ab
from covariancelab.covariance import dynamic, static
from covariancelab.derivatives import analytic as an
from covariancelab.simulation import rng_for, simulate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables/phase2_audit"


def dcc(nrep=40):
    rows = []
    iu = np.triu_indices(10, 1)
    for regime in ("corr_switch", "shock", "tv_factor_vol", "high_corr_pairs"):
        for rep in range(nrep):
            sim = simulate(regime, 10, 252, 63, rng_for(987, "train", "dccbench", regime, rep))
            X, truth = sim.returns[:252], sim.average_cov(252, 315) * 252
            C, info = dynamic.dcc_garch_cov(X, 63)
            sd = np.sqrt(np.diag(C))
            _, Z, Qb = ab.spread_corr(X, info["a"], info["a"] + info["b"])
            Zc, off = np.ascontiguousarray(Z), np.ascontiguousarray(np.diag(Qb, 1))
            f = lambda x: dynamic._dcc_nll(Zc, off, x[0], x[1] - x[0]) if 0 <= x[0] <= 0.25 and x[0] <= x[1] <= 0.999 else 1e12
            comp = min((minimize(f, s, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6}) for s in
                        ((info["a"], info["a"] + info["b"]), (0.02, 0.95), (0.05, 0.9), (0.01, 0.99))), key=lambda r: r.fun).x
            full = min((minimize(ab.full_dcc_nll, s, args=(Z, Qb), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 120})
                        for s in ((0.02, 0.9), (0.01, 0.97))), key=lambda r: r.fun).x
            est = {"dcc_v1": C, "dcc_composite_optimum": ab.spread_corr(X, *comp)[0] * np.outer(sd, sd),
                   "dcc_full_likelihood": ab.spread_corr(X, full[0], full.sum())[0] * np.outer(sd, sd),
                   "sample": static.sample_cov(X), "lw_cc": static.lw_constant_corr(X)[0]}
            pv = lambda M: np.array([float(an.margrabe(100, 100, max(M[i, i] + M[j, j] - 2 * M[i, j], 0), 0.25, 0.01, 0.01)) for i, j in zip(*iu)])
            ref = pv(truth)
            rows += [{"regime": regime, "rep": rep, "estimator": k, "sq_err": float(np.mean((pv(M * 252) - ref) ** 2))} for k, M in est.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dcc_benchmark_strength.csv", index=False)
    p = df.pivot(index=["regime", "rep"], columns="estimator", values="sq_err")
    rng, out = np.random.default_rng(1), []
    for regime, g in p.groupby(level=0):
        W = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), 5000)
        for k in g.columns:
            if k != "dcc_v1":
                t = 50 * np.log((W @ g[k].to_numpy()) / (W @ g["dcc_v1"].to_numpy()))
                out.append({"regime": regime, "estimator": k, "rmse_vs_dcc_v1_pct": 50 * np.log(g[k].mean() / g["dcc_v1"].mean()), "lo": np.quantile(t, .025), "hi": np.quantile(t, .975)})
    print(pd.DataFrame(out).round(2).to_string())


def noise(nrep=20, seeds=4):
    from covariancelab.covariance.registry import Estimate, Workspace, estimate
    from covariancelab.derivatives.contracts import Market
    from covariancelab.derivatives.montecarlo import sobol_normals
    from covariancelab.experiments.replicate import Q, R, Cell, make_book, price_book, rng_seed
    meta = json.loads((ROOT / "results/metadata/research/run_test.json").read_text())
    ms, rows = meta["master_seed"], []
    for n in (10, 50):
        Zs = [sobol_normals(4096, n, rng_seed(ms, "test", "paths"))] + [sobol_normals(4096, n, 7000 + s) for s in range(seeds)]
        Zr = [sobol_normals(32768, n, rng_seed(ms, "reference", "paths")), sobol_normals(32768, n, 8000)]
        for regime in ("independent", "constant_corr", "factor", "high_corr_pairs", "corr_switch"):
            cell = Cell("core", regime, n, 252, 63, 1.0, True)
            for rep in range(nrep):
                rng = rng_for(ms, "test", cell.key, rep)
                sim = simulate(regime, n, 252, 63, rng)
                spot, book = make_book(n, 63, 1.0, rng)
                mkt = Market(spot, R, Q)
                w = Workspace(sim.returns[:252].copy(), book, mkt, 63, meta["options"])
                S = Estimate(sim.average_cov(252, 315))
                es = {e: estimate(e, w) for e in ("lw_cc", "dcc", "ds_combined")}
                sub = [i for i, c in enumerate(book) if c.kind == "basket"]
                bk = [book[i] for i in sub]
                es = {k: Estimate(e.cov, {a: e.for_contract(i) for a, i in enumerate(sub)}) for k, e in es.items()}
                truth = [price_book(bk, mkt, S, z) for z in Zr]
                for s, z in enumerate(Zs):
                    for k, e in es.items():
                        err = price_book(bk, mkt, e, z) - truth[0 if s == 0 else 1]
                        rows += [{"regime": regime, "n": n, "rep": rep, "draws": s, "estimator": k, "family": c.family, "sq_err": x**2} for c, x in zip(bk, err)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shared_draws.csv", index=False)
    m = np.log(df.groupby(["draws", "regime", "n", "family", "estimator"]).sq_err.mean()).unstack() / 2
    t = pd.DataFrame({b: 100 * np.expm1((m["ds_combined"] - m[b]).groupby("draws").mean()) for b in ("lw_cc", "dcc")})
    print("basket-only pooled effect (%) by draw set; 0 = version 1's draws\n", t.round(3).to_string())


if __name__ == "__main__":
    noise()
    dcc()
