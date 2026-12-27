"""Audit check 3: accuracy of version 1's moment-matched ("Levy") basket deltas, and their effect on hedging.

    accuracy : delta error against a pathwise Monte Carlo delta with a control variate and standard errors
    rehedge  : sealed-test hedges re-run with accurate deltas and premiums, paired with version 1's stored P&L

Control variate for d/dS_i: exp(X_i) 1{Y > y}, where Y = sum_i omega_i X_i is Gaussian. Its mean is
exact: exp(-q_i T) Phi((E[Y] + Cov(X_i, Y) - y) / sd(Y)) in spot units. Any fixed y gives an unbiased estimate.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables/phase2_audit"
FAMS = ("basket_equal", "basket_concentrated")
REG = ["independent", "constant_corr", "sector_block", "factor", "high_corr_pairs", "student_t", "tv_factor_vol", "corr_switch", "shock"]
EST = ["lw_cc", "dcc", "ds_combined", "oracle_cov"]


def root(cov):
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(cov)
        return U * np.sqrt(np.maximum(w, 0))


def basket_mc(S, w, K, cov, T, r, q, ZL, want_se=False):
    """Price and deltas. ZL = Z @ L' with cov = L L' (annualised), so only the maturity scaling is applied here."""
    F = S * np.exp((r - q) * T)
    a = w * F
    m = a.sum()
    om = a / m
    X = ZL * np.sqrt(T) - 0.5 * np.diag(cov) * T
    E = np.exp(X)
    A = E @ a
    Y = X @ om
    Co = cov @ om * T
    sd = np.sqrt(om @ Co)
    mu = -0.5 * (om @ np.diag(cov)) * T
    y = np.log(K / m) - np.mean(np.log(A / m) - Y)                # aligns the two exercise regions
    disc = np.exp(-r * T)
    ind = (A > K)[:, None] * E
    cv = (Y > y)[:, None] * E
    ex = ndtr((mu + Co - y) / sd)
    diff = ind - cv                                               # coefficient one: the indicators nearly coincide
    delta = disc * w * F / S * (diff.mean(0) + ex)
    pay = np.maximum(A - K, 0) - np.maximum(m * np.exp(Y) - K, 0)
    d1 = (np.log(m / K) + mu + sd**2) / sd
    geo = m * np.exp(mu + sd**2 / 2) * ndtr(d1) - K * ndtr(d1 - sd)
    price = disc * (pay.mean() + geo)
    if not want_se:
        return price, delta
    n = len(X)
    return price, delta, disc * pay.std(ddof=1) / np.sqrt(n), disc * w * F / S * diff.std(0, ddof=1) / np.sqrt(n)


def sobol(n, d, seed):
    u = qmc.Sobol(d, scramble=True, seed=np.random.default_rng(seed)).random(n)
    return ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def _acc(args):
    from covariancelab.derivatives import analytic as an
    from covariancelab.experiments.replicate import make_book
    from covariancelab.simulation import rng_for, simulate
    regime, n = args
    rng = rng_for(987, "train", "audit", regime, n)
    sim = simulate(regime, n, 252, 63, rng)
    spot, book = make_book(n, 63, 1.0, rng)
    cov = sim.average_cov(252, 315) * 252
    Z = np.random.default_rng([n, 5]).standard_normal((2**17, n))
    ZL = Z @ root(cov).T
    rows = []
    for c in book:
        if c.family not in FAMS:
            continue
        w, K = np.array(c.weights), c.strike
        for days in (63, 21, 5, 1):
            for mny in (0.95, 1.0, 1.05):
                S, T = spot * mny, days / 252
                p, d, sp, sd = basket_mc(S, w, K, cov, T, 0.03, 0.01, ZL, True)
                L = an.levy_basket_delta(S, w, K, cov, T, 0.03, 0.01)
                risk = lambda x: float(np.sqrt((x * S) @ cov @ (x * S) / 252))              # one-day P&L sd
                rows.append({"regime": regime, "n": n, "family": c.family, "days": days, "moneyness": mny, "price_mc": p, "price_se": sp,
                             "price_levy": an.levy_basket_call(S, w, K, cov, T, 0.03, 0.01), "delta_sum_mc": float(d @ S / (w @ S)),
                             "rel_risk_error_pct": 100 * risk(L - d) / max(risk(d), 1e-12), "rel_risk_mc_noise_pct": 100 * float(np.sqrt((sd * S) @ (sd * S) * np.mean(np.diag(cov)) / 252)) / max(risk(d), 1e-12),
                             "error_risk": risk(L - d), "option_risk": risk(d)})
    return rows


def accuracy():
    with ProcessPoolExecutor(2) as ex:
        df = pd.DataFrame([x for r in ex.map(_acc, [(r, n) for n in (10, 25, 50, 100) for r in REG]) for x in r])
    df.to_csv(OUT / "basket_delta_accuracy.csv", index=False)
    live = df[(df.delta_sum_mc > 0.05)]
    print(live.groupby(["family", "days"])[["rel_risk_error_pct", "rel_risk_mc_noise_pct"]].agg(["median", "max"]).round(3).to_string())
    pe = (live.price_levy - live.price_mc)
    print("price: max |Levy - MC| =", pe.abs().max(), "max MC se =", live.price_se.max(), "| relative, days=63 ATM:",
          (100 * pe / live.price_mc)[(live.days == 63) & (live.moneyness == 1)].describe().round(3).to_dict())


def _hedge(args):
    from threadpoolctl import threadpool_limits

    from covariancelab.covariance.registry import Workspace, estimate
    from covariancelab.derivatives.contracts import Contract, Market, payoff
    from covariancelab.experiments.replicate import DT, Q, R, Cell, make_book
    from covariancelab.hedging import hedge_pnl
    from covariancelab.simulation import rng_for, simulate
    regime, n, reps, opts, seed = args
    cell = Cell("core", regime, n, 252, 63, 1.0, True)
    Z = sobol(2048, n, 31337 + n)
    T, H, rows = 252, 63, []
    with threadpool_limits(1):
        for rep in reps:
            rng = rng_for(seed, "test", cell.key, rep)
            sim = simulate(regime, n, T, H, rng)
            spot, book = make_book(n, H, 1.0, rng)
            cs = [c for c in book if c.family in FAMS]
            steps = sim.returns[T:] + (R - Q) * DT - 0.5 * sim.variances(T, T + H)
            S = spot * np.exp(np.vstack([np.zeros(n), np.cumsum(steps, axis=0)]))
            covs = {(e, i): [] for e in EST for i in range(len(cs))}
            for d in range(0, H, 21):
                live = [Contract(c.kind, c.assets, (H - d) * DT, c.strike, c.weights, family=c.family) for c in cs]
                ws = Workspace(sim.returns[d: T + d].copy(), live, Market(S[d].copy(), R, Q), H - d, opts)
                for e in EST:
                    est = None if e == "oracle_cov" else estimate(e, ws)
                    for i in range(len(cs)):
                        covs[e, i].append((sim.average_cov(T + d, T + H) if est is None else est.for_contract(i)) * 252)
            S0cov = sim.average_cov(T, T + H) * 252
            zl0 = Z @ root(S0cov).T
            for i, c in enumerate(cs):
                w = np.array(c.weights)
                prem = basket_mc(spot, w, c.strike, S0cov, H * DT, R, Q, zl0)[0]
                pay = float(payoff(c, S[-1]))
                for e in EST:
                    D, prev = np.empty((H, n)), None
                    for t in range(H):
                        if t % 21 == 0:
                            C = covs[e, i][t // 21]
                            ZL = Z @ root(C).T
                        D[t] = basket_mc(S[t], w, c.strike, C, (H - t) * DT, R, Q, ZL)[1]
                    pnl, fv, _ = hedge_pnl(S, D, prem, pay, R, Q, DT)
                    rows.append({"regime": regime, "n": n, "rep": rep, "estimator": e, "family": c.family, "pnl_exact": pnl, "premium_exact": prem})
    return rows


def rehedge(nrep):
    meta = json.loads((ROOT / "results/metadata/research/run_test.json").read_text())
    ch = 5
    jobs = [(r, n, list(range(a, min(a + ch, nrep))), meta["options"], meta["master_seed"]) for n in (100, 50, 25, 10) for r in REG for a in range(0, nrep, ch)]
    t = time.time()
    with ProcessPoolExecutor(2) as ex:
        df = pd.DataFrame([x for r in ex.map(_hedge, jobs) for x in r])
    old = pd.concat([pd.read_parquet(ROOT / f"results/raw/research/test/core_{r}_n{n}_T252_H63_m1__hedging.parquet") for r in REG for n in (10, 25, 50, 100)])
    old = old[old.rebalance == 1][["regime", "n", "rep", "estimator", "family", "pnl0", "premium"]]
    df = df.merge(old, on=["regime", "n", "rep", "estimator", "family"], validate="1:1")
    df.to_parquet(OUT / "basket_rehedge.parquet", index=False)
    print("rows", len(df), "seconds", round(time.time() - t))


if __name__ == "__main__":
    accuracy() if sys.argv[1] == "accuracy" else rehedge(int(sys.argv[2]))
