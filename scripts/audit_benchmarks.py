"""Audit check 5: do the estimator labels match the implementations, and were the fits good?

* linear and nonlinear shrinkage: re-derived here from the published formulas, and compared with the
  reference code already cached by scripts/verify_shrinkage.py, on version 1's own simulated windows;
* GARCH and DCC: version 1's grid search against a continuous multi-start optimiser on the same
  likelihood, and against the full (all-asset) Gaussian DCC likelihood;
* DCC asset ordering: the composite likelihood uses contiguous pairs, so the order can matter;
* Kalman: log-likelihood against statsmodels, and fitted parameters on the edge of the grid;
* direct GARCH and common-marginals claims.

Fresh windows are drawn from the TRAIN split with an audit-only key. The sealed test is not used.
"""
import glob
import os
import zipfile
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from covariancelab.covariance import dynamic, static
from covariancelab.covariance.dynamic import _dcc_nll, _garch_nll, garch_fit
from covariancelab.simulation import REGIMES, rng_for, simulate
from covariancelab.state_space.kalman import _ar1_filter, block_log_variance, fit_logvar_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables/phase2_audit"


def window(regime, n, rep, T=252):
    return simulate(regime, n, T, 63, rng_for(987, "train", "bench", regime, n, rep)).returns[:T]


def lw_cc_paper(X):
    """Ledoit and Wolf (2004, 'Honey, I shrunk the sample covariance matrix'), Appendix B, written with loops."""
    T, n = X.shape
    Y, m = X - X.mean(0), T - 1
    S = Y.T @ Y / m
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    rb = (R.sum() - n) / (n * (n - 1))
    F = rb * np.outer(d, d)
    np.fill_diagonal(F, np.diag(S))
    pi = np.array([[np.sum((Y[:, i] * Y[:, j]) ** 2) / m - S[i, j] ** 2 for j in range(n)] for i in range(n)])
    rho = np.trace(pi)
    for i in range(n):
        for j in range(n):
            if i != j:
                tii = np.sum(Y[:, i] ** 3 * Y[:, j]) / m - S[i, i] * S[i, j]
                tjj = np.sum(Y[:, j] ** 3 * Y[:, i]) / m - S[j, j] * S[i, j]
                rho += rb / 2 * (d[j] / d[i] * tii + d[i] / d[j] * tjj)
    k = (pi.sum() - rho) / np.sum((F - S) ** 2)
    lam = max(0.0, min(k / m, 1.0))
    return (1 - lam) * S + lam * F, lam


def nls_paper(X):
    """Analytical nonlinear shrinkage, Ledoit and Wolf (2020), Section 4.7, p < n case, scalar loops."""
    T, p = X.shape
    n = T - 1
    w, U = np.linalg.eigh(np.cov(X, rowvar=False))
    h, d = n ** (-1 / 3), np.empty(p)
    for i in range(p):
        f = H = 0.0
        for j in range(p):
            hj = h * w[j]
            x = (w[i] - w[j]) / hj
            f += 3 / (4 * np.sqrt(5)) * max(1 - x * x / 5, 0) / hj / p
            g = -3 * x / (10 * np.pi)
            if not np.isclose(abs(x), np.sqrt(5)):
                g += 3 / (4 * np.sqrt(5) * np.pi) * (1 - x * x / 5) * np.log(abs((np.sqrt(5) - x) / (np.sqrt(5) + x)))
            H += g / hj / p
        c = p / n
        d[i] = w[i] / ((np.pi * c * w[i] * f) ** 2 + (1 - c - np.pi * c * w[i] * H) ** 2)
    return (U * d) @ U.T


def references():
    a, b = {}, {}
    src = (ROOT / "data/cache/covCor_reference.py").read_text(encoding="utf-8").split("import pandas as pd\ndf = pd.read_csv")[0]
    exec(compile(src.replace("\r\n", "\n"), "covCor", "exec"), a)
    whl = glob.glob(str(ROOT / "data/cache/nls/*.whl"))[0]
    exec(compile(zipfile.ZipFile(whl).read("nonlinshrink/nonlinshrink.py").decode(), "nonlinshrink", "exec"), b)
    return a["covCor"], b["shrink_cov"]


def shrinkage():
    cov_cor, nls_ref = references()
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    rows = []
    for regime in REGIMES:
        for n in (10, 50):
            X = window(regime, n, 0)
            ours, lam = static.lw_constant_corr(X)
            paper, lam2 = lw_cc_paper(X)
            nl = static.nonlinear_shrinkage(X)
            rows.append({"regime": regime, "n": n, "lw_cc_vs_paper": rel(ours, paper), "lw_lambda": lam, "lambda_diff": abs(lam - lam2),
                         "lw_cc_vs_authors_code": rel(ours, np.asarray(cov_cor(pd.DataFrame(X)))),
                         "nls_vs_paper": rel(nl, nls_paper(X)), "nls_vs_package": rel(nl, nls_ref(X)),
                         "variances_preserved_lw_cc": rel(np.diag(ours), np.diag(static.sample_cov(X))),
                         "variances_changed_nls": rel(np.diag(nl), np.diag(static.sample_cov(X)))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shrinkage_checks.csv", index=False)
    print(df.drop(columns=["regime"]).groupby("n").max().T.to_string())


def full_dcc_nll(p, Z, Qb):
    a, b = p
    if a < 0 or b < 0 or a + b >= 0.9999:
        return 1e12
    T, n = Z.shape
    Q, out = Qb.copy(), 0.0
    for t in range(T):
        d = np.sqrt(np.diag(Q))
        R = Q / np.outer(d, d)
        L = np.linalg.cholesky(R)
        y = np.linalg.solve(L, Z[t])
        out += 2 * np.log(np.diag(L)).sum() + y @ y
        Q = (1 - a - b) * Qb + a * np.outer(Z[t], Z[t]) + b * Q
    return out


def spread_corr(X, a, p, H=63):
    """Average correlation forecast for all pairs at given DCC parameters, with version 1's GARCH stage."""
    T, n = X.shape
    Z = np.column_stack([X[:, i] / np.sqrt(garch_fit(X[:, i])["sigma2"][:-1]) for i in range(n)])
    Z /= np.sqrt(np.mean(Z**2, axis=0))
    Qb = Z.T @ Z / T
    b, Q = p - a, Qb.copy()
    for t in range(T):
        Q = (1 - p) * Qb + a * np.outer(Z[t], Z[t]) + b * Q
    m = dynamic.horizon_weight(p, H)
    return m * static.corr_from_cov(Q)[0] + (1 - m) * static.corr_from_cov(Qb)[0], Z, Qb


def dcc():
    rows, g_rows = [], []
    for regime in REGIMES:
        for rep in range(4):
            X = window(regime, 10, rep)
            _, info = dynamic.dcc_garch_cov(X, 63)
            a0, p0 = info["a"], info["a"] + info["b"]
            R0, Z, Qb = spread_corr(X, a0, p0)
            Zc, off = np.ascontiguousarray(Z), np.ascontiguousarray(np.diag(Qb, 1))
            f = lambda x: _dcc_nll(Zc, off, x[0], x[1] - x[0]) if 0 <= x[0] <= 0.25 and x[0] <= x[1] <= 0.999 else 1e12
            starts = [(a0, p0), (0.02, 0.95), (0.05, 0.9), (0.01, 0.99), (0.1, 0.7), (0.002, 0.5)]
            best = min((minimize(f, s, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000}) for s in starts), key=lambda r: r.fun)
            full = min((minimize(full_dcc_nll, s, args=(Z, Qb), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 150})
                        for s in ((0.02, 0.9), (0.01, 0.97))), key=lambda r: r.fun)
            af, bf = full.x
            Rf = spread_corr(X, af, af + bf)[0]
            perm = np.random.default_rng(rep).permutation(10)
            _, ip = dynamic.dcc_garch_cov(X[:, perm], 63)
            Rp = spread_corr(X, ip["a"], ip["a"] + ip["b"])[0]
            iu = np.triu_indices(10, 1)
            rows.append({"regime": regime, "rep": rep, "a": a0, "persistence": p0, "nll_gap_grid_minus_optimum": f((a0, p0)) - best.fun,
                         "a_full": af, "persistence_full": af + bf, "corr_rmsd_vs_full": float(np.sqrt(np.mean((R0 - Rf)[iu] ** 2))),
                         "a_permuted": ip["a"], "corr_rmsd_vs_permuted": float(np.sqrt(np.mean((R0 - Rp)[iu] ** 2))),
                         "at_grid_bound": bool(a0 >= 0.249 or p0 >= 0.9989 or a0 <= 1e-6)})
            for i in range(3):
                x = X[:, i]
                g = garch_fit(x)
                y2 = x**2 / g["vbar"]
                h = lambda q: _garch_nll(y2, 1.0, q[0], q[1] - q[0])[0] if 0 <= q[0] <= 0.35 and q[0] <= q[1] <= 0.9995 else 1e12
                o = min((minimize(h, s, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
                         for s in ((g["alpha"], g["alpha"] + g["beta"]), (0.05, 0.95), (0.1, 0.8), (0.02, 0.5))), key=lambda r: r.fun)
                g_rows.append({"regime": regime, "gap": g["nll"] - o.fun, "alpha": g["alpha"], "persistence": g["alpha"] + g["beta"]})
    df, g = pd.DataFrame(rows), pd.DataFrame(g_rows)
    df.to_csv(OUT / "dcc_checks.csv", index=False)
    g.to_csv(OUT / "garch_checks.csv", index=False)
    print(df[["nll_gap_grid_minus_optimum", "corr_rmsd_vs_full", "corr_rmsd_vs_permuted", "a", "persistence", "at_grid_bound"]].describe().round(5).to_string())
    print(df.groupby("regime")[["corr_rmsd_vs_full", "corr_rmsd_vs_permuted", "at_grid_bound"]].mean().round(4).to_string())
    print("GARCH likelihood gap", g.gap.describe().round(5).to_dict())


def kalman():
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    rows = []
    for regime in ("factor", "tv_factor_vol", "shock"):
        for rep in range(20):
            X = window(regime, 25, rep)
            R, d = static.corr_from_cov(static.sample_cov(X))
            f = (X / d) @ np.linalg.eigh(R)[1][:, -1]
            for m in (5, 10):
                y, r = block_log_variance(f, m)
                p = fit_logvar_model(y, r)
                ours = -_ar1_filter(np.ascontiguousarray(y), p["mu"], p["phi"], p["q"], r)[0]
                gap = np.nan
                if p["q"] > 1e-8:
                    s = SARIMAX(y - p["mu"], order=(1, 0, 0), measurement_error=True)
                    gap = abs(ours - s.loglike([p["phi"], r, p["q"]]))
                rows.append({"regime": regime, "block": m, "obs": len(y), "phi": p["phi"], "sd": np.sqrt(p["q"] / (1 - p["phi"] ** 2)), "loglik_diff_vs_statsmodels": gap})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kalman_checks.csv", index=False)
    df["phi_at_bound"] = (df.phi <= 0.3001) | (df.phi >= 0.9949)
    df["no_state_variation"] = df["sd"] < 1e-3
    print(df.groupby(["regime", "block"])[["phi_at_bound", "no_state_variation", "sd"]].mean().round(2).to_string(), "\nmax loglik diff", df.loglik_diff_vs_statsmodels.max())


if __name__ == "__main__":
    shrinkage()
    dcc()
    kalman()
