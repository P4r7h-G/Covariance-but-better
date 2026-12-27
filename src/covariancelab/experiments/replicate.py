"""One simulation replicate: estimate, value, compare with the reference, and hedge.

The simulator object is only touched in blocks marked REFERENCE or ORACLE. Estimators receive a
:class:`Workspace` built from the return window.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from .. import TRADING_DAYS
from ..covariance import static
from ..covariance.registry import Estimate, Workspace, estimate
from ..derivatives import analytic as an
from ..derivatives.contracts import Contract, Market, delta, payoff, price
from ..derivatives.montecarlo import mc_price, sobol_normals, terminal_prices
from ..hedging import delta_path, hedge_pnl, hold_between_rebalances
from ..optimisation.shrinkage import frobenius_oracle_intensity, price_oracle_intensity
from ..sensitivities import effective_directions, gaussian_error_variance, price_sensitivity
from ..simulation import DYNAMIC_REGIMES, rng_for, simulate

R, Q, DT = 0.03, 0.01, 1.0 / TRADING_DAYS


@dataclass(frozen=True)
class Cell:
    stage: str
    regime: str
    n: int
    T: int
    H: int = 63
    m: float = 1.0
    hedge: bool = False

    @property
    def key(self) -> str:
        return f"{self.stage}_{self.regime}_n{self.n}_T{self.T}_H{self.H}_m{self.m:g}"


def make_book(n: int, H: int, m: float, rng) -> tuple[np.ndarray, list[Contract]]:
    """Spots and contracts. Odd assets start at 100/m, so m is spot moneyness for two-asset contracts."""
    spot = np.where(np.arange(n) % 2 == 0, 100.0, 100.0 / m)
    tau = H * DT
    k = min(5, n // 2)
    ev = 2 * rng.choice(n // 2, k, replace=False)
    local = [(int(i), int(i) + 1) for i in ev]                 # same sector / same pair block
    perm = np.roll(np.arange(n // 2), 1 + int(rng.integers(max(n // 2 - 1, 1))))
    across = [(int(i), int(2 * perm[i // 2] + 1)) for i in ev]
    book = [Contract("call", (int(i),), tau, 100.0 / m, family="call") for i in ev]
    book += [Contract("exchange", p, tau, family="exchange_within") for p in local]
    book += [Contract("exchange", p, tau, family="exchange_across") for p in across]
    book += [Contract("spread", p, tau, 5.0, family="spread") for p in local + across]
    book += [Contract("worst_of", p, tau, 90.0 / m, family="worst_of") for p in local]
    eq = np.full(n, 1.0 / n)
    w = 0.6 ** np.arange(n)
    conc = (w / w.sum())[rng.permutation(n)]
    for fam, ww in (("basket_equal", eq), ("basket_concentrated", conc)):
        book.append(Contract("basket", tuple(range(n)), tau, float(ww @ spot) / m, tuple(ww), family=fam))
    return spot, book


@lru_cache(maxsize=8)
def _normals(paths, n, seed):
    return sobol_normals(paths, n, seed)


def price_book(book, mkt, est: Estimate, Z) -> np.ndarray:
    """Prices for annualised contract-specific covariances. Baskets by Monte Carlo on common normals ``Z``."""
    out = np.empty(len(book))
    S, r, q = mkt.spot, mkt.r, mkt.div()
    groups = {}
    for i, c in enumerate(book):
        groups.setdefault(c.kind, []).append(i)
    for kind, ids in groups.items():
        V = [book[i].sub(est.for_contract(i)) * TRADING_DAYS for i in ids]
        T = book[ids[0]].maturity
        a = np.array([book[i].assets[0] for i in ids])
        v1 = np.array([v[0, 0] for v in V])
        K = np.array([book[i].strike for i in ids])
        if kind == "call":
            out[ids] = an.bs_call(S[a], K, v1, T, r, q[a])
        elif kind in ("exchange", "spread"):
            b = np.array([book[i].assets[1] for i in ids])
            v2, c12 = np.array([v[1, 1] for v in V]), np.array([v[0, 1] for v in V])
            if kind == "exchange":
                out[ids] = an.margrabe(S[a], S[b], np.maximum(an.exchange_variance(v1, v2, c12), 0), T, q[a], q[b])
            else:
                out[ids] = an.spread_call(S[a], S[b], K, v1, v2, c12, T, r, q[a][:, None], q[b][:, None])
        elif kind == "worst_of":
            out[ids] = [price(book[i], mkt, est.for_contract(i) * TRADING_DAYS) for i in ids]
        else:
            cache = {}
            for i in ids:
                C = est.for_contract(i)
                if id(C) not in cache:
                    cache[id(C)] = terminal_prices(mkt, C * TRADING_DAYS, T, Z, with_log=True)
                out[i] = mc_price(book[i], mkt, C * TRADING_DAYS, Z, paths=cache[id(C)]).price
    return out


def _matrix_metrics(C, Sigma, fut):
    out = {"frob_rel": float(np.sum((C - Sigma) ** 2) / np.sum(Sigma**2)), "stein": np.nan, "log_score": np.nan}
    w = np.linalg.eigvalsh(C)
    out["min_eig_rel"] = float(w[0] / w[-1])
    out["condition"] = float(w[-1] / w[0]) if w[0] > 1e-10 * w[-1] else np.inf
    if np.isfinite(out["condition"]):
        P = np.linalg.inv(C)
        ld = float(np.log(w).sum())
        A = P @ Sigma
        out["stein"] = float(np.trace(A) - np.linalg.slogdet(A)[1] - len(C)) / len(C)
        out["log_score"] = 0.5 * (ld + float(np.mean(np.einsum("ti,ij,tj->t", fut, P, fut)))) / len(C)
    return out


def _oracle_estimates(cell, w: Workspace, Sigma, book, mkt):
    """ORACLE intensities: true covariance in the theoretical formula, feasible sample and target matrices."""
    Fp = static.constant_corr_target(Sigma)
    lf = frobenius_oracle_intensity(Sigma, Fp, cell.T)
    ls = []
    for c in book:
        g = price_sensitivity(c, mkt, Sigma * TRADING_DAYS)
        ls.append(price_oracle_intensity(g.G, c.sub(Sigma), c.sub(Fp), cell.T))
    return {"oracle_lambda_price": w.shrink_by_contract(ls),
            "oracle_lambda_frob": Estimate((1 - lf) * w.S + lf * w.F_cc, info={"lambda": lf})}, np.array(ls), lf


def run_replicate(cell: Cell, split: str, rep: int, seed: int, estimators: list[str], hedge_estimators: list[str],
                  opts: dict, paths: int = 4096, ref_paths: int = 32768) -> dict[str, list[dict]]:
    rng = rng_for(seed, split, cell.key, rep)
    sim = simulate(cell.regime, cell.n, cell.T, cell.H, rng)
    spot, book = make_book(cell.n, cell.H, cell.m, rng)
    mkt = Market(spot, R, Q)
    past = sim.returns[: cell.T].copy()
    w = Workspace(past, book, mkt, cell.H, opts)
    base = {**{k: v for k, v in asdict(cell).items() if k != "hedge"}, "split": split, "rep": rep}
    static_regime = cell.regime not in DYNAMIC_REGIMES

    # REFERENCE values: true integrated covariance, independent and larger Monte Carlo draw
    Sigma = sim.average_cov(cell.T, cell.T + cell.H)
    fut = sim.returns[cell.T:]
    Z = _normals(paths, cell.n, rng_seed(seed, split, "paths"))
    Zr = _normals(ref_paths, cell.n, rng_seed(seed, "reference", "paths"))
    truth = price_book(book, mkt, Estimate(Sigma), Zr)
    sens = [price_sensitivity(c, mkt, Sigma * TRADING_DAYS) for c in book]
    dir_ = [c.direction(mkt) for c in book]
    v_true = np.array([a @ c.sub(Sigma) @ a for a, c in zip(dir_, book)])
    hedgeable = [i for i, c in enumerate(book) if c.kind != "worst_of"]
    d_true = {i: delta(book[i], mkt, Sigma * TRADING_DAYS) for i in hedgeable}
    fams = np.array([c.family for c in book])

    ests = {name: estimate(name, w) for name in estimators}
    lam_p = lam_f = None
    if static_regime:
        extra, lam_p, lam_f = _oracle_estimates(cell, w, Sigma, book, mkt)
        ests.update(extra)

    P, M, G = [], [], []
    for name, e in ests.items():
        err = price_book(book, mkt, e, Z) - truth
        first = np.array([g.dot(e.for_contract(i) - Sigma) * TRADING_DAYS for i, g in enumerate(sens)])
        v_err = np.array([a @ c.sub(e.for_contract(i)) @ a for i, (a, c) in enumerate(zip(dir_, book))]) / v_true - 1
        d_err = np.full(len(book), np.nan)
        for i in hedgeable:
            d_err[i] = np.sum((delta(book[i], mkt, e.for_contract(i) * TRADING_DAYS) - d_true[i]) ** 2)
        lam = np.broadcast_to(np.asarray(e.info.get("lambda", np.nan), float), len(book))
        for f in dict.fromkeys(fams):
            k = fams == f
            P.append({**base, "estimator": name, "family": f, "err": err[k].mean(), "abs_err": np.abs(err[k]).mean(),
                      "sq_err": np.mean(err[k] ** 2), "rel_abs_err": np.mean(np.abs(err[k]) / np.maximum(truth[k], 0.25)),
                      "first_order_sq": np.mean(first[k] ** 2), "nonlinear_sq": np.mean((err[k] - first[k]) ** 2),
                      "var_err": v_err[k].mean(), "var_sq": np.mean(v_err[k] ** 2), "delta_sq": d_err[k].mean(),
                      "lambda": lam[k].mean()})
        M.append({**base, "estimator": name, **_matrix_metrics(e.cov, Sigma, fut)})
    for f in dict.fromkeys(fams):
        k = np.flatnonzero(fams == f)
        G.append({**base, "family": f, "price": truth[k].mean(),
                  "eff_directions": np.mean([effective_directions(sens[i].G) for i in k]),
                  "error_sd_first_order": np.mean([np.sqrt(gaussian_error_variance(
                      sens[i].G, book[i].sub(Sigma) * TRADING_DAYS, cell.T)) for i in k]),
                  "lambda_price_oracle": np.nan if lam_p is None else lam_p[k].mean(),
                  "lambda_frob_oracle": np.nan if lam_f is None else lam_f})
    out = {"pricing": P, "matrix": M, "diagnostics": G}
    if cell.hedge and hedge_estimators:
        out["hedging"] = _hedge(cell, sim, spot, book, base, hedge_estimators, opts)
    return out


def rng_seed(seed: int, split: str, tag: str) -> int:
    return int(rng_for(seed, split, tag).integers(2**31))


def _hedge(cell, sim, spot, book, base, names, opts, every=21) -> list[dict]:
    """Short-option delta hedges on one realised path, re-estimating every 21 days from past data only."""
    T, H = cell.T, cell.H
    fam_first = {}
    for c in book:
        if c.kind != "worst_of":
            fam_first.setdefault(c.family, c)
    cs = list(fam_first.values())
    var = sim.variances(T, T + H)
    steps = sim.returns[T:] + (R - Q) * DT - 0.5 * var          # risk-neutral drift: P&L is hedging error only
    S = spot * np.exp(np.vstack([np.zeros(cell.n), np.cumsum(steps, axis=0)]))
    owner = np.arange(H) // every
    per = {n: [[] for _ in cs] for n in [*names, "oracle_cov"]}
    for d in range(0, H, every):
        rem = H - d
        live = [Contract(c.kind, c.assets, rem * DT, c.strike, c.weights, family=c.family) for c in cs]
        w = Workspace(sim.returns[d: T + d].copy(), live, Market(S[d].copy(), R, Q), rem, opts)
        for n in names:
            e = estimate(n, w)
            for i in range(len(cs)):
                per[n][i].append(e.for_contract(i) * TRADING_DAYS)
        true = sim.average_cov(T + d, T + H) * TRADING_DAYS      # ORACLE
        for i in range(len(cs)):
            per["oracle_cov"][i].append(true)
    Sigma0 = sim.average_cov(T, T + H) * TRADING_DAYS
    rows = []
    for i, c in enumerate(cs):
        prem = price(c, Market(spot, R, Q), Sigma0)              # identical premium for every estimator
        pay = float(payoff(c, S[-1]))
        for n, mats in per.items():
            D = delta_path(c, S, mats[i], owner, R, Q, DT)
            for f in (1, 5):
                pnl, fv, to = hedge_pnl(S[:, c.idx], hold_between_rebalances(D, f), prem, pay, R, Q, DT)
                rows.append({**base, "estimator": n, "family": c.family, "rebalance": f, "pnl0": pnl,
                             "fv_turnover": fv, "turnover": to, "premium": prem})
    return rows
