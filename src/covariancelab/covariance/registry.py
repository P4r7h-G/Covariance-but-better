"""Estimator registry.

Each estimator is a function of a :class:`Workspace`, which holds a window of past returns, the
contracts to be valued, current spots and the forecast horizon. A workspace has no attribute that
could carry the simulator's true covariance or future returns, so leakage is excluded by construction.
All matrices are average DAILY covariances over the horizon.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .. import TRADING_DAYS
from ..derivatives.contracts import Contract, Market, delta
from ..optimisation.shrinkage import (Quadratic, combine, cv_quadratic, frobenius_quadratic, projection_quadratic)
from ..sensitivities import price_sensitivity
from ..state_space import forecast_average_variance
from . import dynamic, rmt, static

DEFAULTS = {"ewma_lambda": 0.94, "combined_alpha": 0.5, "kalman_block": 5, "jackknife_blocks": 20, "cv_folds": 5}


@dataclass
class Estimate:
    """A default matrix plus optional contract-specific matrices."""

    cov: np.ndarray
    by_contract: dict[int, np.ndarray] = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def for_contract(self, i: int) -> np.ndarray:
        return self.by_contract.get(i, self.cov)


class Workspace:
    def __init__(self, returns: np.ndarray, contracts: list[Contract], mkt: Market, H: int, opts: dict | None = None):
        self.X = np.asarray(returns, float)
        self.T, self.n = self.X.shape
        self.contracts, self.mkt, self.H = contracts, mkt, int(H)
        self.opts = {**DEFAULTS, **(opts or {})}

    # ---- static building blocks -------------------------------------------------
    @cached_property
    def S(self):
        return static.sample_cov(self.X)

    @cached_property
    def F_cc(self):
        return static.constant_corr_target(self.S)

    @cached_property
    def lw_lambda(self):
        return static.lw_constant_corr_intensity(self.X)

    @cached_property
    def lw_cc(self):
        return (1 - self.lw_lambda) * self.S + self.lw_lambda * self.F_cc

    @cached_property
    def corr(self):
        return static.corr_from_cov(self.S)

    @cached_property
    def eig(self):
        return np.linalg.eigh(self.corr[0])

    @cached_property
    def k_bn(self):
        return rmt.bai_ng_factor_count(self.eig[0], self.T)

    @cached_property
    def k_mp(self):
        return rmt.mp_factor_count(self.eig[0], self.T)

    def factor_target(self, k, clean=False):
        R, d = self.corr
        return rmt.factor_correlation(R, k, self.T, self.eig, clean) * np.outer(d, d)

    # ---- resampled covariances ---------------------------------------------------
    def _blocks(self, J):
        """(leave-one-block-out, block-only) covariances about the full-window mean."""
        Y = self.X - self.X.mean(0)
        parts = np.array_split(np.arange(self.T), min(J, self.T // 2))
        C = np.array([Y[p].T @ Y[p] for p in parts])
        m = np.array([len(p) for p in parts])[:, None, None]
        return (C.sum(0) - C) / (self.T - m), C / m

    @cached_property
    def S_jk(self):
        return self._blocks(self.opts["jackknife_blocks"])[0]

    @cached_property
    def F_cc_jk(self):
        return np.array([static.constant_corr_target(s) for s in self.S_jk])

    def F_factor_jk(self, k):
        out = np.empty_like(self.S_jk)
        for i, s in enumerate(self.S_jk):
            R, d = static.corr_from_cov(s)
            out[i] = rmt.factor_correlation(R, k, self.T) * np.outer(d, d)
        return out

    @cached_property
    def cv_parts(self):
        tr, val = self._blocks(self.opts["cv_folds"])
        return tr, np.array([static.constant_corr_target(s) for s in tr]), val

    # ---- derivative-specific pieces ------------------------------------------------
    @cached_property
    def sens(self):
        """Price sensitivities evaluated at the (deployable) conventional shrinkage estimate."""
        A = self.lw_cc * TRADING_DAYS
        return [price_sensitivity(c, self.mkt, A) for c in self.contracts]

    def price_quads(self, F, F_jk) -> list[Quadratic]:
        return [projection_quadratic(g.dot(self.S), g.dot(F), g.dot(self.S_jk), g.dot(F_jk)) for g in self.sens]

    @cached_property
    def quads_cc(self):
        return self.price_quads(self.F_cc, self.F_cc_jk)

    @cached_property
    def frob_cc(self):
        return frobenius_quadratic(self.S, self.F_cc, self.S_jk, self.F_cc_jk)

    def hedge_quad(self, i) -> Quadratic:
        """One-day delta-hedge error variance, (dDelta)' diag(S) Sigma diag(S) (dDelta), linearised in Sigma."""
        c = self.contracts[i]
        A = self.lw_cc
        ann = TRADING_DAYS
        base = delta(c, self.mkt, A * ann)
        eps = 1e-3
        L = np.linalg.cholesky(c.sub(A) + 1e-12 * np.eye(len(c.assets)))
        W = np.asarray(self.mkt.spot)[c.idx][:, None] * L

        def J(M):   # directional derivative of the risk-weighted delta along M - A; affine offsets cancel
            return (delta(c, self.mkt, (A + eps * (M - A)) * ann) - base) @ W / eps
        if len(c.assets) <= 2:                  # few parameters: build the Jacobian once
            k = len(c.assets)
            iu, ju = np.triu_indices(k)
            B = []
            for i_, j_ in zip(iu, ju):
                E = np.zeros_like(A)
                E[c.idx[i_], c.idx[j_]] = E[c.idx[j_], c.idx[i_]] = 1.0
                h = 1e-3 * float(np.mean(np.diag(c.sub(A))))
                B.append((delta(c, self.mkt, (A + h * E) * ann) - base) @ W / h)
            B = np.array(B)
            vec = lambda M: np.asarray(M)[..., c.idx[iu], c.idx[ju]] @ B
            return projection_quadratic(vec(self.S), vec(self.F_cc), vec(self.S_jk), vec(self.F_cc_jk))
        s, f = J(self.S), J(self.F_cc)
        sj, fj = np.array([J(M) for M in self.S_jk]), np.array([J(M) for M in self.F_cc_jk])
        return projection_quadratic(s, f, sj, fj)

    def shrink_by_contract(self, lambdas, F=None, base=None) -> Estimate:
        F = self.F_cc if F is None else F
        base = self.lw_cc if base is None else base
        return Estimate(base, {i: (1 - l) * self.S + l * F for i, l in enumerate(lambdas)},
                        {"lambda": np.asarray(lambdas)})

    # ---- Kalman factor-volatility update --------------------------------------------
    def factor_scale(self, k, how):
        """sqrt(forecast variance / sample variance) of the k leading principal components."""
        Q = self.eig[1][:, -k:]
        f = (self.X / self.corr[1]) @ Q
        v = f.var(0, ddof=1)
        if how == "kalman":
            fc = [forecast_average_variance(f[:, j], self.H, self.opts["kalman_block"])[0] for j in range(k)]
        else:
            fc = np.diag(dynamic.ewma_cov(f, self.opts["ewma_lambda"]))
        return Q, np.sqrt(np.asarray(fc) / v)

    def dynamic_congruence(self, k, how="kalman"):
        """A = D (I + Q (diag(s) - I) Q') D^-1, so A Sigma A' is PSD for every PSD Sigma."""
        if k == 0:
            return np.eye(self.n)
        Q, s = self.factor_scale(k, how)
        d = self.corr[1]
        return d[:, None] * (np.eye(self.n) + (Q * (s - 1)) @ Q.T) / d


REGISTRY = {}


def register(name, group, label):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "group": group, "label": label}
        return fn
    return deco


# ---- conventional ---------------------------------------------------------------------
register("sample", "conventional", "Sample covariance")(lambda w: Estimate(w.S))
register("diagonal", "conventional", "Diagonal")(lambda w: Estimate(static.diagonal_cov(w.X)))
register("lw_identity", "conventional", "Ledoit-Wolf linear (identity)")(
    lambda w: Estimate(static.lw_identity(w.X)[0]))
register("lw_cc", "conventional", "Ledoit-Wolf constant correlation")(
    lambda w: Estimate(w.lw_cc, info={"lambda": w.lw_lambda}))
register("nls", "conventional", "Ledoit-Wolf 2020 nonlinear")(lambda w: Estimate(static.nonlinear_shrinkage(w.X)))
register("ewma", "conventional", "EWMA")(lambda w: Estimate(dynamic.ewma_cov(w.X, w.opts["ewma_lambda"])))
register("factor_pca", "conventional", "PCA factor (Bai-Ng)")(lambda w: Estimate(w.factor_target(w.k_bn)))


@register("dcc", "conventional", "DCC-GARCH (composite likelihood)")
def _dcc(w):
    cov, info = dynamic.dcc_garch_cov(w.X, w.H)
    return Estimate(cov, info=info)


@register("direct_garch", "conventional", "Direct GARCH on payoff projection")
def _direct(w):
    """Rescale the contract's sample block so its projected variance equals a univariate GARCH forecast.

    The plain sample variance (or EWMA) of the projection is algebraically identical to projecting the
    sample (or EWMA) matrix, so only a genuinely different univariate model adds information.
    """
    out = {}
    for i, c in enumerate(w.contracts):
        a = c.direction(w.mkt)
        x = w.X[:, c.idx] @ a
        v0 = float(a @ c.sub(w.S) @ a)
        out[i] = w.S * dynamic.garch_average_variance(x, w.H) / max(v0, 1e-16)
    return Estimate(w.S, out)


# ---- random matrix theory ---------------------------------------------------------------
register("rmt_clip", "rmt", "RMT eigenvalue clipping")(lambda w: Estimate(rmt.rmt_clip_cov(w.S, w.T)))
register("factor_mp", "rmt", "PCA factor (MP count)")(lambda w: Estimate(w.factor_target(w.k_mp)))
register("factor_mp_clean", "rmt", "MP factor + cleaned residual")(
    lambda w: Estimate(w.factor_target(w.k_mp, clean=True)))


# ---- derivative-specific shrinkage to the constant-correlation target ----------------------
@register("frob_jack", "control", "Frobenius shrinkage (jackknife control)")
def _fj(w):
    l = w.frob_cc.argmin()
    return Estimate((1 - l) * w.S + l * w.F_cc, info={"lambda": l})


@register("ds_price", "derivative", "Price-sensitive (per contract)")
def _dsp(w):
    return w.shrink_by_contract([q.argmin(w.lw_lambda) for q in w.quads_cc])


@register("ds_price_cv", "derivative", "Price-sensitive (block CV)")
def _dscv(w):
    tr, f, val = w.cv_parts
    return w.shrink_by_contract([cv_quadratic(g.dot(tr), g.dot(f), g.dot(val)).argmin(w.lw_lambda) for g in w.sens])


@register("ds_hedge", "derivative", "Hedge-sensitive (per contract)")
def _dsh(w):
    return w.shrink_by_contract([w.hedge_quad(i).argmin(w.lw_lambda) for i in range(len(w.contracts))])


@register("ds_combined", "derivative", "Combined Frobenius + price")
def _dsc(w):
    a = w.opts["combined_alpha"]
    return w.shrink_by_contract([combine([(a, w.frob_cc), (1 - a, q)]).argmin(w.lw_lambda) for q in w.quads_cc])


@register("ds_book", "derivative", "Book-level sensitivity-weighted")
def _dsb(w):
    q = Quadratic(sum(q.n for q in w.quads_cc), sum(q.d for q in w.quads_cc), sum(q.scale for q in w.quads_cc))
    l = q.argmin(w.lw_lambda)
    return Estimate((1 - l) * w.S + l * w.F_cc, info={"lambda": l})


# ---- factor volatility models ---------------------------------------------------------------
@register("factor_ewma", "dynamic", "PCA factor + EWMA factor variance")
def _fe(w):
    A = w.dynamic_congruence(w.k_bn, "ewma")
    return Estimate(A @ w.factor_target(w.k_bn) @ A.T)


@register("kalman_factor", "dynamic", "PCA factor + Kalman factor variance")
def _kf(w):
    A = w.dynamic_congruence(w.k_bn, "kalman")
    return Estimate(A @ w.factor_target(w.k_bn) @ A.T)


# ---- ablation: shrinkage of S towards a factor target -----------------------------------------
def _ablation(use_rmt, use_kalman, use_deriv):
    def fn(w):
        k = w.k_mp if use_rmt else w.k_bn
        key = f"_abl_{k}"
        if key not in w.__dict__:              # target and jackknife are shared between cells
            F, Fj = w.factor_target(k), w.F_factor_jk(k)
            w.__dict__[key] = (F, frobenius_quadratic(w.S, F, w.S_jk, Fj).argmin(), w.price_quads(F, Fj))
        F, l0, quads = w.__dict__[key]
        base = (1 - l0) * w.S + l0 * F
        est = (w.shrink_by_contract([q.argmin(l0) for q in quads], F, base) if use_deriv
               else Estimate(base, info={"lambda": l0}))
        if use_kalman:
            A = w.dynamic_congruence(k)
            est = Estimate(A @ est.cov @ A.T, {i: A @ m @ A.T for i, m in est.by_contract.items()}, est.info)
        return est
    return fn


ABLATION = {}
for _r in (0, 1):
    for _k in (0, 1):
        for _d in (0, 1):
            _name = f"abl_{_r}{_k}{_d}"
            _lab = " + ".join(x for x, on in (("RMT", _r), ("Kalman", _k), ("Derivative", _d)) if on) or "None"
            ABLATION[_name] = _lab
            register(_name, "ablation", f"Ablation: {_lab}")(_ablation(_r, _k, _d))


def estimate(name: str, w: Workspace) -> Estimate:
    """Run an estimator. ``"ewma@ewma_lambda=0.97"`` overrides one option (used for validation-set tuning)."""
    if "@" in name:
        name, kv = name.split("@")
        k, v = kv.split("=")
        if k in ("jackknife_blocks", "cv_folds"):
            raise ValueError("cached resampling options cannot be overridden per estimator")
        w2 = Workspace(w.X, w.contracts, w.mkt, w.H, {**w.opts, k: type(DEFAULTS[k])(float(v))})
        cached = {a: b for a, b in w.__dict__.items() if a not in w2.__dict__ and not a.startswith("_abl_")}
        w2.__dict__.update(cached)              # none of the shared pieces depend on the overridden option
        w = w2
    return REGISTRY[name]["fn"](w)


def labels() -> dict[str, str]:
    out = {k: v["label"] for k, v in REGISTRY.items()}
    out.update({"oracle_lambda_price": "ORACLE price intensity", "oracle_lambda_frob": "ORACLE Frobenius intensity",
                "oracle_cov": "ORACLE true covariance"})
    return out
