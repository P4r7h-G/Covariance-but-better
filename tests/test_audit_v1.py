"""Independent audit tests of version 1. References are computed here, not taken from the package."""
import hashlib
import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from covariancelab.config import find_root
from covariancelab.derivatives import analytic as an
from covariancelab.evaluation.inference import pooled_log_rmse_ratio

R, Q1, Q2 = 0.03, 0.01, 0.025


def lognormal_call(F, K, s):
    """E[(F exp(sZ - s^2/2) - K)^+] by adaptive integration above the kink."""
    k = np.log(K / F) / s + s / 2
    if k >= 12:
        return 0.0
    f = lambda z: (F * np.exp(s * z - s * s / 2) - K) * norm.pdf(z)
    lo = max(k, -12.0)
    return quad(f, lo, 12, epsabs=1e-13, epsrel=1e-12, limit=400, points=[min(max(lo + 1, 0.0), 11.9)])[0]


@pytest.mark.parametrize("K", [60.0, 100.0, 160.0])
@pytest.mark.parametrize("vol,T", [(0.1, 1 / 252), (0.27, 0.25), (0.6, 1.0)])
def test_black_scholes_against_direct_integration(K, vol, T):
    F = 100 * np.exp((R - Q1) * T)
    ref = np.exp(-R * T) * lognormal_call(F, K, vol * np.sqrt(T))
    assert float(an.bs_call(100.0, K, vol**2, T, R, Q1)) == pytest.approx(ref, abs=1e-9)
    c, p = float(an.bs_call(100.0, K, vol**2, T, R, Q1)), float(an.bs_put(100.0, K, vol**2, T, R, Q1))
    assert c - p == pytest.approx(100 * np.exp(-Q1 * T) - K * np.exp(-R * T), abs=1e-10)


@pytest.mark.parametrize("rho", [-0.5, 0.5, 0.92, 0.99, 0.999])
@pytest.mark.parametrize("v1,v2", [(0.2, 0.2), (0.15, 0.45)])
@pytest.mark.parametrize("T", [1 / 252, 0.25, 1.0])
def test_margrabe_identities_and_greeks(rho, v1, v2, T):
    P = lambda s1=100.0, s2=103.0, r=rho: float(an.margrabe(s1, s2, an.exchange_variance(v1**2, v2**2, r * v1 * v2), T, Q1, Q2))
    v = float(an.exchange_variance(v1**2, v2**2, rho * v1 * v2))
    ref = lognormal_call(100 * np.exp(-Q1 * T), 103 * np.exp(-Q2 * T), np.sqrt(v * T))
    assert P() == pytest.approx(ref, abs=1e-9)
    # swapping the legs, and homogeneity of degree one (Euler): price = S1 d1 + S2 d2
    swap = float(an.margrabe(103.0, 100.0, v, T, Q2, Q1))
    assert P() - swap == pytest.approx(100 * np.exp(-Q1 * T) - 103 * np.exp(-Q2 * T), abs=1e-10)
    d1, d2 = (float(x) for x in an.margrabe_deltas(100.0, 103.0, v, T, Q1, Q2))
    assert 100 * d1 + 103 * d2 == pytest.approx(P(), abs=1e-10)
    h = 1e-3 * 100 * np.sqrt(v * T)
    assert d1 == pytest.approx((P(100 + h) - P(100 - h)) / (2 * h), abs=1e-5)
    # correlation sensitivity: closed form written out separately
    s = np.sqrt(v * T)
    x = np.log(100 * np.exp(-Q1 * T) / (103 * np.exp(-Q2 * T))) / s + s / 2
    ref = -100 * np.exp(-Q1 * T) * norm.pdf(x) * v1 * v2 * T / s
    assert -2 * v1 * v2 * float(an.margrabe_dvar(100.0, 103.0, v, T, Q1, Q2)) == pytest.approx(ref, rel=1e-10, abs=1e-12)


def spread_reference(S1, S2, K, v1, v2, rho, T):
    """Condition on the S2 shock and split the integral where the conditional option crosses the money."""
    sq = np.sqrt(T)
    cs = v1 * np.sqrt(1 - rho**2) * sq
    F1 = lambda z: S1 * np.exp((R - Q1 - 0.5 * rho**2 * v1**2) * T + rho * v1 * sq * z)
    X = lambda z: S2 * np.exp((R - Q2 - 0.5 * v2**2) * T + v2 * sq * z) + K

    def f(z):
        d = np.log(F1(z) / X(z)) / cs + cs / 2
        return (F1(z) * norm.cdf(d) - X(z) * norm.cdf(d - cs)) * norm.pdf(z)
    g = np.linspace(-9, 9, 721)
    m = np.log(F1(g) / X(g)) / cs
    cuts = [-9.0, *g[np.flatnonzero(np.abs(np.diff(np.sign(m))) + np.abs(np.diff(np.sign(m - 6))) + np.abs(np.diff(np.sign(m + 6))) > 0)], 9.0]
    return np.exp(-R * T) * sum(quad(f, a, b, epsabs=1e-12, epsrel=1e-11, limit=300)[0] for a, b in zip(cuts, cuts[1:]))


@pytest.mark.parametrize("rho", [0.0, 0.65, 0.92])
def test_spread_quadrature_is_accurate_in_the_version_1_range(rho):
    for T in (1 / 252, 0.25):
        got = float(an.spread_call(100.0, 95.0, 5.0, 0.15**2, 0.45**2, rho * 0.15 * 0.45, T, R, Q1, Q2))
        assert got == pytest.approx(spread_reference(100.0, 95.0, 5.0, 0.15, 0.45, rho, T), abs=1e-8)


@pytest.mark.xfail(reason="version 1 limitation: 160 fixed nodes cannot resolve the kink when the conditional variance is tiny", strict=False)
def test_spread_quadrature_fails_near_perfect_correlation():
    got = float(an.spread_call(100.0, 95.0, 5.0, 0.15**2, 0.45**2, 0.999 * 0.15 * 0.45, 0.25, R, Q1, Q2))
    assert got == pytest.approx(spread_reference(100.0, 95.0, 5.0, 0.15, 0.45, 0.999, 0.25), abs=1e-6)


def test_moment_matched_basket_delta_against_simulation():
    rng = np.random.default_rng(3)
    n, T = 12, 0.25
    vol = rng.uniform(0.15, 0.5, n)
    cov = (0.4 + 0.6 * np.eye(n)) * np.outer(vol, vol)
    S, w = np.full(n, 100.0), np.full(n, 1 / n)
    X = rng.standard_normal((400_000, n)) @ np.linalg.cholesky(cov * T).T + (R - Q1 - 0.5 * np.diag(cov)) * T
    ST = S * np.exp(X)
    live = (ST @ w > 100.0)[:, None]
    y = np.exp(-R * T) * live * ST * w / S
    mc, se = y.mean(0), y.std(0) / np.sqrt(len(y))
    levy = an.levy_basket_delta(S, w, 100.0, cov, T, R, Q1)
    assert np.all(np.abs(levy - mc) < 4 * se + 0.01 * mc)


def test_replicate_bootstrap_matches_influence_function_and_naive_is_too_narrow():
    """Families share a path. Treating them as independent understates the error; the package does not."""
    rng = np.random.default_rng(0)
    n, K = 400, 5
    common = rng.standard_normal((n, 1))
    a = np.exp(0.6 * common + 0.3 * rng.standard_normal((n, K)))
    b = np.exp(0.3 * rng.standard_normal((n, K)))
    r = pooled_log_rmse_ratio([a], [b], draws=8000, seed=1)
    width = (np.log1p(r["pct_hi"]) - np.log1p(r["pct_lo"])) / 3.92
    inf = 0.5 * (a / a.mean(0) - b / b.mean(0))
    se = inf.mean(1).std(ddof=1) / np.sqrt(n)
    naive = np.sqrt((inf.var(0, ddof=1) / n).sum()) / K
    assert width == pytest.approx(se, rel=0.08)
    assert naive < 0.7 * se


@pytest.mark.parametrize("regime", ["high_corr_pairs", "shock"])
def test_no_deployable_estimate_changes_when_future_and_truth_change(regime, monkeypatch):
    """Scramble future returns and every hidden covariance: estimates made at time T must be identical."""
    from covariancelab.covariance.registry import REGISTRY
    from covariancelab.experiments import replicate as rp
    seen, original, sim0 = [], rp.estimate, rp.simulate

    def spy(name, w):
        e = original(name, w)
        seen.append((name, [e.for_contract(i).copy() for i in range(len(w.contracts))]))
        return e

    def scrambled(regime_, n, T, H, rng):
        s = sim0(regime_, n, T, H, rng)
        s.returns[T:] = np.random.default_rng(1).normal(0, 0.05, s.returns[T:].shape)
        s.states = np.array([np.eye(n) * 1e-3 for _ in s.states])
        return s
    monkeypatch.setattr(rp, "estimate", spy)
    cell = rp.Cell("core", regime, 10, 126)
    args = (cell, "train", 0, 5, list(REGISTRY), [], {}, 256, 256)
    rp.run_replicate(*args)
    first, seen[:] = list(seen), []
    monkeypatch.setattr(rp, "simulate", scrambled)
    rp.run_replicate(*args)
    assert [n for n, _ in first] == [n for n, _ in seen] == list(REGISTRY)
    for (name, a), (_, b) in zip(first, seen):
        assert all(np.array_equal(x, y) for x, y in zip(a, b)), name


def test_recorded_protocol_hash_and_order():
    meta = find_root() / "results/metadata/research"
    seal = json.loads((meta / "protocol_seal.json").read_text())
    raw = (meta / "protocol.json").read_bytes()
    # git may rewrite line endings on checkout, so accept either form of the same text
    forms = {hashlib.sha256(x).hexdigest() for x in (raw, raw.replace(b"\r\n", b"\n"), raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))}
    assert seal["sha256"] in forms
    run, log = json.loads((meta / "run_test.json").read_text()), json.loads((meta / "test_access_log.json").read_text())
    sel = json.loads((meta / "selection.json").read_text())
    assert sel["recorded_utc"] <= seal["sealed_utc"] <= log[0]["utc"] <= run["started_utc"]
    assert len(log) == 1 and run["cells_run_now"] == run["cells_total"] == 68
