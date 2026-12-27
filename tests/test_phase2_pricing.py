"""Tests for Phase II kink-split spread-option pricing (M1) and per-replicate Sobol draws (m1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from covariancelab.config import find_root
from covariancelab.derivatives.analytic import exchange_variance, margrabe, margrabe_deltas
from covariancelab.phase2.pricing import (
    _find_spread_kinks,
    per_replicate_sobol_normals,
    spread_call_accurate,
)

R, Q1, Q2 = 0.03, 0.01, 0.025


def _ref_quad_spread(S1, S2, K, v1, v2, rho, T, r, q1, q2):
    rT = np.sqrt(T)
    s2 = v2 * rT
    beta = rho * v1 * rT
    s_cond = np.sqrt(max(v1**2 * (1.0 - rho**2) * T, 0.0))
    disc = np.exp(-r * T)
    pts = _find_spread_kinks(S1, S2, K, beta, s2, r, q1, q2, T, s_cond)

    def eval_pt(z):
        F1 = S1 * np.exp((r - q1) * T + beta * z - 0.5 * beta**2)
        X2 = S2 * np.exp((r - q2) * T + s2 * z - 0.5 * s2**2)
        d1 = np.log(F1 / (X2 + K)) / s_cond + 0.5 * s_cond
        n1, n2 = ndtr(d1), ndtr(d1 - s_cond)
        phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        return phi * max(F1 * n1 - (X2 + K) * n2, 0.0), phi * F1 * n1 / S1, -phi * X2 * n2 / S2

    res = [0.0, 0.0, 0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        for k in range(3):
            v, _ = quad(lambda z, kk=k: eval_pt(z)[kk], a, b, epsabs=1e-13, epsrel=1e-13, limit=100)
            res[k] += disc * v
    return tuple(res)


def test_spread_call_matches_all_audit_mpmath_references():
    """Verify absolute price and delta error < 1e-8 across all 720 audit mpmath reference checks."""
    p = find_root() / "results" / "tables" / "phase2_audit" / "pricing_checks.csv"
    df = pd.read_csv(p)
    sp = df[df["kind"] == "spread"]
    assert len(sp) == 720
    max_err = {"price": 0.0, "delta1": 0.0, "delta2": 0.0}
    for (S1, S2, K, v1, v2, rho, days), g in sp.groupby(["S1", "S2", "K", "v1", "v2", "rho", "days"]):
        T = days / 365.0
        price, d1, d2 = spread_call_accurate(S1, S2, K, v1**2, v2**2, rho * v1 * v2, T, R, Q1, Q2, with_delta=True)
        got = {"price": price, "delta1": d1, "delta2": d2}
        for _, row in g.iterrows():
            q = row["quantity"]
            max_err[q] = max(max_err[q], abs(got[q] - row["reference"]))
    assert max_err["price"] < 1e-8
    assert max_err["delta1"] < 1e-8
    assert max_err["delta2"] < 1e-8


@pytest.mark.parametrize("rho", [0.95, 0.99, 0.999, 0.9999])
@pytest.mark.parametrize("vols", [(0.15, 0.45), (0.50, 0.20), (0.20, 0.20)])
@pytest.mark.parametrize("days", [1, 5, 21, 91])
def test_spread_call_extreme_correlation_unequal_vols_short_maturity(rho, vols, days):
    v1, v2 = vols
    T = days / 365.0
    for S2 in (85.0, 95.0, 100.0):
        got = spread_call_accurate(100.0, S2, 5.0, v1**2, v2**2, rho * v1 * v2, T, R, Q1, Q2, with_delta=True)
        ref = _ref_quad_spread(100.0, S2, 5.0, v1, v2, rho, T, R, Q1, Q2)
        for g, r_ in zip(got, ref):
            assert abs(g - r_) < 1e-8


def test_spread_call_zero_and_negative_strike_and_finite_diff_deltas():
    v1, v2, rho, T = 0.22, 0.35, 0.995, 21 / 365.0
    c12 = rho * v1 * v2
    # K == 0 reduces to exact Margrabe
    p0, d1_0, d2_0 = spread_call_accurate(100.0, 98.0, 0.0, v1**2, v2**2, c12, T, R, Q1, Q2, with_delta=True)
    sv = exchange_variance(v1**2, v2**2, c12)
    assert p0 == pytest.approx(margrabe(100.0, 98.0, sv, T, Q1, Q2), abs=1e-13)
    md1, md2 = margrabe_deltas(100.0, 98.0, sv, T, Q1, Q2)
    assert d1_0 == pytest.approx(md1, abs=1e-13) and d2_0 == pytest.approx(md2, abs=1e-13)

    # K < 0 satisfies leg-swap parity and finite-difference deltas
    K = -4.0
    pm, d1m, d2m = spread_call_accurate(100.0, 98.0, K, v1**2, v2**2, c12, T, R, Q1, Q2, with_delta=True)
    p_sw = spread_call_accurate(98.0, 100.0, -K, v2**2, v1**2, c12, T, R, Q2, Q1, with_delta=False)
    parity = p_sw + 100.0 * np.exp(-Q1 * T) - 98.0 * np.exp(-Q2 * T) - K * np.exp(-R * T)
    assert pm == pytest.approx(parity, abs=1e-12)

    eps = 1e-4
    fd1 = (spread_call_accurate(100.0 + eps, 98.0, 5.0, v1**2, v2**2, c12, T, R, Q1, Q2)
           - spread_call_accurate(100.0 - eps, 98.0, 5.0, v1**2, v2**2, c12, T, R, Q1, Q2)) / (2 * eps)
    fd2 = (spread_call_accurate(100.0, 98.0 + eps, 5.0, v1**2, v2**2, c12, T, R, Q1, Q2)
           - spread_call_accurate(100.0, 98.0 - eps, 5.0, v1**2, v2**2, c12, T, R, Q1, Q2)) / (2 * eps)
    _, d1, d2 = spread_call_accurate(100.0, 98.0, 5.0, v1**2, v2**2, c12, T, R, Q1, Q2, with_delta=True)
    assert abs(d1 - fd1) < 1e-7 and abs(d2 - fd2) < 1e-7


def test_per_replicate_sobol_draws_are_paired_within_and_independent_across_replicates():
    z0 = per_replicate_sobol_normals(256, 3, 20260409, "development", "cell_0", 0)
    z0_again = per_replicate_sobol_normals(256, 3, 20260409, "development", "cell_0", 0)
    z1 = per_replicate_sobol_normals(256, 3, 20260409, "development", "cell_0", 1)
    assert np.array_equal(z0, z0_again)
    assert not np.allclose(z0, z1)
    assert np.allclose(z0[:128] + z0[128:], 0.0, atol=1e-12)
    assert abs(np.corrcoef(z0.ravel(), z1.ravel())[0, 1]) < 0.15
