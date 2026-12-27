import numpy as np
import pytest

from covariancelab.covariance import dynamic, rmt, static
from covariancelab.covariance.registry import REGISTRY, Estimate, Workspace, estimate
from covariancelab.derivatives import Contract, Market
from covariancelab.optimisation import (Quadratic, frobenius_oracle_intensity, price_oracle_intensity)
from covariancelab.simulation import REGIMES, rng_for, simulate


def make(n=10, T=252, regime="factor", seed=0):
    sim = simulate(regime, n, T, 63, np.random.default_rng(seed))
    H = 63 / 252
    cs = [Contract("call", (0,), H, 100.0), Contract("exchange", (0, 1), H), Contract("spread", (2, 3), H, 5.0),
          Contract("basket", tuple(range(n)), H, 100.0, tuple(np.full(n, 1 / n)))]
    return sim, Workspace(sim.returns[:T], cs, Market(np.full(n, 100.0)), 63)


@pytest.mark.parametrize("regime", REGIMES)
def test_simulated_covariances_are_valid(regime):
    sim = simulate(regime, 12, 100, 20, np.random.default_rng(3))
    for t in (0, 60, 119):
        C = sim.true_cov(t)
        assert np.allclose(C, C.T) and np.linalg.eigvalsh(C)[0] > 0
    np.testing.assert_allclose(sim.average_cov(100, 120), np.mean([sim.true_cov(t) for t in range(100, 120)], axis=0))
    np.testing.assert_allclose(sim.variances(5, 8)[1], np.diag(sim.true_cov(6)))


def test_simulated_returns_match_true_covariance():
    for regime in ("factor", "student_t"):
        sim = simulate(regime, 4, 60000, 1, np.random.default_rng(1))
        np.testing.assert_allclose(static.sample_cov(sim.returns), sim.true_cov(0), rtol=0.12, atol=1e-6)


@pytest.mark.parametrize("n,T", [(10, 252), (40, 30)])
@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_estimator_is_symmetric_psd_with_valid_correlations(name, n, T):
    _, w = make(n, T)
    est = estimate(name, w)
    for C in [est.cov, *est.by_contract.values()]:
        np.testing.assert_allclose(C, C.T, atol=1e-14)
        assert np.linalg.eigvalsh(C)[0] > -1e-10 * np.trace(C)
        R, _ = static.corr_from_cov(C)
        assert np.abs(R).max() <= 1 + 1e-9


def test_shrinkage_endpoints():
    _, w = make()
    e = w.shrink_by_contract([0.0, 1.0, 0.5, 0.0])
    np.testing.assert_allclose(e.for_contract(0), w.S)
    np.testing.assert_allclose(e.for_contract(1), w.F_cc)
    np.testing.assert_allclose(e.for_contract(2), 0.5 * (w.S + w.F_cc))
    assert Quadratic(5, 1, 1).argmin() == 1.0 and Quadratic(-1, 1, 1).argmin() == 0.0
    assert Quadratic(0, 0, 1).argmin(0.3) == 0.3


def test_constant_corr_target_leaves_variances_so_calls_are_a_negative_control():
    _, w = make()
    np.testing.assert_allclose(np.diag(w.F_cc), np.diag(w.S))
    assert w.quads_cc[0].d == pytest.approx(0, abs=1e-20)


def test_exchange_price_and_hedge_intensities_coincide():
    # price and both deltas of an exchange option depend on Sigma only through a'Sigma a
    _, w = make(seed=4)
    assert w.hedge_quad(1).argmin() == pytest.approx(w.quads_cc[1].argmin(), abs=0.02)


def test_oracle_intensity_formula_minimises_simulated_loss():
    rng = np.random.default_rng(0)
    n, T = 5, 60
    Sigma = simulate("sector_block", n, 5, 1, rng).true_cov(0) * 1e4
    F, a = static.constant_corr_target(Sigma) * 1.1, np.array([1, -1, 0, 0, 0.0])
    G = np.outer(a, a)
    L = np.linalg.cholesky(Sigma)
    S = np.array([static.sample_cov(rng.standard_normal((T, n)) @ L.T) for _ in range(20000)])
    grid = np.linspace(0, 1, 201)
    e, b = np.einsum("ij,kij->k", G, S) - np.sum(G * Sigma), np.sum(G * (F - Sigma))
    price_loss = [np.mean(((1 - l) * e + l * b) ** 2) for l in grid]
    frob = [np.mean(np.sum(((1 - l) * (S - Sigma) + l * (F - Sigma)) ** 2, (1, 2))) for l in grid]
    assert grid[np.argmin(price_loss)] == pytest.approx(price_oracle_intensity(G, Sigma, F, T), abs=0.03)
    assert grid[np.argmin(frob)] == pytest.approx(frobenius_oracle_intensity(Sigma, F, T), abs=0.03)


def test_jackknife_frobenius_intensity_close_to_ledoit_wolf():
    d = [(w.frob_cc.argmin() - w.lw_lambda) for w in (make(25, 252, "sector_block", s)[1] for s in range(10))]
    assert abs(np.mean(d)) < 0.05


def test_direct_sample_projection_equals_projected_matrix():
    _, w = make()
    a = w.contracts[1].direction(w.mkt)
    x = w.X[:, w.contracts[1].idx] @ a
    assert np.var(x, ddof=1) == pytest.approx(a @ w.contracts[1].sub(w.S) @ a)
    lam = 0.94
    assert dynamic.ewma_cov(x[:, None], lam)[0, 0] == pytest.approx(
        a @ w.contracts[1].sub(dynamic.ewma_cov(w.X, lam)) @ a)


def test_nonlinear_shrinkage_beats_sample_in_frobenius():
    wins = []
    for s in range(10):
        sim, w = make(50, 120, "factor", s)
        T = sim.true_cov(0)
        wins.append(np.sum((static.nonlinear_shrinkage(w.X) - T) ** 2) < np.sum((w.S - T) ** 2))
    assert np.mean(wins) >= 0.8


def test_marchenko_pastur():
    a, b = rmt.mp_edges(50, 200)
    x = np.linspace(a, b, 20001)
    assert np.trapezoid(rmt.mp_density(x, 50, 200), x) == pytest.approx(1.0, abs=1e-3)
    a, b = rmt.mp_edges(200, 50)            # N > T: continuous mass is T/N, the rest sits at zero
    x = np.linspace(a, b, 20001)
    assert np.trapezoid(rmt.mp_density(x, 200, 50), x) == pytest.approx(0.25, abs=1e-3)
    noise = np.corrcoef(np.random.default_rng(0).standard_normal((400, 80)), rowvar=False)
    assert rmt.mp_factor_count(np.linalg.eigvalsh(noise), 400) <= 1


def test_clip_correlation_unit_diagonal_when_n_exceeds_t():
    _, w = make(40, 30)
    R = rmt.clip_correlation(w.corr[0], 30)
    np.testing.assert_allclose(np.diag(R), 1.0)
    assert np.linalg.eigvalsh(R)[0] > 0


def test_garch_matches_arch_package():
    from arch import arch_model
    rng = np.random.default_rng(5)
    x, s2 = np.empty(4000), 1.0
    for t in range(4000):
        x[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = 0.02 + 0.08 * x[t] ** 2 + 0.90 * s2
    g = dynamic.garch_fit(x)
    p = arch_model(x, mean="Zero", rescale=False).fit(disp="off").params
    assert g["alpha"] == pytest.approx(p["alpha[1]"], abs=0.03)
    assert g["beta"] == pytest.approx(p["beta[1]"], abs=0.05)


def test_dcc_recursion_unrolled_equals_loop():
    _, w = make(5, 200, "corr_switch", 2)
    cov, info = dynamic.dcc_garch_cov(w.X, 1)
    Z = np.column_stack([w.X[:, i] / np.sqrt(dynamic.garch_fit(w.X[:, i])["sigma2"][:-1]) for i in range(5)])
    Z /= np.sqrt((Z**2).mean(0))
    Qb = Z.T @ Z / 200
    Q = Qb.copy()
    for z in Z:
        Q = (1 - info["a"] - info["b"]) * Qb + info["a"] * np.outer(z, z) + info["b"] * Q
    np.testing.assert_allclose(static.corr_from_cov(cov)[0], static.corr_from_cov(Q)[0], atol=1e-8)


def test_workspace_only_sees_past_returns():
    sim, w = make()
    fut = sim.returns.copy()
    fut[252:] = 99.0                       # corrupt the future: nothing may change
    w2 = Workspace(fut[:252], w.contracts, w.mkt, 63)
    for name in ("ds_price", "abl_111", "dcc", "kalman_factor"):
        np.testing.assert_array_equal(estimate(name, w).cov, estimate(name, w2).cov)
    assert not any("true" in k or "oracle" in k for k in dir(w))


def test_seed_streams_are_disjoint_and_reproducible():
    a = rng_for(1, "train", "x", 0).standard_normal(5)
    np.testing.assert_array_equal(a, rng_for(1, "train", "x", 0).standard_normal(5))
    for split in ("validation", "test", "reference"):
        assert not np.allclose(a, rng_for(1, split, "x", 0).standard_normal(5))
    assert isinstance(estimate("lw_cc", make()[1]), Estimate)
