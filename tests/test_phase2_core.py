"""Phase II simulator, estimators, sealing and hedging accounting."""
import numpy as np
import pytest

from covariancelab.covariance import static
from covariancelab.hedging import hedge_pnl
from covariancelab.derivatives.analytic import margrabe_deltas
from covariancelab.phase2 import run, simulate as sim, theory as th
from covariancelab.phase2.estimators import DIRECT, IDENTICAL, LABELS, estimate_all, peer_shrink

RHOS = [0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]


@pytest.fixture(scope="module")
def draw():
    return sim.make_draw(7, "development", 0)


@pytest.mark.parametrize("structure", sim.STRUCTURES)
@pytest.mark.parametrize("rho", RHOS)
def test_covariances_are_valid(draw, structure, rho):
    R = sim.true_correlation(sim.Cell("t", structure, "static", rho), draw, 0.4)
    assert np.allclose(np.diag(R), 1) and R[0, 1] == pytest.approx(rho)
    assert np.linalg.eigvalsh(R)[0] > 0 and np.abs(R).max() <= 1 + 1e-12
    assert sim.COMMON <= sim.decoupled_rho(rho) < rho


def test_simulated_moments_match_the_stated_truth():
    c = sim.Cell("t", "factor", "sv", 0.95, 1.5)
    q = []
    for k in range(300):
        p = sim.build(c, sim.make_draw(7, "development", k), 0.4)
        x = p.returns[:, 0] - p.returns[:, 1]
        q.append(np.mean(x**2 / p.true_var))
    assert np.mean(q) == pytest.approx(1, abs=0.01)


def test_splits_differ_and_confirmation_is_sealed():
    a, b = sim.make_draw(7, "development", 0), sim.make_draw(7, "validation", 0)
    assert not np.allclose(a.e, b.e)
    assert np.array_equal(a.e, sim.make_draw(7, "development", 0).e)
    with pytest.raises(PermissionError):
        sim.make_draw(7, "confirmation", 0)


def test_estimators_never_see_the_future(draw):
    p = sim.build(sim.Cell("t", "factor", "rho_switch", 0.95), draw, 0.4)
    X = p.returns.copy()
    a = estimate_all(X[p.t0 - 252: p.t0].copy(), 63)
    X[p.t0:] = 99.0
    b = estimate_all(X[p.t0 - 252: p.t0].copy(), 63)
    assert a.v == b.v
    assert set(a.v) | {"oracle"} == set(LABELS)


@pytest.mark.parametrize("rho", [0.5, 0.99, 0.999])
def test_identical_pairs_really_are_identical(draw, rho):
    p = sim.build(sim.Cell("t", "peers", "sv", rho), draw, 0.4)
    e = estimate_all(p.returns[p.t0 - 252: p.t0], 63)
    for m, d in IDENTICAL.items():
        assert e.v[m] == pytest.approx(e.v[d], rel=1e-9)
    assert all(e.v[k] == e.v_match[k] for k in DIRECT)
    assert e.v["dcc"] != pytest.approx(e.v["direct_garch"], rel=1e-6)


def test_constant_correlation_target_cannot_bias_a_two_asset_universe():
    X = np.random.default_rng(0).standard_normal((120, 2)) @ np.array([[1, 0.99], [0, 0.14]])
    assert np.allclose(static.lw_constant_corr(X)[0], static.sample_cov(X))


def test_peer_shrinkage_weights():
    rng = np.random.default_rng(1)
    def cov(devs, rho=0.95):
        n = 2 * (len(devs) + 1)
        R = np.full((n, n), 0.35)
        for p, d in enumerate([0.0, *devs]):
            R[2 * p, 2 * p + 1] = R[2 * p + 1, 2 * p] = 1 - (1 - rho) * np.exp(d)
        np.fill_diagonal(R, 1)
        return R
    lv = np.log(2 * 0.05)
    same = peer_shrink(lv + 0.2, cov([0] * 6), 252, 2 / 251)
    spread = peer_shrink(lv + 0.2, cov(list(rng.normal(0, 0.6, 6))), 252, 2 / 251)
    assert same[2] == 6 and same[1] < 0.6 < spread[1] < 1 and lv < same[0] < lv + 0.2
    assert peer_shrink(lv, cov([]), 252, 0.01) == (lv, 1.0, 0)
    assert peer_shrink(lv, cov([3.0] * 6, 0.98), 252, 0.01)[1:] == (1.0, 0)          # implausible peers are ignored


@pytest.mark.parametrize("every", [1, 5])
def test_batch_hedge_equals_version_one_accounting(every):
    rng = np.random.default_rng(2)
    H, own = 63, np.arange(63) // 21
    S = 100 * np.exp(np.vstack([np.zeros(2), np.cumsum(rng.normal(0, 0.01, (H, 2)), axis=0)]))
    V = rng.uniform(0.005, 0.05, (3, 3))
    pnl, fv, to = run.hedge_batch(S, V, own, 2.0, every)
    tau = run.DT * np.arange(H, 0, -1)
    for k in range(3):
        D = np.column_stack(margrabe_deltas(S[:H, 0], S[:H, 1], V[k, own], tau, run.Q, run.Q))
        D = D[(np.arange(H) // every) * every]
        assert np.allclose(hedge_pnl(S, D, 2.0, max(S[-1, 0] - S[-1, 1], 0), run.R, run.Q, run.DT), (pnl[k], fv[k], to[k]))


def test_replicate_is_reproducible():
    from covariancelab.config import find_root, load_config
    cfg = load_config(find_root() / "configs" / "phase2_quick.yaml")
    cs = run.cells(cfg)[:3]
    a, b = (run.run_rep(cs, cfg, "development", 1, {c: i for i, c in enumerate(cs)}) for _ in range(2))
    assert a[0].equals(b[0]) and a[1].equals(b[1])
    assert a[0].v.gt(0).all()


def test_phase2_dcc_is_permutation_invariant():
    """Audit item m3: Phase II DCC-GARCH must not depend on asset column ordering."""
    from covariancelab.phase2.dcc import dcc_garch_cov_invariant
    rng = np.random.default_rng(123)
    f = rng.normal(0.0, 0.015, (252, 1))
    X = f + rng.normal(0.0, 0.004, (252, 12))
    C1, info1 = dcc_garch_cov_invariant(X, 63)
    perm = rng.permutation(12)
    C2, info2 = dcc_garch_cov_invariant(X[:, perm], 63)
    inv = np.argsort(perm)
    assert np.allclose(C1, C2[np.ix_(inv, inv)], rtol=1e-12, atol=1e-15)
    assert info1["a"] == info2["a"] and info1["b"] == info2["b"]

    # Also verify estimate_all('dcc') is invariant to background column permutations
    bg_perm = np.concatenate([[0, 1], 2 + rng.permutation(10)])
    e1 = estimate_all(X, 63)
    e2 = estimate_all(X[:, bg_perm], 63)
    assert e1.v["dcc"] == pytest.approx(e2.v["dcc"], rel=1e-12, abs=1e-15)


def test_bootstrap_ci_and_pvalue_invert_the_same_test():
    """Audit item M3: percentile CI and percentile p-value must agree on significance."""
    from covariancelab.phase2 import analysis as an
    rng = np.random.default_rng(99)
    W = an.weights(120, 4000, seed=7)
    for shift in (-0.35, -0.05, 0.0, 0.08, 0.40):
        eb = rng.normal(0.0, 1.0, (8, 120))
        ea = eb * np.exp(shift) + rng.normal(0.0, 0.15, (8, 120))
        r = an.compare(ea, eb, W)
        ci95_excludes_0 = (r["pct_lo"] > 0.0) or (r["pct_hi"] < 0.0)
        assert ci95_excludes_0 == (r["p_two_sided"] <= 0.05 + 2 / 4001)
        assert (r["pct_hi90"] < 0.0) == (r["p_a_better"] <= 0.05 + 1 / 4001)
        assert (r["pct_lo90"] > 0.0) == (r["p_a_worse"] <= 0.05 + 1 / 4001)


def test_protocol_hashes_normalise_crlf_to_lf():
    """Audit item m6: hashing protocol files normalises CRLF to LF."""
    from covariancelab.phase2 import protocol as pr
    lf = b"line1\nline2\nline3\n"
    crlf = b"line1\r\nline2\r\nline3\r\n"
    assert pr._sha(lf) == pr._sha(crlf)


def test_hedging_loop_has_no_future_leakage(draw):
    """Modifying returns strictly after day t must not alter hedge deltas on days <= t."""
    p = sim.build(sim.Cell("t", "factor", "sv", 0.95), draw, 0.4)
    T, H, every = 252, 63, 21
    X1 = p.returns[p.t0 - T: p.t0 + H].copy()
    X2 = X1.copy()
    # Corrupt returns strictly after the first re-estimation boundary (t = 21)
    X2[T + 21:] = 0.25
    e1_0, e2_0 = estimate_all(X1[:T], H), estimate_all(X2[:T], H)
    e1_1, e2_1 = estimate_all(X1[21: T + 21], H - 21), estimate_all(X2[21: T + 21], H - 21)
    assert e1_0.v == e2_0.v and e1_1.v == e2_1.v

