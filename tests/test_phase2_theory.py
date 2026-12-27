"""Numerical checks of every Phase II derivation in reports/phase2/theory.md."""
import numpy as np
import pytest

from covariancelab.covariance import dynamic, static
from covariancelab.derivatives.analytic import margrabe
from covariancelab.phase2 import theory as th


@pytest.mark.parametrize("s1,s2", [(0.25, 0.25), (0.2, 0.3)])
@pytest.mark.parametrize("rho", [0.5, 0.9, 0.99, 0.999])
def test_correlation_elasticity(s1, s2, rho):
    h = 1e-6
    fd = (np.log(th.spread_variance(s1, s2, rho + h)) - np.log(th.spread_variance(s1, s2, rho - h))) / (2 * h)
    assert th.dlogv_drho(s1, s2, rho) == pytest.approx(fd, rel=1e-5)
    if s1 == s2:
        assert th.dlogv_drho(s1, s2, rho) == pytest.approx(-1 / (1 - rho))
    assert th.spread_variance(s1, s2, rho) == pytest.approx(s1**2 + s2**2 - 2 * rho * s1 * s2)


def test_shrinkage_error_diverges_only_for_equal_vols():
    e = lambda s2, rho: th.spread_variance(0.25, s2, 0.8 * rho + 0.2 * 0.4) / th.spread_variance(0.25, s2, rho) - 1
    for s2 in (0.25, 0.35):
        for rho in (0.5, 0.9, 0.999):
            assert th.shrinkage_relative_error(0.25, s2, rho, 0.4, 0.2) == pytest.approx(e(s2, rho))
    assert th.shrinkage_relative_error(0.25, 0.25, 0.99, 0.4, 0.2) == pytest.approx(0.2 * 0.59 / 0.01)
    bound = th.shrinkage_relative_error_bound(0.25, 0.35, 0.4, 0.2)
    assert e(0.35, 0.999999) == pytest.approx(bound, rel=1e-3) and np.isfinite(bound)
    assert th.shrinkage_relative_error_bound(0.25, 0.25, 0.4, 0.2) == np.inf


def test_absolute_price_error_is_bounded_while_relative_diverges():
    S, s, tau, lam, rb = 100.0, 0.25, 0.25, 0.2, 0.4
    rho = np.array([0.5, 0.9, 0.99, 0.999, 0.99999])
    err = th.atm_shrinkage_price_error(S, s, rho, rb, lam, tau)
    v = th.spread_variance(s, s, rho)
    exact = margrabe(S, S, th.spread_variance(s, s, (1 - lam) * rho + lam * rb), tau) - margrabe(S, S, v, tau)
    assert np.allclose(err, exact, rtol=2e-3)
    assert np.all(np.diff(err) > 0)                                   # absolute error rises with rho ...
    assert err[-1] < S * np.sqrt(2 * lam * (1 - rb) * s * s * tau / (2 * np.pi))    # ... to a finite limit
    assert (exact / margrabe(S, S, v, tau))[-1] > 50                  # relative error does not stay finite


def test_sample_relative_variance_does_not_depend_on_rho():
    rng, T, R = np.random.default_rng(0), 60, 20000
    Z = rng.standard_normal((R, T, 2))
    for rho in (0.5, 0.99, 0.999):
        x = Z[..., 0] - rho * Z[..., 0] - np.sqrt(1 - rho**2) * Z[..., 1]
        q = x.var(axis=1, ddof=1) / th.spread_variance(1, 1, rho)
        assert q.mean() == pytest.approx(1, abs=0.005)
        assert q.var() == pytest.approx(th.sample_relative_variance(T), rel=0.05)


def test_ewma_relative_variance():
    lam = 0.94
    assert th.ewma_relative_variance(lam, 2000) == pytest.approx(2 * (1 - lam) / (1 + lam), rel=1e-6)


@pytest.mark.parametrize("rho", [0.5, 0.99, 0.999])
def test_direct_and_projected_estimators_are_identical(rho):
    """Direct sample/EWMA spread variance ARE the projected sample/EWMA matrices, not separate evidence."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 6))
    X[:, 1] = rho * X[:, 0] + np.sqrt(1 - rho**2) * X[:, 1]
    X = X * 0.01 + 0.0005
    a = np.zeros(6)
    a[:2] = 1, -1
    x = X @ a
    assert a @ static.sample_cov(X) @ a == pytest.approx(np.var(x, ddof=1), rel=1e-10)
    assert a @ dynamic.ewma_cov(X, 0.94) @ a == pytest.approx(dynamic.ewma_cov(x[:, None], 0.94)[0, 0], rel=1e-10)
    dcc = dynamic.dcc_garch_cov(X, 21)[0]
    assert abs(a @ dcc @ a / dynamic.garch_average_variance(x, 21) - 1) > 1e-6       # a genuine difference


def test_scalar_shrinkage_identity():
    """Derivative-specific linear shrinkage of one spread is scalar shrinkage of v toward the target's v."""
    X = np.random.default_rng(4).standard_normal((100, 5))
    S, a = static.sample_cov(X), np.array([1.0, -1, 0, 0, 0])
    F = static.constant_corr_target(S)
    assert a @ (0.7 * S + 0.3 * F) @ a == pytest.approx(0.7 * (a @ S @ a) + 0.3 * (a @ F @ a))


def test_known_intensity_always_helps_but_the_gain_vanishes_for_a_bad_target():
    for B2 in (0.0, 1.0, 100.0):
        l, ratio = th.optimal_scalar_shrinkage(1.0, B2)
        grid = np.linspace(0, 1, 100001)
        mse = (1 - grid) ** 2 + grid**2 * B2
        assert grid[mse.argmin()] == pytest.approx(l, abs=2e-5) and mse.min() == pytest.approx(ratio, abs=1e-6)
        assert ratio < 1


def test_price_derivatives_and_concavity_region():
    v, tau, h = 0.02, 0.25, 1e-5
    for m in (0.85, 1.0, 1.2):
        c, c1, c2 = th.price_derivatives(100 * m, 100.0, v, tau)
        f = lambda y: margrabe(100 * m, 100.0, y, tau)
        assert c == pytest.approx(f(v))
        assert c1 == pytest.approx((f(v + h) - f(v - h)) / (2 * h), rel=1e-5)
        assert c2 == pytest.approx((f(v + h) - 2 * f(v) + f(v - h)) / h**2, rel=1e-3)
    assert th.price_derivatives(100, 100, v, tau)[2] < 0 < th.price_derivatives(120, 100, v, tau)[2]


def test_delta_method_bias_of_an_unbiased_variance_estimate():
    """At the money the price of an unbiased variance is biased down by about 1/(4(T-1)) of the price."""
    T, v, tau = 60, 0.02, 0.25
    vh = v * np.random.default_rng(5).chisquare(T - 1, 2_000_000) / (T - 1)
    p = margrabe(100.0, 100.0, vh, tau)
    c = margrabe(100.0, 100.0, v, tau)
    b, var = th.delta_method_moments(100.0, 100.0, v, tau, 0.0, v**2 * th.sample_relative_variance(T))
    assert p.mean() - c == pytest.approx(b, rel=0.05) and b / c == pytest.approx(-1 / (4 * (T - 1)), rel=0.02)
    assert p.var() == pytest.approx(var, rel=0.05)


def test_mishedge_integral_is_pi_minus_three():
    from scipy.integrate import quad
    assert quad(lambda u: u * np.sqrt(1 - u) / (1 + u) ** 1.5, 0, 1)[0] == pytest.approx(th.MISHEDGE, abs=1e-9)


def test_hedging_error_formulas():
    """Mis-hedging adds in quadrature and is second order; price error is first order."""
    rng, n, tau, v, S = np.random.default_rng(6), 63, 0.25, 0.02, 1.0
    R = 60000
    z = rng.standard_normal((R // 2, n))
    dw = np.vstack([z, -z]) * np.sqrt(v * tau / n)
    X = S * np.exp(np.hstack([np.zeros((R, 1)), np.cumsum(dw - 0.5 * v * tau / n, axis=1)]))
    left = tau * (1 - np.arange(n) / n)
    from scipy.special import ndtr
    def pnl(e):
        s = np.sqrt(v * np.exp(e) * left)
        D = ndtr(np.log(X[:, :-1]) / s + 0.5 * s)
        return margrabe(S, S, v, tau) + (D * np.diff(X, axis=1)).sum(1) - np.maximum(X[:, -1] - S, 0)
    base = pnl(0.0)
    assert base.var() == pytest.approx(th.discrete_hedge_variance(S, v, tau, n), rel=0.06)
    for e in (-0.3, 0.3):
        p = pnl(e)
        assert abs(p.mean()) < 4 * p.std() / np.sqrt(R)                 # no first-order effect on mean P&L
        assert np.sqrt(np.mean(p**2) / np.mean(base**2)) == pytest.approx(th.hedge_rmse_inflation(e, n), rel=0.05)


def test_known_vol_crlb_approaches_direct_bound_near_one():
    """Knowing marginal volatilities yields almost no extra information about v as rho -> 1."""
    assert th.known_vol_crlb_ratio(0.5) == pytest.approx(0.90, abs=1e-12)
    assert th.known_vol_crlb_ratio(0.9) == pytest.approx(0.997237569, rel=1e-6)
    assert th.known_vol_crlb_ratio(0.99) == pytest.approx(0.99997475, rel=1e-6)
    assert th.known_vol_crlb_ratio(1.0) == pytest.approx(1.0)
    # Check Fisher information for bivariate normal with known unit vols: I(rho) = (1 + rho^2) / (1 - rho^2)^2
    # By change of variable v = 2(1 - rho), dv/drho = -2, so CRLB(v)/v^2 = (4 / I(rho)) / (4 (1-rho)^2 T) = (1+rho)^2 / ((1+rho^2) T)
    for rho in (0.5, 0.9, 0.99):
        fisher_rho = (1.0 + rho**2) / (1.0 - rho**2) ** 2
        crlb_rel = (4.0 / fisher_rho) / (4.0 * (1.0 - rho) ** 2)
        assert crlb_rel / 2.0 == pytest.approx(th.known_vol_crlb_ratio(rho), rel=1e-12)


def test_first_order_taylor_breaks_for_shrinkage_near_one():
    """At lambda=0.1, rho_bar=0.3, first-order Taylor overstates exact ATM relative price error dramatically near rho=1."""
    rhos = np.array([0.90, 0.95, 0.99, 0.999])
    rel_v, taylor_rel, sqrt_rel, exact_rel = th.first_order_vs_exact_atm_error(0.25, rhos, 0.3, 0.1, 0.25)
    assert rel_v == pytest.approx([0.6, 1.3, 6.9, 69.9], rel=1e-6)
    assert taylor_rel == pytest.approx([0.30, 0.65, 3.45, 34.95], rel=1e-6)
    assert sqrt_rel == pytest.approx([np.sqrt(1.6) - 1, np.sqrt(2.3) - 1, np.sqrt(7.9) - 1, np.sqrt(70.9) - 1], rel=1e-6)
    # Exact ATM Margrabe matches the square-root rule closely while first-order Taylor explodes
    assert np.allclose(exact_rel, sqrt_rel, rtol=0.02)
    assert taylor_rel[-1] > 4.5 * exact_rel[-1]


def test_heavy_tail_relative_variance_and_sum_difference_independence():
    """Equal-vol bivariate normal sum and difference are independent; heavy tails scale relative variance by (kappa-1)/T."""
    assert th.heavy_tail_relative_variance(252, 3.0) == pytest.approx(2.0 / 252)
    rng = np.random.default_rng(11)
    # Student-t with nu=6 has kurtosis 3 + 6/(nu-4) = 6, so (kappa-1)/T = 5/T
    nu, T, R = 6, 400, 10000
    scale = np.sqrt((nu - 2) / rng.chisquare(nu, (R, T)))
    z1, z2 = rng.standard_normal((R, T)), rng.standard_normal((R, T))
    for rho in (0.5, 0.99):
        r1 = scale * z1
        r2 = scale * (rho * z1 + np.sqrt(1 - rho**2) * z2)
        assert abs(np.corrcoef((r1 - r2).ravel(), (r1 + r2).ravel())[0, 1]) < 0.01
        q = (r1 - r2).var(axis=1, ddof=1) / th.spread_variance(1.0, 1.0, rho)
        assert q.var() == pytest.approx(th.heavy_tail_relative_variance(T, 6.0), rel=0.12)

