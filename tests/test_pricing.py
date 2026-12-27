import numpy as np
import pytest

from covariancelab.derivatives import Contract, Market, delta, mc_price, price, sobol_normals
from covariancelab.derivatives import analytic as an
from covariancelab.derivatives.montecarlo import mc_delta, psd_sqrt
from covariancelab.sensitivities import (correlation_sensitivity, effective_directions, fd_sensitivity,
                                         gaussian_error_variance, matrix_rank_directions, mixture_derivative,
                                         price_sensitivity, to_vech)

COV2 = np.array([[0.09, 0.03], [0.03, 0.0625]])
MKT2 = Market(np.array([100.0, 95.0]), 0.03, np.array([0.01, 0.02]))


def cov_n(n, rho=0.4, seed=0):
    s = np.random.default_rng(seed).uniform(0.15, 0.45, n)
    R = np.full((n, n), rho)
    np.fill_diagonal(R, 1)
    return R * np.outer(s, s)


def test_black_scholes_textbook_value():
    # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    assert an.bs_call(42, 40, 0.04, 0.5, 0.1) == pytest.approx(4.7594, abs=1e-4)
    assert an.bs_put(42, 40, 0.04, 0.5, 0.1) == pytest.approx(0.8086, abs=1e-4)


def test_put_call_parity_and_zero_vol():
    S, K, T, r, q = 100, 105, 0.7, 0.03, 0.01
    c, p = an.bs_call(S, K, 0.05, T, r, q), an.bs_put(S, K, 0.05, T, r, q)
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-12)
    assert an.bs_call(100, 90, 0.0, 1, 0.0) == pytest.approx(10.0)


def test_margrabe_reduces_to_black_scholes_with_riskless_leg():
    v = an.margrabe(100, 95 * np.exp(-0.03), 0.04, 1.0)
    assert v == pytest.approx(an.bs_call(100, 95, 0.04, 1.0, 0.03), abs=1e-12)


def test_spread_with_zero_strike_is_margrabe():
    m = price(Contract("exchange", (0, 1), 0.5), MKT2, COV2)
    s = price(Contract("spread", (0, 1), 0.5, strike=0.0), MKT2, COV2)
    assert s == pytest.approx(m, abs=1e-8)


@pytest.mark.parametrize("c", [
    Contract("call", (0,), 0.5, 100.0),
    Contract("exchange", (0, 1), 0.5),
    Contract("spread", (0, 1), 0.5, 5.0),
    Contract("worst_of", (0, 1), 0.5, 90.0),
])
def test_monte_carlo_matches_closed_form(c):
    # Pre-specified tolerance: four i.i.d. standard errors (conservative for Sobol draws).
    res = mc_price(c, MKT2, COV2, sobol_normals(2**15, 2, 7))
    assert abs(res.price - price(c, MKT2, COV2)) < 4 * res.stderr


def test_monte_carlo_converges():
    c = Contract("exchange", (0, 1), 0.5)
    ref = price(c, MKT2, COV2)
    rng = np.random.default_rng(1)

    def rmse(n):
        return np.sqrt(np.mean([(mc_price(c, MKT2, COV2, rng.standard_normal((n, 2))).price - ref) ** 2
                                for _ in range(60)]))
    # sixteen times more draws should cut RMSE about four-fold
    assert 2.5 < rmse(500) / rmse(8000) < 6.5


def test_control_variate_reduces_error_and_levy_is_close():
    n = 10
    cov, mkt = cov_n(n), Market(np.full(n, 100.0), 0.03)
    c = Contract("basket", tuple(range(n)), 0.25, 100.0, tuple(np.full(n, 0.1)))
    Z = sobol_normals(2**13, n, 3)
    plain, cv = mc_price(c, mkt, cov, Z, control_variate=False), mc_price(c, mkt, cov, Z)
    assert cv.stderr < plain.stderr / 10
    assert abs(plain.price - cv.price) < 4 * plain.stderr
    assert price(c, mkt, cov) == pytest.approx(cv.price, rel=0.01)


def test_deltas_match_bumps_and_pathwise():
    n = 4
    cov, mkt = cov_n(n), Market(np.array([100.0, 90.0, 110.0, 95.0]), 0.03, 0.01)
    cs = [Contract("call", (2,), 0.5, 105.0), Contract("exchange", (0, 1), 0.5),
          Contract("spread", (0, 1), 0.5, 5.0), Contract("basket", (0, 1, 2, 3), 0.5, 99.0, (0.25,) * 4)]
    Z = sobol_normals(2**15, n, 5)
    for c in cs:
        d = delta(c, mkt, cov)
        for k, i in enumerate(c.assets):
            up, dn = mkt.spot.copy(), mkt.spot.copy()
            up[i] += 1e-3
            dn[i] -= 1e-3
            fd = (price(c, Market(up, mkt.r, mkt.q), cov) - price(c, Market(dn, mkt.r, mkt.q), cov)) / 2e-3
            assert d[k] == pytest.approx(fd, abs=1e-5)
        np.testing.assert_allclose(mc_delta(c, mkt, cov, Z), d, atol=0.01)


def test_exchange_sensitivity_analytic_vs_finite_difference():
    c = Contract("exchange", (0, 1), 0.5)
    G = price_sensitivity(c, MKT2, COV2).G
    np.testing.assert_allclose(G, fd_sensitivity(lambda A: price(c, MKT2, A), COV2), rtol=1e-5)
    assert np.linalg.matrix_rank(G) == 1
    assert matrix_rank_directions(G) == pytest.approx(1.0)
    assert to_vech(G)[1] == pytest.approx(2 * G[0, 1])


def test_basket_sensitivity_vs_finite_difference_and_mc():
    n = 4
    cov, mkt = cov_n(n), Market(np.full(n, 100.0), 0.03)
    c = Contract("basket", tuple(range(n)), 0.25, 100.0, (0.4, 0.3, 0.2, 0.1))
    G = price_sensitivity(c, mkt, cov).G
    np.testing.assert_allclose(G, fd_sensitivity(lambda A: price(c, mkt, A), cov), rtol=1e-4)
    # Moment matching has a genuine ~2.5% bias in the diagonal terms (stable from 2^14 to 2^18 draws),
    # so this checks "approximately right", not equality.
    Z = sobol_normals(2**16, n, 1)
    np.testing.assert_allclose(G, fd_sensitivity(lambda A: mc_price(c, mkt, A, Z).price, cov, 1e-3), rtol=0.06)


def test_correlation_sensitivity_and_mixture_direction():
    c = Contract("exchange", (0, 1), 0.5)
    G = price_sensitivity(c, MKT2, COV2).G
    vol = np.sqrt(np.diag(COV2))
    drho = correlation_sensitivity(G, vol)[0, 1]

    def f(rho):
        A = COV2.copy()
        A[0, 1] = A[1, 0] = rho * vol[0] * vol[1]
        return price(c, MKT2, A)
    rho = COV2[0, 1] / vol.prod()
    assert drho == pytest.approx((f(rho + 1e-5) - f(rho - 1e-5)) / 2e-5, rel=1e-5)
    other = np.diag(np.diag(COV2))
    assert mixture_derivative(lambda A: price(c, MKT2, A), COV2, other, 1e-6) == pytest.approx(
        np.sum(G * (other - COV2)), rel=1e-3)


def test_effective_directions_bounds():
    assert effective_directions(np.diag([1.0, 0, 0])) == pytest.approx(1.0)
    assert effective_directions(np.eye(5)) == pytest.approx(5.0)


def test_gaussian_error_variance_formula():
    rng = np.random.default_rng(0)
    cov, G, T = cov_n(3), np.outer([1, -1, 0.5], [1, -1, 0.5]), 100
    L = np.linalg.cholesky(cov)
    vals = [np.sum(G * np.cov(rng.standard_normal((T, 3)) @ L.T, rowvar=False)) for _ in range(4000)]
    assert np.var(vals) == pytest.approx(gaussian_error_variance(G, cov, T), rel=0.1)


def test_psd_sqrt_handles_singular():
    A = np.ones((3, 3))
    L = psd_sqrt(A)
    np.testing.assert_allclose(L @ L.T, A, atol=1e-10)
