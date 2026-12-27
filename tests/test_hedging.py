import numpy as np
import pytest

from covariancelab.derivatives import Contract, Market, payoff, price
from covariancelab.derivatives import analytic as an
from covariancelab.hedging import delta_path, hedge_ledger, hedge_pnl, hold_between_rebalances


def path(H, sigma, r, q, rng, n=1, S0=100.0):
    dt = 1 / 252
    z = rng.standard_normal((H, n)) * sigma * np.sqrt(dt) + (r - q - 0.5 * sigma**2) * dt
    return S0 * np.exp(np.vstack([np.zeros(n), np.cumsum(z, 0)]))


def test_cash_account_by_hand():
    S = np.array([[100.0], [110.0], [105.0]])
    D = np.array([[0.5], [0.8]])
    r, q, dt, c = 0.05, 0.02, 1 / 252, 0.001
    out = hedge_ledger(S, D, 6.0, 5.0, r, q, dt, c)
    g, dv = np.exp(r * dt), np.expm1(q * dt)
    cash = 6 - 50 - 0.05
    cash = cash * g + 0.5 * 110 * dv
    cash = cash - 0.3 * 110 - 0.001 * 33
    cash = cash * g + 0.8 * 105 * dv
    cash = cash + 84 - 0.084
    assert out["pnl"] == pytest.approx(cash - 5.0, abs=1e-12)
    assert out["turnover"] == pytest.approx(50 + 33 + 84)
    assert out["costs"] == pytest.approx(0.001 * 167)


def test_vectorised_pnl_equals_ledger_for_any_cost():
    rng = np.random.default_rng(0)
    S, D = path(40, 0.3, 0.03, 0.01, rng, 3), rng.normal(size=(40, 3))
    p0, fv, to = hedge_pnl(S, D, 4.0, 2.0, 0.03, 0.01, 1 / 252)
    for c in (0.0, 0.0005, 0.002):
        led = hedge_ledger(S, D, 4.0, 2.0, 0.03, 0.01, 1 / 252, c)
        assert led["pnl"] == pytest.approx(p0 - c * fv, abs=1e-10)
        assert led["turnover"] == pytest.approx(to)


def test_unhedged_and_static_replication():
    S = path(20, 0.2, 0.03, 0.0, np.random.default_rng(1))
    T = 20 / 252
    # no hedge: premium grows at r and the payoff is paid
    p, _, _ = hedge_pnl(S, np.zeros((20, 1)), 3.0, 1.5, 0.03, 0.0, 1 / 252)
    assert p == pytest.approx(3 * np.exp(0.03 * T) - 1.5)
    # deep in-the-money call is a forward: holding one share replicates it exactly
    K = 1.0
    prem = float(an.bs_call(100, K, 0.04, T, 0.03))
    p, _, _ = hedge_pnl(S, np.ones((20, 1)), prem, S[-1, 0] - K, 0.03, 0.0, 1 / 252)
    assert p == pytest.approx(0, abs=1e-9)


def test_exact_delta_hedge_is_unbiased_and_beats_wrong_volatility():
    rng = np.random.default_rng(2)
    H, sig = 63, 0.3
    c = Contract("call", (0,), H / 252, 100.0)
    prem = price(c, Market(np.array([100.0]), 0.03, 0.01), np.array([[sig**2]]))
    res = {}
    paths = [path(H, sig, 0.03, 0.01, rng) for _ in range(1500)]
    for v in (sig, 3 * sig):
        cov = [np.array([[v**2]])]
        res[v] = np.array([hedge_pnl(S, delta_path(c, S, cov, np.zeros(H, int), 0.03, 0.01, 1 / 252), prem,
                                     payoff(c, S[-1]), 0.03, 0.01, 1 / 252)[0] for S in paths])
    assert abs(res[sig].mean()) < 4 * res[sig].std() / np.sqrt(1500)
    assert res[sig].std() < 0.2 * prem
    assert res[3 * sig].std() > 1.3 * res[sig].std()


def test_delta_path_uses_only_current_information():
    rng = np.random.default_rng(3)
    S = path(30, 0.25, 0.03, 0.0, rng, 2)
    c = Contract("exchange", (0, 1), 30 / 252)
    cov = [np.array([[0.06, 0.02], [0.02, 0.07]])]
    D = delta_path(c, S, cov, np.zeros(30, int), 0.03, 0.0, 1 / 252)
    S2 = S.copy()
    S2[11:] *= 1.7                       # change the future after day 10
    D2 = delta_path(c, S2, cov, np.zeros(30, int), 0.03, 0.0, 1 / 252)
    np.testing.assert_array_equal(D[:11], D2[:11])


def test_hold_between_rebalances():
    D = np.arange(10.0)[:, None]
    np.testing.assert_array_equal(hold_between_rebalances(D, 5)[:, 0], [0] * 5 + [5] * 5)
    np.testing.assert_array_equal(hold_between_rebalances(D, 1), D)
