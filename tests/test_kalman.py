import numpy as np
import pytest

from covariancelab.state_space import (block_log_variance, fit_logvar_model, forecast_average_variance, kalman_filter,
                                       logvar_filter)


def test_one_step_by_hand():
    # prior N(1, 2), observation 3 with noise variance 1: gain 2/3
    r = kalman_filter([[3.0]], 0.5, 1.0, 0.1, 1.0, 1.0, 2.0)
    assert r["x"][0, 0] == pytest.approx(1 + 2 / 3 * 2)
    assert r["P"][0, 0, 0] == pytest.approx(2 / 3)
    assert r["x_next"][0] == pytest.approx(0.5 * (1 + 4 / 3))
    assert r["P_next"][0, 0] == pytest.approx(0.25 * 2 / 3 + 0.1)
    assert r["loglik"] == pytest.approx(-0.5 * (np.log(2 * np.pi * 3) + 4 / 3))


def test_scalar_filter_matches_general_filter_and_joint_gaussian():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    p = {"mu": 0.3, "phi": 0.9, "q": 0.05, "r": 0.5}
    s = logvar_filter(y, p)
    P0 = p["q"] / (1 - p["phi"] ** 2)
    g = kalman_filter(y - p["mu"], p["phi"], 1.0, p["q"], p["r"], 0.0, P0)
    np.testing.assert_allclose(s["h"], p["mu"] + g["x"][:, 0])
    np.testing.assert_allclose(s["P"], g["P"][:, 0, 0])
    # brute-force conditional expectation from the joint normal distribution
    lag = np.abs(np.subtract.outer(np.arange(40), np.arange(40)))
    C = P0 * p["phi"] ** lag
    assert s["h"][-1] == pytest.approx(p["mu"] + C[-1] @ np.linalg.solve(C + p["r"] * np.eye(40), y - p["mu"]))


def test_block_observation_moments():
    f = np.random.default_rng(1).normal(0, 2.0, 500_000)
    y, r = block_log_variance(f, 5)
    assert y.mean() == pytest.approx(np.log(4.0), abs=0.01)
    assert y.var() == pytest.approx(r, rel=0.02)


def _simulate(rng, blocks, phi=0.9, sd=0.8):
    h = np.zeros(blocks)
    for t in range(1, blocks):
        h[t] = phi * h[t - 1] + rng.normal(0, sd * np.sqrt(1 - phi**2))
    return h, (rng.standard_normal((blocks, 5)) * np.exp(h / 2)[:, None]).ravel()


def test_parameter_recovery_in_long_sample():
    _, f = _simulate(np.random.default_rng(2), 6000)
    y, r = block_log_variance(f, 5)
    p = fit_logvar_model(y, r)
    assert p["phi"] == pytest.approx(0.9, abs=0.03)
    assert np.sqrt(p["q"] / (1 - p["phi"] ** 2)) == pytest.approx(0.8, abs=0.08)


def test_filter_beats_raw_observations_and_retransformation_removes_bias():
    h, f = _simulate(np.random.default_rng(3), 4000)
    y, r = block_log_variance(f, 5)
    p = fit_logvar_model(y, r)
    o = logvar_filter(y, p)
    assert np.mean((o["h"] - h) ** 2) < 0.6 * np.mean((y - h) ** 2)
    naive, corrected = np.exp(o["h_pred"]).mean(), np.exp(o["h_pred"] + 0.5 * o["P_pred"]).mean()
    truth = np.exp(h).mean()
    assert abs(corrected - truth) < abs(naive - truth)


def test_constant_variance_forecast_is_close():
    f = np.random.default_rng(4).normal(0, 1.5, 5000)
    assert forecast_average_variance(f, 63)[0] == pytest.approx(2.25, rel=0.1)
