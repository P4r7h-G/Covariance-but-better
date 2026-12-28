import numpy as np

from covariancelab.diagnostics.distortion import distortion, flag_material
from covariancelab.evaluation.regret import oracle_losses, regret
from covariancelab.exposure.projections import direct_sample_variance, exposure_vector
from covariancelab.exposure.subspace import reconstruct, spectrum
from covariancelab.integration.interfaces import ExposureEngine
from covariancelab.integration.shadow_mode import shadow_evaluate
from covariancelab.phase3.books import make_book
from covariancelab.selection.fallback import decide
from covariancelab.selection.switching import apply_switch_penalty, fit_weights
from covariancelab.derivatives.contracts import Contract


def test_sample_projection_identity():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    w = np.array([1.0, -1.0, 0.0, 0.0])
    S = np.cov(X, rowvar=False)
    assert abs(w @ S @ w - direct_sample_variance(X, w)) < 1e-12


def test_distortion_and_near_zero_floor():
    cov = np.eye(2)
    ref = np.diag([1e-16, 1.0])
    d = distortion(cov, ref, np.array([1.0, 0.0]))
    assert d["relative_reliable"] is False
    assert np.isnan(d["relative_difference"])
    d2 = distortion(1.5 * np.eye(2), np.eye(2), np.array([1.0, 0.0]))
    assert abs(d2["relative_difference"] - 0.5) < 1e-12
    assert flag_material(0.5, 0.25)


def test_svd_reconstruction():
    G = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
    sp = spectrum(G)
    assert sp["k95"] >= 1
    R = reconstruct(G, 2)
    assert np.linalg.norm(G - R) < 1e-10


def test_books_are_deterministic_and_signed():
    a, qa = make_book("relative_value", 10, np.random.default_rng(0))
    b, qb = make_book("relative_value", 10, np.random.default_rng(9))
    assert [c.kind for c in a] == [c.kind for c in b]
    assert np.any(qa < 0) and np.any(qa > 0)


def test_oracle_and_fallback_and_weights():
    loss = np.array([[0.2, 0.5], [0.4, 0.1]])
    assert np.allclose(oracle_losses(loss), [0.2, 0.1])
    assert np.allclose(regret(loss, np.array([0, 1])), [0.0, 0.0])
    w = fit_weights(loss)
    assert abs(w.sum() - 1) < 1e-8 and np.all(w >= -1e-12)
    assert apply_switch_penalty("dcc", "sample", 0.01, 0.05) == "sample"
    d = decide("dcc", "sample", False, "missing")
    assert d["estimator"] == "sample" and d["fallback"]


def test_shadow_mode_keeps_incumbent():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3))
    engine = ExposureEngine("sample")
    book = [Contract("exchange", (0, 1), 0.25)]
    result = shadow_evaluate(engine, market_data={"returns": X}, incumbent_covariance=np.cov(X, rowvar=False),
                             exposures=book, as_of="2026-12-27")
    assert result.recommended_estimator == "sample"
    assert result.fallback_status
    assert "shadow_mode" in result.reason_codes
    assert exposure_vector(book[0], 3)[0] == 1.0
