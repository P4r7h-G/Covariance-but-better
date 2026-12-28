"""Public Phase III interface.

This is a research interface. It is not a connection to any firm's proprietary systems,
and it does not place trades.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..diagnostics.distortion import distortion
from ..diagnostics.uncertainty import distortion_interval
from ..exposure.projections import exposure_vector, projected_variance
from ..exposure.subspace import spectrum
from ..selection.fallback import decide


@dataclass
class Evaluation:
    projections: dict = field(default_factory=dict)
    distortion_diagnostics: list = field(default_factory=list)
    effective_rank: float = float("nan")
    recommended_estimator: str = ""
    confidence: float = float("nan")
    fallback_status: bool = True
    reason_codes: list = field(default_factory=list)
    runtime_seconds: float = float("nan")


class ExposureEngine:
    def __init__(self, incumbent: str = "sample"):
        self.incumbent = incumbent

    def evaluate(self, market_data, incumbent_covariance, exposures, as_of, candidate_forecasts=None, sensitivities=None):
        import time
        t0 = time.perf_counter()
        returns = np.asarray(market_data["returns"], float)
        cov = np.asarray(incumbent_covariance, float)
        n = cov.shape[0]
        result = Evaluation(recommended_estimator=self.incumbent, fallback_status=True, reason_codes=["shadow_incumbent"])
        if returns.ndim != 2 or returns.shape[1] != n or not np.isfinite(returns).all():
            result.reason_codes = ["invalid_returns"]
            result.runtime_seconds = time.perf_counter() - t0
            return result
        for i, item in enumerate(exposures):
            w = item if isinstance(item, np.ndarray) else exposure_vector(item, n)
            if w is None:
                result.projections[i] = {"eligible": False, "reason": "no_linear_exposure"}
                continue
            result.projections[i] = {"eligible": True, "variance": projected_variance(cov, w)}
            sample = np.cov(returns, rowvar=False)
            result.distortion_diagnostics.append(distortion_interval(cov, sample, w, returns))
        if sensitivities is not None:
            result.effective_rank = spectrum(np.asarray(sensitivities, float))["effective_rank"]
        decision = decide(None, self.incumbent, False, "shadow_mode_does_not_change_decisions")
        result.recommended_estimator = decision["estimator"]
        result.fallback_status = True
        result.confidence = 0.0
        result.reason_codes = [decision["reason"], f"as_of={as_of}"]
        result.runtime_seconds = time.perf_counter() - t0
        return result
