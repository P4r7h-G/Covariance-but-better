"""Shadow mode returns diagnostics and leaves the caller's hedge unchanged."""
from __future__ import annotations

from .interfaces import ExposureEngine


def shadow_evaluate(engine: ExposureEngine, **kwargs):
    result = engine.evaluate(**kwargs)
    result.fallback_status = True
    result.reason_codes = list(result.reason_codes) + ["shadow_mode"]
    return result
