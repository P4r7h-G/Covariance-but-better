"""Abstain or keep the incumbent when the recommendation is unreliable."""
from __future__ import annotations


def decide(proposed: str | None, incumbent: str, reliable: bool, reason: str) -> dict:
    if not reliable or proposed is None:
        return {"estimator": incumbent, "fallback": True, "reason": reason or "unreliable_inputs"}
    return {"estimator": proposed, "fallback": proposed == incumbent and reason == "no_gain", "reason": reason or "selected"}
