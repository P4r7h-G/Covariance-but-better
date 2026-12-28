"""Selector A: a small set of rules. Thresholds are filled from development data."""
from __future__ import annotations

import numpy as np


def choose(feature_row: np.ndarray, names: list[str], thresholds: dict, eligible: list[str]) -> str:
    conc, _, _, mean_corr, vol_change, corr_change, disagreement = feature_row
    pick = thresholds.get("default", eligible[0])
    if np.isfinite(conc) and conc <= thresholds["spread_concentration"] and "direct_garch" in eligible:
        pick = "direct_garch"
    elif np.isfinite(mean_corr) and mean_corr < thresholds["broad_corr"] and "factor" in eligible:
        pick = "factor"
    if (np.isfinite(vol_change) and abs(vol_change) >= thresholds["vol_change"]) or (
            np.isfinite(corr_change) and corr_change >= thresholds["corr_change"]):
        if "dcc" in eligible:
            pick = "dcc"
        elif "ewma" in eligible:
            pick = "ewma"
    if np.isfinite(disagreement) and disagreement >= thresholds["disagreement"] and "nonlinear" in eligible:
        pick = "nonlinear"
    return pick if pick in eligible else eligible[0]
