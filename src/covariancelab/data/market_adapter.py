"""Interface for observed, timestamped option quotes (risk-neutral information).

Nothing in the core experiments uses this module. It exists so that market-price comparisons are only
possible with real, dated quotes; there is deliberately no fallback that would synthesise them.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

QUOTE_COLUMNS = ("timestamp", "underlying", "expiry", "strike", "option_type", "bid", "ask")


@dataclass(frozen=True)
class QuoteQuality:
    rows: int
    dropped_missing: int
    dropped_crossed: int
    dropped_expired: int


class OptionMarketAdapter(ABC):
    """Implement ``load_raw`` for one vendor or file format; validation is shared."""

    source: str = "unspecified"

    @abstractmethod
    def load_raw(self) -> pd.DataFrame:
        """Return a frame containing at least QUOTE_COLUMNS, with real observation timestamps."""

    def quotes(self) -> tuple[pd.DataFrame, QuoteQuality]:
        return validate_quotes(self.load_raw())


def validate_quotes(df: pd.DataFrame) -> tuple[pd.DataFrame, QuoteQuality]:
    missing = set(QUOTE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"option quotes lack required columns: {sorted(missing)}")
    d = df.copy()
    d["timestamp"], d["expiry"] = pd.to_datetime(d["timestamp"]), pd.to_datetime(d["expiry"])
    if d["timestamp"].isna().any():
        raise ValueError("every quote needs an observation timestamp")
    n0 = len(d)
    d = d.dropna(subset=["strike", "bid", "ask"])
    d = d[(d.bid > 0) & (d.ask > 0)]
    n1 = len(d)
    d = d[d.ask >= d.bid]
    n2 = len(d)
    d = d[d.expiry.dt.normalize() >= d.timestamp.dt.tz_localize(None).dt.normalize()]
    d["mid"] = 0.5 * (d.bid + d.ask)
    return d.reset_index(drop=True), QuoteQuality(n0, n0 - n1, n1 - n2, n2 - len(d))


def implied_average_correlation(index_vol: float, weights, constituent_vols) -> float:
    """Average implied correlation from an index vol and constituent vols at matching maturity and moneyness."""
    w, s = np.asarray(weights, float), np.asarray(constituent_vols, float)
    if not np.isclose(w.sum(), 1.0, atol=1e-6) or len(w) != len(s):
        raise ValueError("weights must sum to one and match the constituent vols")
    x = w * s
    own = np.sum(x**2)
    return float((index_vol**2 - own) / (x.sum() ** 2 - own))
