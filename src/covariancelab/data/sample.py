"""Bundled SYNTHETIC price sample: deterministic, redistributable, usable offline."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import find_root
from ..simulation import rng_for, simulate

N, DAYS, SEED = 20, 1500, 77


def write_sample():
    sim = simulate("tv_factor_vol", N, DAYS, 1, rng_for(SEED, "train", "bundled_sample"))
    r = sim.returns[:DAYS]
    idx = pd.bdate_range("2015-01-02", periods=DAYS + 1, name="date")
    P = 100 * np.exp(np.vstack([np.zeros(N), np.cumsum(r, axis=0)]))
    df = pd.DataFrame(P, index=idx, columns=[f"SYN{i:02d}" for i in range(N)]).round(6)
    d = find_root() / "data" / "sample"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "synthetic_prices.csv", lineterminator="\n")
    (d / "synthetic_prices.json").write_text(json.dumps({
        "synthetic": True, "warning": "simulated prices; tickers and dates are placeholders, not market data",
        "generator": "covariancelab.simulation.simulate('tv_factor_vol')", "seed": SEED, "assets": N, "days": DAYS,
        "sectors": {c: f"Synthetic {i // 5}" for i, c in enumerate(df.columns)}}, indent=2))
    return d / "synthetic_prices.csv"


def load_sample() -> tuple[pd.DataFrame, dict]:
    d = find_root() / "data" / "sample"
    if not (d / "synthetic_prices.csv").exists():
        raise FileNotFoundError("bundled sample missing; run: python -m covariancelab sample-data")
    return (pd.read_csv(d / "synthetic_prices.csv", index_col=0, parse_dates=True),
            json.loads((d / "synthetic_prices.json").read_text()))
