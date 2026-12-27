"""Tests for the NSE option-chain adapter.

All quotes below are SYNTHETIC. They are invented or generated from Black (1976) in
this file; none are copied from an NSE download.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Loaded by path so that this test does not depend on the rest of the package.
_PATH = Path(__file__).parents[1] / "src" / "covariancelab" / "data" / "nse_option_chain.py"
_SPEC = importlib.util.spec_from_file_location("_nse_option_chain_under_test", _PATH)
nse = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = nse
_SPEC.loader.exec_module(nse)

BANNER = "CALLS,NO TEXT,PUTS"
HEADER = (
    "NO TEXT,OI,CHNG IN OI,VOLUME,IV,LTP,CHNG,BID QTY,BID,ASK,ASK QTY,STRIKE,"
    "BID QTY,BID,ASK,ASK QTY,CHNG,LTP,IV,VOLUME,CHNG IN OI,OI,NO TEXT"
)
SYNTHETIC_ROWS = [
    ',"1,23,400",-50,"2,000",20.50,11.00,-1.50,75,10.00,12.00,150,"1,000.00",'
    '25,4.00,5.00,50,0.25,4.50,21.00,300,10,"1,500",',
    ',-,-,-,-,-,-,75,6.00,7.00,150,"1,010.00",25,9.00,11.00,50,-,-,-,-,-,-,',
]
FILE_NAME = "option-chain-ED-SYNTH-29-Dec-2026.csv"


def write_chain(directory, rows=SYNTHETIC_ROWS, header=HEADER, banner=BANNER, name=FILE_NAME):
    path = directory / name
    path.write_text("\n".join([banner, header, *rows]) + "\n", encoding="utf-8")
    return path


def quoted_chain(forward=1000.0, time=0.1, volatility=0.2, discount=0.99, half_spread=0.01):
    """Synthetic arbitrage-free chain with a constant spread."""
    rows = []
    for strike in np.arange(900.0, 1101.0, 20.0):
        for kind in "CP":
            mid = nse.black76_price(forward, strike, time, volatility, kind, discount)
            rows.append((strike, kind, mid - half_spread, mid + half_spread, mid))
    return pd.DataFrame(rows, columns=["strike", "option_type", "bid", "ask", "mid"])


def test_parses_to_tidy_rows(tmp_path):
    chain = nse.read_nse_option_chain(write_chain(tmp_path))

    assert chain[["strike", "option_type"]].values.tolist() == [
        [1000.0, "C"],
        [1000.0, "P"],
        [1010.0, "C"],
        [1010.0, "P"],
    ]
    assert set(chain["symbol"]) == {"SYNTH"}
    assert set(chain["expiry"]) == {pd.Timestamp("2026-12-29")}
    call, put = chain.iloc[0], chain.iloc[1]
    assert call["open_interest"] == 123400  # Indian digit grouping
    assert (call["bid"], call["ask"], call["mid"], call["last"]) == (10.0, 12.0, 11.0, 11.0)
    assert call["reported_iv"] == pytest.approx(0.205)
    # Put columns are mirrored in the source, so check every one.
    assert (put["bid_qty"], put["bid"], put["ask"], put["ask_qty"]) == (25, 4.0, 5.0, 50)
    assert (put["last_change"], put["last"], put["volume"]) == (0.25, 4.5, 300)
    assert (put["open_interest_change"], put["open_interest"]) == (10, 1500)
    assert put["reported_iv"] == pytest.approx(0.21)


def test_missing_values_stay_missing(tmp_path):
    chain = nse.read_nse_option_chain(write_chain(tmp_path))
    unquoted = chain[chain["strike"] == 1010.0]
    assert unquoted[["last", "volume", "open_interest", "reported_iv"]].isna().all(axis=None)
    assert unquoted["mid"].tolist() == [6.5, 10.0]


def test_metadata_is_not_guessed_and_can_be_supplied(tmp_path):
    path = write_chain(tmp_path, name="renamed.csv")
    chain = nse.read_nse_option_chain(path)
    assert chain["symbol"].isna().all() and chain["expiry"].isna().all()
    chain = nse.read_nse_option_chain(path, symbol="X", expiry="2027-01-05")
    assert chain["symbol"].iloc[0] == "X"
    assert chain["expiry"].iloc[0] == pd.Timestamp("2027-01-05")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"banner": "A,B,C"}, "CALLS and PUTS"),
        ({"header": HEADER.replace("LTP", "PRICE", 1)}, "unexpected column names"),
        ({"rows": []}, "no strikes"),
        ({"rows": [SYNTHETIC_ROWS[0] + ",9"]}, "expected 23 fields, found 24"),
        ({"rows": [SYNTHETIC_ROWS[0].replace("20.50", "abc")]}, "line 3, column C IV"),
        ({"rows": [SYNTHETIC_ROWS[0].replace("20.50", "nan")]}, "cannot parse"),
        ({"rows": [SYNTHETIC_ROWS[0].replace('"1,000.00"', "-")]}, "strike must be"),
        ({"rows": [SYNTHETIC_ROWS[0]] * 2}, "duplicate strikes"),
        ({"rows": [SYNTHETIC_ROWS[0].replace("10.00", "-10.00", 1)]}, "negative values in bid"),
    ],
)
def test_malformed_files_raise_clear_errors(tmp_path, changes, message):
    with pytest.raises(nse.OptionChainFormatError, match=message):
        nse.read_nse_option_chain(write_chain(tmp_path, **changes))


def test_missing_and_empty_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        nse.read_nse_option_chain(tmp_path / "absent.csv")
    empty = tmp_path / "empty.csv"
    empty.touch()
    with pytest.raises(nse.OptionChainFormatError):
        nse.read_nse_option_chain(empty)


def test_implied_forward_recovers_known_inputs():
    chain = quoted_chain()
    free = nse.implied_forward(chain)
    assert free.forward == pytest.approx(1000.0)
    assert free.discount_factor == pytest.approx(0.99)
    fixed = nse.implied_forward(chain, discount_factor=0.99)
    assert fixed.forward == pytest.approx(1000.0)
    assert fixed.max_abs_residual < 1e-8
    with pytest.raises(ValueError, match="at least two strikes"):
        nse.implied_forward(chain, max_spread=0.001)


def test_static_arbitrage_checks():
    clean = quoted_chain()
    report = nse.static_arbitrage_report(clean)
    assert (report[["mid_violations", "executable_violations"]] == 0).all(axis=None)

    broken = clean.copy()
    bad = (broken["strike"] == 1000.0) & (broken["option_type"] == "C")
    broken.loc[bad, ["bid", "ask", "mid"]] += 40.0
    report = nse.static_arbitrage_report(broken).set_index(["option_type", "check"])
    assert report.loc[("C", "monotonicity"), "executable_violations"] == 1
    assert report.loc[("C", "convexity"), "executable_violations"] == 1
    assert (report.loc["P", "mid_violations"] == 0).all()

    # The same distortion inside a wide spread is not executable.
    broken.loc[bad, "bid"] -= 45.0
    broken.loc[bad, "ask"] += 45.0
    report = nse.static_arbitrage_report(broken).set_index(["option_type", "check"])
    assert report.loc[("C", "monotonicity"), "mid_violations"] == 1
    assert report.loc[("C", "monotonicity"), "executable_violations"] == 0


@pytest.mark.parametrize("kind", ["C", "P"])
@pytest.mark.parametrize("strike", [900.0, 1000.0, 1100.0])
def test_implied_vol_round_trip_and_parity(kind, strike):
    price = nse.black76_price(1000.0, strike, 5 / 365, 0.35, kind, 0.999)
    assert nse.black76_implied_vol(price, 1000.0, strike, 5 / 365, kind, 0.999) == pytest.approx(
        0.35, abs=1e-6
    )
    call = nse.black76_price(1000.0, strike, 5 / 365, 0.35, "C", 0.999)
    put = nse.black76_price(1000.0, strike, 5 / 365, 0.35, "P", 0.999)
    assert call - put == pytest.approx(0.999 * (1000.0 - strike))


def test_implied_vol_outside_bounds_is_nan():
    assert np.isnan(nse.black76_implied_vol(99.0, 1000.0, 900.0, 0.1, "C"))
    assert np.isnan(nse.black76_implied_vol(1000.0, 1000.0, 900.0, 0.1, "C"))
    assert np.isnan(nse.black76_implied_vol(float("nan"), 1000.0, 900.0, 0.1, "C"))
