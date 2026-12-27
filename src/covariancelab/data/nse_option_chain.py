"""Parser and diagnostics for NSE (India) option-chain CSV downloads.

The NSE website exports one underlying and one expiry as a wide table with calls on
the left, the strike in the middle and puts on the right. This module turns that
layout into one row per contract and provides basic quote-quality checks.

The export has no snapshot time, underlying level, contract multiplier or interest
rate. Those are never guessed here: anything that needs them takes them as arguments.

A single-expiry index chain contains no constituent options, so it cannot by itself
identify implied correlation, and one snapshot cannot support a hedging backtest.

Depends only on numpy, pandas and scipy.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

__all__ = [
    "ImpliedForward",
    "OptionChainFormatError",
    "black76_implied_vol",
    "black76_price",
    "implied_forward",
    "read_nse_option_chain",
    "static_arbitrage_report",
]

_CALL_FIELDS = {
    "OI": "open_interest",
    "CHNG IN OI": "open_interest_change",
    "VOLUME": "volume",
    "IV": "reported_iv",
    "LTP": "last",
    "CHNG": "last_change",
    "BID QTY": "bid_qty",
    "BID": "bid",
    "ASK": "ask",
    "ASK QTY": "ask_qty",
}
_CALL_HEADER = list(_CALL_FIELDS)
# Puts repeat the quote block in the same order, then mirror the rest.
_PUT_HEADER = [
    "BID QTY",
    "BID",
    "ASK",
    "ASK QTY",
    "CHNG",
    "LTP",
    "IV",
    "VOLUME",
    "CHNG IN OI",
    "OI",
]
_EXPECTED_HEADER = [*_CALL_HEADER, "STRIKE", *_PUT_HEADER]
_MISSING = {"", "-"}
_NUMBER = re.compile(r"[+-]?(\d+|\d{1,3}(,\d{2,3})+)(\.\d+)?")
_FILENAME = re.compile(
    r"option-chain-ED-(?P<symbol>.+?)-(?P<expiry>\d{1,2}-[A-Za-z]{3}-\d{4})", re.IGNORECASE
)
_COLUMNS = [
    "symbol",
    "expiry",
    "strike",
    "option_type",
    "bid",
    "ask",
    "mid",
    "bid_qty",
    "ask_qty",
    "last",
    "last_change",
    "volume",
    "open_interest",
    "open_interest_change",
    "reported_iv",
]


class OptionChainFormatError(ValueError):
    """The file does not have the expected NSE option-chain layout or values."""


@dataclass(frozen=True)
class ImpliedForward:
    """Forward and discount factor implied by put-call parity."""

    forward: float
    discount_factor: float
    n_strikes: int
    max_abs_residual: float


def _parse_number(text: str, line: int, column: str) -> float:
    """Parse a number with Western or Indian digit grouping; '-' means missing."""
    value = text.strip()
    if value in _MISSING:
        return float("nan")
    if not _NUMBER.fullmatch(value):
        raise OptionChainFormatError(f"line {line}, column {column}: cannot parse {text!r}")
    return float(value.replace(",", ""))


def read_nse_option_chain(
    path: str | Path,
    *,
    symbol: str | None = None,
    expiry: date | str | None = None,
) -> pd.DataFrame:
    """Read an NSE option-chain CSV into one row per strike and option type.

    ``symbol`` and ``expiry`` are taken from the standard NSE file name when they are
    not supplied, and left missing if the name does not contain them. ``reported_iv``
    is converted from percent to a decimal. Missing values are NaN, never filled.
    ``mid`` is set only when both sides are quoted. Contracts with no data at all are
    kept, so the chain always has both option types at every strike.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"option-chain file not found: {path}")

    match = _FILENAME.search(path.name)
    if match:
        symbol = symbol if symbol is not None else match["symbol"].upper()
        if expiry is None:
            try:
                expiry = datetime.strptime(match["expiry"], "%d-%b-%Y").date()
            except ValueError as error:
                raise OptionChainFormatError(
                    f"invalid expiry in file name: {match['expiry']!r}"
                ) from error

    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [
                (number, row)
                for number, row in enumerate(csv.reader(handle), start=1)
                if any(cell.strip() for cell in row)
            ]
    except UnicodeDecodeError as error:
        raise OptionChainFormatError("file is not UTF-8 text") from error

    if len(rows) < 2:
        raise OptionChainFormatError("expected a CALLS/PUTS row and a column-name row")
    banner = [cell.strip().upper() for cell in rows[0][1]]
    if "CALLS" not in banner or "PUTS" not in banner:
        raise OptionChainFormatError("first row must label the CALLS and PUTS blocks")
    header = [" ".join(cell.split()).upper() for cell in rows[1][1]]
    if header[1:-1] != _EXPECTED_HEADER:
        raise OptionChainFormatError(
            f"unexpected column names: got {header[1:-1]}, expected {_EXPECTED_HEADER}"
        )
    if len(rows) == 2:
        raise OptionChainFormatError("file has headers but no strikes")

    split = len(_CALL_HEADER)
    records = []
    for line, row in rows[2:]:
        if len(row) != len(header):
            raise OptionChainFormatError(
                f"line {line}: expected {len(header)} fields, found {len(row)}"
            )
        cells = row[1:-1]
        strike = _parse_number(cells[split], line, "STRIKE")
        if not strike > 0:
            raise OptionChainFormatError(f"line {line}: strike must be a positive number")
        for option_type, names, values in (
            ("C", _CALL_HEADER, cells[:split]),
            ("P", _PUT_HEADER, cells[split + 1 :]),
        ):
            record = {
                _CALL_FIELDS[name]: _parse_number(value, line, f"{option_type} {name}")
                for name, value in zip(names, values, strict=True)
            }
            records.append({"strike": strike, "option_type": option_type, **record})

    chain = pd.DataFrame.from_records(records)
    repeated = chain.loc[chain.duplicated(["strike", "option_type"]), "strike"].unique()
    if len(repeated):
        raise OptionChainFormatError(f"duplicate strikes: {repeated.tolist()}")
    for column in ("bid", "ask", "last", "bid_qty", "ask_qty", "volume", "open_interest"):
        if (chain[column] < 0).any():
            raise OptionChainFormatError(f"negative values in {column}")

    chain["reported_iv"] /= 100.0
    chain["mid"] = (chain["bid"] + chain["ask"]) / 2.0
    chain["symbol"] = symbol
    chain["expiry"] = pd.Timestamp(expiry) if expiry is not None else pd.NaT
    return chain[_COLUMNS].sort_values(["strike", "option_type"], ignore_index=True)


def _wide(chain: pd.DataFrame, column: str) -> pd.DataFrame:
    return chain.pivot(index="strike", columns="option_type", values=column)


def implied_forward(
    chain: pd.DataFrame,
    *,
    max_spread: float | None = None,
    discount_factor: float | None = None,
) -> ImpliedForward:
    """Estimate the forward from C - P = D (F - K) using mid quotes.

    Strikes are weighted by the inverse squared combined half-spread. Supply
    ``discount_factor`` for short maturities, where the regression cannot measure it
    usefully. ``max_spread`` drops strikes whose call or put spread is wider.
    """
    mid, spread = _wide(chain, "mid"), _wide(chain.assign(s=chain["ask"] - chain["bid"]), "s")
    usable = mid.notna().all(axis=1) & (spread > 0).all(axis=1)
    if max_spread is not None:
        usable &= (spread <= max_spread).all(axis=1)
    if usable.sum() < 2:
        raise ValueError("need at least two strikes with usable two-sided call and put quotes")

    strike = mid.index[usable].to_numpy(dtype=float)
    parity = (mid["C"] - mid["P"])[usable].to_numpy()
    weight = 1.0 / (spread.sum(axis=1)[usable].to_numpy() / 2.0) ** 2
    if discount_factor is None:
        slope, intercept = np.polyfit(strike, parity, 1, w=np.sqrt(weight))
        discount_factor = -float(slope)
        forward = float(intercept) / discount_factor
    else:
        forward = float(np.average(parity / discount_factor + strike, weights=weight))
    residual = parity - discount_factor * (forward - strike)
    return ImpliedForward(
        forward, float(discount_factor), len(strike), float(np.abs(residual).max())
    )


def static_arbitrage_report(chain: pd.DataFrame, *, tolerance: float = 1e-9) -> pd.DataFrame:
    """Count static no-arbitrage violations at mid prices and at executable quotes.

    Checks monotonicity between adjacent strikes and convexity across adjacent triples
    (with unequal spacing handled). Mid-price violations are often only quote noise; an
    executable violation needs buying at the ask and selling at the bid to still give a
    credit, before fees and ignoring quoted size.
    """
    rows = []
    for option_type, sign in (("C", 1.0), ("P", -1.0)):
        side = chain[(chain["option_type"] == option_type)].dropna(subset=["bid", "ask"])
        side = side.sort_values("strike")
        strike, bid, ask, mid = (side[c].to_numpy() for c in ("strike", "bid", "ask", "mid"))

        # Calls must fall with strike and puts must rise.
        cheap, rich = (slice(None, -1), slice(1, None)) if sign > 0 else (
            slice(1, None),
            slice(None, -1),
        )
        rows.append(
            (
                option_type,
                "monotonicity",
                max(len(strike) - 1, 0),
                int((mid[rich] - mid[cheap] > tolerance).sum()),
                int((bid[rich] - ask[cheap] > tolerance).sum()),
            )
        )
        if len(strike) >= 3:
            left = (strike[2:] - strike[1:-1]) / (strike[2:] - strike[:-2])
            wings_mid = left * mid[:-2] + (1 - left) * mid[2:]
            wings_ask = left * ask[:-2] + (1 - left) * ask[2:]
            counts = (
                int((mid[1:-1] - wings_mid > tolerance).sum()),
                int((bid[1:-1] - wings_ask > tolerance).sum()),
            )
        else:
            counts = (0, 0)
        rows.append((option_type, "convexity", max(len(strike) - 2, 0), *counts))
    return pd.DataFrame(
        rows, columns=["option_type", "check", "n_checked", "mid_violations", "executable_violations"]
    )


def black76_price(
    forward: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    option_type: str,
    discount_factor: float = 1.0,
) -> float:
    """Black (1976) price of a European option on a forward."""
    if option_type not in ("C", "P"):
        raise ValueError("option_type must be 'C' or 'P'")
    if min(forward, strike, time_to_expiry, discount_factor) <= 0 or volatility < 0:
        raise ValueError("inputs must be positive and volatility must be non-negative")
    sign = 1.0 if option_type == "C" else -1.0
    total = volatility * np.sqrt(time_to_expiry)
    if total == 0:
        return float(discount_factor * max(sign * (forward - strike), 0.0))
    d1 = np.log(forward / strike) / total + total / 2.0
    d2 = d1 - total
    return float(discount_factor * sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * d2)))


def black76_implied_vol(
    price: float,
    forward: float,
    strike: float,
    time_to_expiry: float,
    option_type: str,
    discount_factor: float = 1.0,
    *,
    max_volatility: float = 10.0,
) -> float:
    """Implied volatility, or NaN if the price is missing or outside arbitrage bounds."""
    if not np.isfinite(price):
        return float("nan")

    def error(volatility: float) -> float:
        return (
            black76_price(
                forward, strike, time_to_expiry, volatility, option_type, discount_factor
            )
            - price
        )

    if error(0.0) >= 0 or error(max_volatility) <= 0:
        return float("nan")
    return float(brentq(error, 0.0, max_volatility, xtol=1e-10))
