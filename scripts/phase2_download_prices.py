"""Download, split and check prices for the Phase II pair universe.

    python scripts/phase2_download_prices.py --accept-yahoo-terms     # download what is missing, then check
    python scripts/phase2_download_prices.py --check-only             # offline: rebuild checks and exports

Everything is written under data/raw/phase2, which git ignores. Prices from ``sealed_from`` onwards go to a separate
``sealed`` folder. This script reads them only for checks on one ticker at a time; it computes no volatility,
correlation, spread or other pair statistic. Missing prices are reported and never filled.

Yahoo's ``Close`` is already adjusted for splits but not for dividends, and dividends are on the same split-adjusted
basis. Exports therefore set ``split`` to 1: applying Yahoo's split column again would count every split twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase2_pair_universe.yaml"
OUT = ROOT / "data" / "raw" / "phase2"
COLUMNS = ["close", "adj_close", "dividend", "split", "volume"]

# Vendor errors found by the checks. Each entry was decided from one ticker's own record or from prices before the
# sealed period, never from estimator results. The saved downloads stay as received; only the exports are corrected.
EXCLUDE = {"PARA": "symbol now belongs to Parabolic Technologies, not Paramount",
           "UN": "symbol now belongs to a leveraged UNH fund, not Unilever NV"}
VALID_FROM = {"GOOG": ("2014-04-03", "earlier rows repeat the A share under its old symbol"),
              "UA": ("2016-04-08", "when-issued trading before the C shares were distributed"),
              "Z": ("2015-08-17", "when-issued trading before the C shares were distributed")}
UNDO_SPLIT = {"BF-A": ("2018-02-07", 1.339, "recorded split that did not happen; it creates a false 33% rise")}
DROP_PRICE = {"^RUTTR": (["2015-10-20"], "bad print: down 26% and back the next day"),
              "ASML.AS": (["2012-11-26"], "capital repayment missing from the dividends"),
              "ASML": (["2012-11-29"], "same repayment, booked three days later")}
# Yahoo's rate dated t matches the American and European close of t-1, so those currencies use the next row.
# Sydney and Tokyo close soon after 00:00 London and keep the same row.
FX_NEXT_ROW = ("CAD", "GBP", "EUR", "CHF")


def utc_now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def safe(ticker: str) -> str:
    return ticker.replace("^", "IDX_").replace("=", "_")


def universe(cfg: dict) -> list[str]:
    t = [x for c in cfg["categories"].values() for p in c["pairs"] for x in (p["a"], p["b"])]
    return list(dict.fromkeys([*t, *cfg["fx"].values()]))


def exchange(ticker: str) -> str:
    if ticker.startswith("^"):
        return "index"
    if ticker.endswith("=X"):
        return "fx"
    return ticker.rsplit(".", 1)[1] if "." in ticker else "US"


# ---- download ---------------------------------------------------------------------------------------------------

def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Vendor columns to ours, with naive local dates. Rows without a price are kept as missing."""
    df = raw.rename(columns={"Close": "close", "Adj Close": "adj_close", "Dividends": "dividend", "Stock Splits": "split",
                             "Volume": "volume"})
    for c in ("dividend", "split"):
        if c not in df:
            df[c] = 0.0
    ix = pd.DatetimeIndex(df.index)
    df.index = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
    df.index.name = "date"
    return df[COLUMNS].astype(float).sort_index()


def split_and_save(df: pd.DataFrame, ticker: str, sealed_from, out: Path) -> dict:
    """Write the open and sealed parts to different folders. Returns their hashes."""
    cut, h = pd.Timestamp(str(sealed_from)), {}
    for part, d in (("open", df[df.index < cut]), ("sealed", df[df.index >= cut])):
        if len(d):
            f = out / part / f"{safe(ticker)}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(f)
            h[part] = {"rows": len(d), "sha256": sha(f)}
    return h


def download(cfg: dict, out: Path, pause: float = 0.6, limit: int = 8) -> dict:
    """One request per ticker, in sequence. Tickers already in the manifest are not requested again."""
    import yfinance as yf
    from curl_cffi import requests as creq

    from covariancelab.data.historical import system_ca_bundle
    session = creq.Session(impersonate="chrome", verify=system_ca_bundle())
    f = out / "manifest.json"
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads(f.read_text()) if f.exists() else {
        "source": "Yahoo Finance via yfinance", "yfinance": yf.__version__, "started_utc": utc_now(),
        "universe_sha256": sha(CONFIG), "start": str(cfg["start"]), "end_exclusive": str(cfg["end"]), "tickers": {}, "failures": {}}
    run = 0
    for t in universe(cfg):
        if t in m["tickers"] or t in m["failures"]:
            continue
        try:
            tk = yf.Ticker(t, session=session)
            raw = tk.history(start=str(cfg["start"]), end=str(cfg["end"]), auto_adjust=False, actions=True)
            if raw is None or raw.empty:
                raise ValueError("no rows returned")
            meta = tk.history_metadata or {}
            m["tickers"][t] = {"downloaded_utc": utc_now(), **{k: meta.get(v) for k, v in (
                ("currency", "currency"), ("exchange", "fullExchangeName"), ("timezone", "exchangeTimezoneName"),
                ("type", "instrumentType"), ("name", "longName"))}, "files": split_and_save(tidy(raw), t, cfg["sealed_from"], out)}
            run = 0
            print(f"ok   {t} {len(raw)}", flush=True)
        except Exception as e:                    # the network layer raises many unrelated types
            m["failures"][t] = f"{type(e).__name__}: {str(e)[:160]}"
            run += 1
            print(f"FAIL {t} {m['failures'][t]}", flush=True)
        f.write_text(json.dumps(m, indent=1))
        if run >= limit:
            raise ConnectionError(f"{limit} failures in a row: stopping instead of repeating requests")
        time.sleep(pause)
    m["finished_utc"] = utc_now()
    f.write_text(json.dumps(m, indent=1))
    return m


# ---- one-ticker checks ----------------------------------------------------------------------------------------------

def calendars(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DatetimeIndex]:
    """Sessions per exchange: dates on which most of its live tickers have a price. Needs three or more tickers."""
    out = {}
    for ex in {exchange(t) for t in frames} - {"index", "fx"}:
        g = [d["close"].dropna().index for t, d in frames.items() if exchange(t) == ex]
        if len(g) < 3:
            continue
        days = pd.DatetimeIndex(sorted(set().union(*g)))
        have = sum(pd.Series(days.isin(i), index=days).astype(int) for i in g)
        alive = sum(pd.Series((days >= i[0]) & (days <= i[-1]), index=days).astype(int) for i in g)
        out[ex] = days[(have > 0.5 * alive).to_numpy()]
    return out


def check(df: pd.DataFrame, ticker: str, q: dict, sessions: pd.DatetimeIndex | None = None) -> dict:
    """Data-quality facts about one series. Deliberately contains no volatility or cross-ticker quantity."""
    kind = exchange(ticker)
    dup = int(df.index.duplicated().sum())
    d = df[~df.index.duplicated(keep="last")]
    px = d["close"].where(d["close"] > 0)
    ok = px.dropna()
    if len(ok) < 2:
        return {"ticker": ticker, "rows": len(df), "usable": False, "problems": "fewer than two prices"}
    r = np.log(ok).diff().dropna()
    miss = np.nan
    if sessions is not None:
        s = sessions[(sessions >= ok.index[0]) & (sessions <= ok.index[-1])]
        miss = float((~s.isin(ok.index)).mean())
    div = d["dividend"].fillna(0.0).reindex(ok.index)
    # Vendor convention: the prior close is reduced by the dividend on the ex-date.
    rebuilt = np.log(ok / (ok.shift() - div)).iloc[1:]
    vendor = np.log(d["adj_close"].where(d["adj_close"] > 0).reindex(ok.index)).diff().iloc[1:]
    gap = (rebuilt - vendor).abs()
    bad_adj = gap[gap > q["adjustment_tolerance"]]
    big, nxt = r[r.abs() > q["jump"]], r.shift(-1)
    rev = r[(r.abs() > q["reversal"]) & (nxt.abs() > q["reversal"]) & ((r + nxt).abs() < 0.25 * r.abs())]
    paid = (div / ok.shift())[div > 0]
    odd = paid[(paid > 0.15) | (paid < 0.0002)]
    ev = d["split"].reindex(ok.index)
    ev = ev[(ev > 0) & (ev != 1)].index.intersection(r.index)
    fake = [i for i in ev if abs(r[i]) > max(0.08, 0.5 * abs(np.log(d["split"][i])))]
    zero_v = np.nan if kind in ("index", "fx") else float((d["volume"].reindex(ok.index).fillna(0) == 0).mean())
    days = ok.index.to_series().diff().dt.days
    out = {"ticker": ticker, "exchange": kind, "first": str(ok.index[0].date()), "last": str(ok.index[-1].date()), "rows": len(df),
           "duplicates": dup, "rows_without_price": int(px.isna().sum()), "missing_share": miss,
           "weekend_rows": int((ok.index.dayofweek >= 5).sum()), "gaps_over_5_days": int((days > 5).sum()),
           "zero_return_share": float((r == 0).mean()), "zero_volume_share": zero_v,
           "jumps": "; ".join(f"{i.date()} {x:+.2f}" for i, x in big.items()),
           "suspected_bad_prints": "; ".join(str(i.date()) for i in rev.index),
           "adjustment_mismatches": len(bad_adj), "adjustment_mismatch_dates": "; ".join(str(i.date()) for i in bad_adj.index[:6]),
           "odd_dividends": "; ".join(f"{i.date()} {x:.4f}" for i, x in odd.items()),
           "split_not_in_price": "; ".join(str(i.date()) for i in fake),
           "dividends": int((div > 0).sum()), "splits": "; ".join(f"{i.date()} {x:g}" for i, x in d["split"][d["split"] > 0].items())}
    p = []
    if miss > q["max_missing"]:
        p.append("missing sessions")
    if out["zero_return_share"] > q["max_zero_return_share"]:
        p.append("stale prices")
    if zero_v > q["max_zero_volume_share"]:
        p.append("no-volume days")
    if dup:
        p.append("duplicates")
    if out["suspected_bad_prints"]:
        p.append("suspected bad prints")
    if len(bad_adj):
        p.append("dividend or split mismatch")
    if out["odd_dividends"]:
        p.append("odd dividends")
    if fake:
        p.append("split not in price")
    if ticker in EXCLUDE:
        p.append("symbol reused by another company")
    fatal = {"missing sessions", "stale prices", "no-volume days", "symbol reused by another company"}
    return {**out, "problems": ", ".join(p), "usable": not fatal & set(p)}


# ---- exports for the pair study ----------------------------------------------------------------------------------------

def close_utc(ex: dict, ticker: str) -> str:
    """Nominal closing time in UTC on a January date. Summer time shifts it by an hour in most places."""
    e = ex.get(exchange(ticker), ex["US"])
    return pd.Timestamp(f"2019-01-15 {e['close']}", tz=e["timezone"]).tz_convert("UTC").strftime("%H:%M")


def repair(d: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Apply the documented corrections to one series. Dropped prices leave a gap; they are not replaced."""
    d = d[~d.index.duplicated(keep="last")].copy()
    if ticker in UNDO_SPLIT:
        day, k, _ = UNDO_SPLIT[ticker]
        d.loc[d.index < pd.Timestamp(day), ["close", "adj_close", "dividend"]] *= k
    if ticker in VALID_FROM:
        d = d[d.index >= pd.Timestamp(VALID_FROM[ticker][0])]
    if ticker in DROP_PRICE:
        d = d[~d.index.isin(pd.to_datetime(DROP_PRICE[ticker][0]))]
    return d[d["close"] > 0]


def fx_table(fx: dict[str, pd.Series]) -> pd.DataFrame:
    """Rates aligned to local closes. The last row of a shifted currency stays missing."""
    s = {k: v[~v.index.duplicated(keep="last")] for k, v in fx.items()}
    return pd.DataFrame({k: v.shift(-1) if k in FX_NEXT_ROW else v for k, v in s.items()}).rename_axis("date")


def export(frames: dict[str, pd.DataFrame], tickers: list[str], currency: dict[str, str], ex: dict) -> pd.DataFrame:
    """Long table for phase2.pairs.read_long_csv. Pence become pounds; rows without a price are left out, not filled."""
    rows = []
    for t in tickers:
        if t not in frames or t in EXCLUDE:
            continue
        d = repair(frames[t], t)
        cur = currency.get(t) or "USD"
        k = 0.01 if cur in ("GBp", "GBX") else 1.0
        rows.append(pd.DataFrame({"date": d.index, "ticker": t, "close": d["close"].to_numpy() * k,
                                  "dividend": d["dividend"].fillna(0).to_numpy() * k, "split": 1.0,
                                  "currency": "GBP" if k < 1 else cur, "close_utc": close_utc(ex, t)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load(out: Path, part: str, tickers: list[str]) -> dict[str, pd.DataFrame]:
    f = {t: out / part / f"{safe(t)}.parquet" for t in tickers}
    return {t: pd.read_parquet(p) for t, p in f.items() if p.exists()}


def run_checks(cfg: dict, out: Path) -> pd.DataFrame:
    m = json.loads((out / "manifest.json").read_text())
    for t, e in m["tickers"].items():
        for part, h in e["files"].items():
            if sha(out / part / f"{safe(t)}.parquet") != h["sha256"]:
                raise ValueError(f"{t} {part}: file differs from the manifest")
    cur = {t: e["currency"] for t, e in m["tickers"].items()}
    tabs = []
    for part in ("open", "sealed"):
        fr = load(out, part, universe(cfg))
        cal = calendars(fr)
        tabs.append(pd.DataFrame([check(d, t, cfg["quality"], cal.get(exchange(t))) for t, d in fr.items()]).assign(part=part))
        x = out / "export" / part
        x.mkdir(parents=True, exist_ok=True)
        for c, spec in cfg["categories"].items():
            ts = list(dict.fromkeys(y for p in spec["pairs"] for y in (p["a"], p["b"])))
            export(fr, ts, cur, cfg["exchanges"]).to_csv(x / f"{c}.csv", index=False)
        fx = {k: fr[t]["close"] for k, t in cfg["fx"].items() if t in fr}
        if fx:
            fx_table(fx).to_csv(x / "fx_usd.csv")
    q = pd.concat(tabs, ignore_index=True)
    q.to_csv(out / "quality.csv", index=False)
    return q


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--accept-yahoo-terms", action="store_true", help="confirm that your use of Yahoo's data is permitted")
    a.add_argument("--check-only", action="store_true", help="no network access")
    a = a.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not a.check_only:
        if not a.accept_yahoo_terms:
            print("Yahoo's terms restrict automated collection and redistribution. Pass --accept-yahoo-terms to continue.", file=sys.stderr)
            return 2
        download(cfg, OUT)
    q = run_checks(cfg, OUT)
    print(q[["part", "ticker", "first", "last", "rows", "problems"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
