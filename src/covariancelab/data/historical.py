"""Optional download and cleaning of daily adjusted equity prices.

Raw prices are cached under data/raw (git-ignored) because they may not be redistributed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import find_root, now


def cache_paths() -> tuple[Path, Path]:
    d = find_root() / "data" / "raw"
    return d / "adjusted_close.parquet", d / "adjusted_close.json"


def system_ca_bundle() -> str:
    """PEM bundle of certifi roots plus the roots the operating system trusts.

    yfinance uses libcurl, which ignores the Windows certificate store, so downloads fail behind antivirus or
    corporate HTTPS inspection. TLS verification stays ON; only roots already trusted by the OS are added.
    """
    import ssl

    import certifi
    pem = [Path(certifi.where()).read_text(encoding="utf-8")]
    if hasattr(ssl, "enum_certificates"):         # Windows only
        for cert, enc, trust in ssl.enum_certificates("ROOT"):
            if enc == "x509_asn" and (trust is True or "1.3.6.1.5.5.7.3.1" in trust):
                pem.append(ssl.DER_cert_to_PEM_cert(cert))
    p = find_root() / "data" / "cache" / "ca_bundle.pem"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(pem), encoding="utf-8")
    return str(p)


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted closes from Yahoo Finance through yfinance. Raises ConnectionError when nothing arrives."""
    try:
        import yfinance as yf
    except ImportError as e:
        raise RuntimeError("historical download needs the extra: pip install -e .[historical]") from e
    try:
        from curl_cffi import requests as creq
        session = creq.Session(impersonate="chrome", verify=system_ca_bundle())
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=4, session=session)
    except Exception as e:                        # network layer raises many unrelated types
        raise ConnectionError(f"price download failed: {e}") from e
    if raw is None or raw.empty or "Close" not in raw or raw["Close"].dropna(how="all").empty:
        raise ConnectionError("no prices were returned (offline, blocked, or rate limited). The bundled synthetic "
                              "sample works without a connection: python -m covariancelab historical --sample")
    px = raw["Close"].dropna(how="all")
    f, m = cache_paths()
    f.parent.mkdir(parents=True, exist_ok=True)
    px.to_parquet(f)
    m.write_text(json.dumps({"source": "Yahoo Finance via yfinance", "yfinance": yf.__version__, "downloaded_utc": now(),
                             "requested": tickers, "start": start, "end": end, "adjustment": "splits and dividends (auto_adjust)",
                             "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}, indent=2))
    return px


def clean_prices(px: pd.DataFrame, max_missing: float = 0.01) -> tuple[pd.DataFrame, dict]:
    """Quality checks. Missing prices are never filled: bad tickers are dropped, then incomplete dates."""
    rep = {"rows_in": len(px), "tickers_in": px.shape[1]}
    idx = pd.DatetimeIndex(px.index)
    px = px.set_axis((idx.tz_localize(None) if idx.tz is not None else idx).normalize(), axis=0).sort_index()
    dup = px.index.duplicated(keep="last")
    rep["duplicate_dates_removed"] = int(dup.sum())
    px = px[~dup].where(lambda x: x > 0)
    miss = px.isna().mean()
    rep["dropped_tickers"] = {k: round(float(v), 4) for k, v in miss[miss > max_missing].items()}
    px = px.loc[:, miss <= max_missing]
    bad = px.isna().any(axis=1)
    rep["incomplete_dates_removed"] = int(bad.sum())
    px = px[~bad]
    gaps = px.index.to_series().diff().dt.days
    rep["gaps_over_5_calendar_days"] = [str(d.date()) for d in gaps[gaps > 5].index]
    rep["weekend_dates"] = int((px.index.day_of_week >= 5).sum())
    r = np.log(px).diff()
    big = r.abs() > 0.35
    rep["moves_over_35pct"] = {f"{t} {d.date()}": round(float(r.loc[d, t]), 4) for d, t in zip(*[
        r.index[np.where(big)[0]], r.columns[np.where(big)[1]]])}
    stale = (r == 0).mean()
    rep["max_zero_return_share"] = round(float(stale.max()), 4)
    rep.update(rows_out=len(px), tickers_out=px.shape[1], first=str(px.index[0].date()), last=str(px.index[-1].date()))
    return px, rep


YAHOO_NOTICE = ("Yahoo's terms restrict automated collection and redistribution, and yfinance describes the API as for personal "
                "use. Check that your use is permitted, then pass --accept-yahoo-terms, or supply your own file with "
                "--prices FILE.csv (dates in the first column, one adjusted-price column per ticker).")


def load_csv(path) -> tuple[pd.DataFrame, dict]:
    """User-supplied adjusted prices. The user is responsible for having the right to use them."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"price file not found: {p}")
    px = pd.read_csv(p, index_col=0, parse_dates=True)
    return px, {"source": f"user-supplied file {p.name}", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "read_utc": now()}


def load_prices(cfg: dict, download: bool = True) -> tuple[pd.DataFrame, dict]:
    """Cached prices when they match the configuration; otherwise download, if that was allowed."""
    f, m = cache_paths()
    tickers = [t for s in cfg["universe"].values() for t in s]
    if f.exists():
        meta = json.loads(m.read_text())
        if set(meta["requested"]) == set(tickers) and (meta["start"], meta["end"]) == (str(cfg["start"]), str(cfg["end"])):
            return pd.read_parquet(f), meta
    if not download:
        raise FileNotFoundError("no cached prices for this universe. " + YAHOO_NOTICE)
    px = download_prices(tickers, str(cfg["start"]), str(cfg["end"]))
    return px, json.loads(m.read_text())
