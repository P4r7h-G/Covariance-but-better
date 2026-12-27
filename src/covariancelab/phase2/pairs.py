"""Related real pairs: data handling, development-only screening, and walk-forward study of SYNTHETIC exchange options.

Nothing here downloads data. Open prices (up to 2019-12-31) are used for development, validation, and screening.
Sealed prices (2020-01-01 onwards) are NEVER opened unless unlocked once by ``phase2 confirm`` after sealing.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import TRADING_DAYS
from ..config import Paths, environment, find_root, load_config, now, source_hash, write_json
from ..derivatives.analytic import margrabe
from ..evaluation.inference import block_bootstrap_indices, expected_shortfall
from .estimators import IDENTICAL, LABELS, estimate_all
from .run import DT, Q, hedge_batch

NOT_RUN = "not run: no approved data"
REQUIRED = ["date", "ticker", "close"]
ASYNC_HORIZONS = (1, 5, 10, 21)


# ---- data handling ---------------------------------------------------------------------------------------------

def read_long_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {missing}")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("duplicate (date, ticker) rows")
    if (df["close"] <= 0).any():
        raise ValueError("non-positive prices")
    for c, v in (("dividend", 0.0), ("split", 1.0)):
        df[c] = df[c].fillna(v) if c in df else v
    return df


def total_return_index(df: pd.DataFrame) -> pd.DataFrame:
    """Raw closes to total-return prices, one column per ticker, starting at 1.

    On an ex-date the holder of one old share owns ``split`` new shares, each worth close + dividend.
    Exported Yahoo closes already include splits and set ``split`` to 1 so splits are never double-counted.
    """
    out = {}
    for t, g in df.sort_values("date").groupby("ticker"):
        g = g.set_index("date")
        gross = g["split"] * (g["close"] + g["dividend"]) / g["close"].shift()
        out[t] = gross.fillna(1.0).cumprod()
    return pd.DataFrame(out)


def to_currency(px: pd.DataFrame, currency: dict[str, str], fx: pd.DataFrame, base: str) -> pd.DataFrame:
    """Convert to ``base``. Dates without an exchange rate become missing; rates are never carried forward."""
    out = px.copy()
    for t in px:
        cur = currency.get(t, base)
        if cur != base:
            if cur not in fx:
                raise ValueError(f"no exchange rate for {cur}")
            out[t] = px[t] * fx[cur].reindex(px.index)
    return out


def aligned_returns(px: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Log returns between consecutive sessions on which every asset traded. Returns across a gap are dropped."""
    ok = px.notna().all(axis=1)
    r = np.log(px).diff()
    keep = ok & ok.shift(fill_value=False)
    return r[keep], {"sessions_in_union": len(px), "incomplete_sessions": int((~ok).sum()),
                     "returns_dropped_next_to_gaps": int((ok & ~keep).sum()) - (int(ok.iloc[0]) if len(ok) else 0),
                     "returns_used": int(keep.sum())}


def single_session_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker single-session log returns; any gap produces NaN rather than a multi-day return."""
    out = {}
    for c in px.columns:
        s = px[c]
        ok = s.notna() & s.shift().notna()
        out[c] = np.log(s).diff().where(ok)
    return pd.DataFrame(out, index=px.index)


def aggregate_returns(r: pd.DataFrame, k: int) -> pd.DataFrame:
    """Non-overlapping k-session returns, ending at the last observation. Reduces asynchronous-close bias."""
    n = len(r) // k
    if n == 0:
        return r.iloc[0:0]
    x = r.iloc[len(r) - n * k:]
    return pd.DataFrame(x.to_numpy().reshape(n, k, -1).sum(1), index=x.index[k - 1:: k], columns=r.columns)


def asynchrony_ratio(x: np.ndarray, k: int = 5) -> float:
    """Daily spread variance over k-day spread variance per day. Well above 1 suggests mean reversion or stale/async closes."""
    x = np.asarray(x, float)
    x = x - np.mean(x)
    if len(x) < k or np.mean(x**2) <= 0:
        return float("nan")
    s = np.convolve(x, np.ones(k), "valid")
    denom = float(np.mean(s**2) / k)
    return float(np.mean(x**2) / denom) if denom > 0 else float("nan")


def _pair_spec(item) -> dict:
    if isinstance(item, dict):
        return {"a": str(item["a"]), "b": str(item["b"]), "price_only": bool(item.get("price_only", False))}
    return {"a": str(item[0]), "b": str(item[1]), "price_only": False}


def _resolve(root: Path, p) -> Path:
    path = Path(p)
    return path if path.is_absolute() else root / path


def _load_category_frames(name: str, spec: dict, end, include_sealed: bool = False):
    """Load total-return and price-only price frames up to ``end``.

    Sealed files are NEVER opened unless ``include_sealed=True`` AND ``simulate._UNLOCKED`` is verified.
    """
    root = find_root()
    if spec.get("source") is None:
        return None
    if include_sealed:
        from .simulate import _UNLOCKED
        if not _UNLOCKED:
            raise PermissionError("sealed pair prices cannot be read until unlocked by `phase2 confirm`")
    if spec["source"] == "cached":
        return None
    src_path = _resolve(root, spec["source"])
    if not src_path.exists():
        return None
    frames = [read_long_csv(src_path)]
    sources = [src_path.name]
    if include_sealed and spec.get("sealed_source"):
        s_path = _resolve(root, spec["sealed_source"])
        if not s_path.exists():
            raise FileNotFoundError(f"{name}: sealed source not found at {s_path}")
        frames.append(read_long_csv(s_path))
        sources.append(f"sealed/{s_path.name}")
    df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    if df.duplicated(["date", "ticker"]).any():
        raise ValueError(f"{name}: duplicate (date, ticker) rows after combining sources")
    df = df[df["date"] <= pd.Timestamp(str(end))]
    px_tr = total_return_index(df)
    px_po = total_return_index(df.assign(dividend=0.0))
    utc_map = df.groupby("ticker")["close_utc"].first().to_dict() if "close_utc" in df else {}
    cur_map = df.groupby("ticker")["currency"].first().to_dict() if "currency" in df else {}
    if cur_map and len(set(cur_map.values())) > 1:
        if not spec.get("fx_file"):
            raise ValueError(f"{name}: prices use several currencies but no fx_file was given")
        fx_parts = [pd.read_csv(_resolve(root, spec["fx_file"]), index_col=0, parse_dates=True)]
        if include_sealed and spec.get("sealed_fx_file"):
            sf_path = _resolve(root, spec["sealed_fx_file"])
            if not sf_path.exists():
                raise FileNotFoundError(f"{name}: sealed fx_file not found at {sf_path}")
            fx_parts.append(pd.read_csv(sf_path, index_col=0, parse_dates=True))
        fx = pd.concat(fx_parts).sort_index()
        fx = fx[~fx.index.duplicated(keep="last")].loc[: pd.Timestamp(str(end))]
        px_tr = to_currency(px_tr, cur_map, fx, spec["base_currency"])
        px_po = to_currency(px_po, cur_map, fx, spec["base_currency"])
    info = {"source": " + ".join(sources), "tickers_loaded": int(px_tr.shape[1]),
            "first_date": str(px_tr.index.min().date()) if len(px_tr) else None,
            "last_date": str(px_tr.index.max().date()) if len(px_tr) else None}
    return px_tr, px_po, utc_map, info


def load_category(name: str, spec: dict, cfg: dict, end) -> tuple[pd.DataFrame, dict, dict | None, list | None] | None:
    """Backward-compatible single-frame loader up to ``end`` (open data only)."""
    root = find_root()
    if spec.get("source") is None:
        return None
    if spec["source"] == "cached":
        from ..data.historical import clean_prices
        f = root / "data" / "raw" / "adjusted_close.parquet"
        if not f.exists():
            return None
        px = pd.read_parquet(f).loc[: str(end)]
        px, q = clean_prices(px, cfg["max_missing"])
        uni = load_config(root / "configs" / "historical.yaml")["universe"]
        meta = json.loads(f.with_suffix(".json").read_text())
        return (np.log(px).diff().dropna(), {"source": meta["source"], "sha256": meta["sha256"], "checks": q},
                {t: s for s, ts in uni.items() for t in ts}, None)
    got = _load_category_frames(name, spec, end, include_sealed=False)
    if got is None:
        return None
    px_tr, _, utc_map, info = got
    r, q = aligned_returns(px_tr)
    pairs = [(_pair_spec(p)["a"], _pair_spec(p)["b"]) for p in spec["pairs"]]
    q["asynchrony_ratio"] = {f"{a}/{b}": asynchrony_ratio(r[a] - r[b]) for a, b in pairs if a in r and b in r}
    if utc_map and len(set(utc_map.values())) > 1:
        q["different_close_times"] = True
        r = aggregate_returns(r, 5)
        q["aggregated_to_sessions"] = 5
    return r, {**info, "checks": q}, None, pairs


# ---- pre-specified development-only screening & async diagnostics ----------------------------------------------

def screen_pairs(cfg: dict) -> pd.DataFrame:
    """Screen every configured pair using development-period OPEN data ONLY.

    Rule: synchronous, tradable pairs with >= min_returns development observations and 21-day spread variance ratio
    < max_variance_ratio (2.0) are eligible for model-based exchange-option pricing/hedging; synchronous pairs with
    ratio >= 2.0 (or untradable indices) are classified as ``model_does_not_apply``; cross-time-zone pairs are
    ``descriptive_asynchronous``.
    """
    sc = cfg.get("screen", {})
    s_start = pd.Timestamp(str(sc.get("start", cfg["periods"]["development"][0])))
    s_end = pd.Timestamp(str(sc.get("end", cfg["periods"]["development"][1])))
    k_days = int(sc.get("k_days", 21))
    max_vr = float(sc.get("max_variance_ratio", 2.0))
    min_n = int(sc.get("min_returns", 252))
    hi_rho = float(sc.get("high_rho_threshold", 0.90))
    rows = []
    for cat, spec in cfg["categories"].items():
        if spec.get("source") in (None, "cached"):
            continue
        got = _load_category_frames(cat, spec, s_end, include_sealed=False)
        if got is None:
            continue
        px_tr, px_po, utc_map, _ = got
        tradable = bool(spec.get("tradable", True))
        for raw_p in spec.get("pairs", []):
            p = _pair_spec(raw_p)
            a, b, po = p["a"], p["b"], p["price_only"]
            slot = f"{a}/{b}"
            if a not in px_tr.columns or b not in px_tr.columns:
                rows.append({"category": cat, "pair": slot, "a": a, "b": b, "price_only": po, "tradable": tradable,
                             "synchronous": False, "n_dev": 0, "rho_dev": np.nan, "spread_vol_dev": np.nan,
                             "vr5_dev": np.nan, "vr21_dev": np.nan, "eligibility": "missing_data", "rho_stratum": ""})
                continue
            sync = (utc_map.get(a) == utc_map.get(b)) if utc_map else True
            px_pair = (px_po if po else px_tr)[[a, b]]
            r_ab, _ = aligned_returns(px_pair)
            r_dev = r_ab.loc[s_start: s_end]
            n_dev = len(r_dev)
            if n_dev >= 60:
                sp = (r_dev[a] - r_dev[b]).to_numpy()
                vr21 = asynchrony_ratio(sp, k_days)
                vr5 = asynchrony_ratio(sp, 5)
                rho = float(r_dev[a].corr(r_dev[b]))
                svol = float(np.std(sp, ddof=1) * np.sqrt(TRADING_DAYS))
            else:
                vr21 = vr5 = rho = svol = float("nan")
            if not sync:
                elig = "descriptive_asynchronous"
            elif n_dev < min_n:
                elig = "descriptive_late_start"
            elif tradable and np.isfinite(vr21) and vr21 < max_vr:
                elig = "eligible"
            else:
                elig = "model_does_not_apply"
            stratum = ("high" if rho >= hi_rho else "moderate") if elig == "eligible" else ""
            rows.append({"category": cat, "pair": slot, "a": a, "b": b, "price_only": po, "tradable": tradable,
                         "synchronous": sync, "n_dev": n_dev, "rho_dev": rho, "spread_vol_dev": svol,
                         "vr5_dev": vr5, "vr21_dev": vr21, "eligibility": elig, "rho_stratum": stratum})
    return pd.DataFrame(rows)


def asynchronous_summary(px_tr: pd.DataFrame, pairs_list: list[dict], start, end,
                         horizons: tuple[int, ...] = ASYNC_HORIZONS) -> pd.DataFrame:
    """Descriptive multi-horizon statistics (1, 5, 10, 21 days) for cross-time-zone dual listings."""
    t0, t1 = pd.Timestamp(str(start)), pd.Timestamp(str(end))
    rows = []
    for p in pairs_list:
        a, b = p["a"], p["b"]
        if a not in px_tr.columns or b not in px_tr.columns:
            continue
        r_ab, _ = aligned_returns(px_tr[[a, b]])
        r_per = r_ab.loc[t0: t1]
        if len(r_per) < max(horizons):
            continue
        sp1 = (r_per[a] - r_per[b]).to_numpy()
        rec = {"pair": f"{a}/{b}", "a": a, "b": b, "sessions": len(r_per),
               "first": str(r_per.index.min().date()), "last": str(r_per.index.max().date())}
        for k in horizons:
            rk = r_per if k == 1 else aggregate_returns(r_per, k)
            spk = (rk[a] - rk[b]).to_numpy()
            rec[f"n_{k}d"] = len(rk)
            rec[f"spread_vol_{k}d"] = float(np.std(spk, ddof=1) * np.sqrt(TRADING_DAYS / k)) if len(rk) > 1 else np.nan
            rec[f"rho_{k}d"] = float(rk[a].corr(rk[b])) if len(rk) > 1 else np.nan
            rec[f"vr_{k}d"] = 1.0 if k == 1 else asynchrony_ratio(sp1, k)
        rows.append(rec)
    return pd.DataFrame(rows)


# ---- selection & scheduling ------------------------------------------------------------------------------------

def select_pairs(train: pd.DataFrame, sectors: dict[str, str], min_rho: float) -> dict[str, tuple[str, str, float]]:
    """Most correlated pair in each sector, from training returns alone. Weakly linked sectors give no pair."""
    R = train.corr()
    out = {}
    for s in dict.fromkeys(sectors[c] for c in train):
        cols = [c for c in train if sectors[c] == s]
        best = max(((a, b, float(R.loc[a, b])) for i, a in enumerate(cols) for b in cols[i + 1:]), key=lambda x: x[2],
                   default=None)
        if best and best[2] >= min_rho:
            out[s] = best
    return out


def schedule(ret: pd.DataFrame, cfg: dict, start, end, sectors=None, fixed=None) -> list[dict]:
    """Contracts whose whole life lies in [start, end]. Pairs are re-chosen each January from earlier data only."""
    T, H, F = cfg["window"], cfg["horizon"], cfg["formation_days"]
    idx, start, end = ret.index, pd.Timestamp(str(start)), pd.Timestamp(str(end))
    out, year, pairs = [], None, {}
    first = max(int(idx.searchsorted(start)), F if fixed is None else T)
    for s in range(first, len(idx) - H + 1, cfg["step"]):
        if idx[s + H - 1] > end:
            break
        if fixed is not None:
            pairs = {f"{a}/{b}": (a, b, np.nan) for a, b in fixed}
        elif idx[s].year != year:
            year = idx[s].year
            pairs = select_pairs(ret.iloc[s - F: s], sectors, cfg["min_formation_rho"])
        out += [{"s": s, "date": idx[s], "grid_date": idx[s], "slot": k, "a": a, "b": b, "formation_rho": r}
                for k, (a, b, r) in pairs.items()]
    return out


def build_grid_dates(cal: pd.DatetimeIndex, start, end, horizon: int, step: int) -> list[pd.Timestamp]:
    """Shared contract start-date grid so simultaneous pairs across categories share the same block-bootstrap date."""
    t0, t1 = pd.Timestamp(str(start)), pd.Timestamp(str(end))
    cal = pd.DatetimeIndex(sorted(cal.unique()))
    first = int(cal.searchsorted(t0))
    out = []
    for pos in range(first, len(cal) - horizon + 1, step):
        if cal[pos + horizon - 1] > t1:
            break
        out.append(cal[pos])
    return out


# ---- walk forward ----------------------------------------------------------------------------------------------

def _one(args):
    from threadpoolctl import threadpool_limits
    if len(args) == 5:
        X, job, T, H, every = args
        tradable = True
    else:
        X, job, T, H, every, tradable = args
    with threadpool_limits(1):
        steps = range(0, H, every) if tradable else (0,)
        ests = [estimate_all(X[d: T + d].copy(), H - d) for d in steps]
        names = list(ests[0].v)
        V = np.array([list(e.v.values()) for e in ests]).T * TRADING_DAYS
    fut = X[T: T + H, :2]
    x = fut[:, 0] - fut[:, 1]
    real = float(np.mean(x**2) * TRADING_DAYS)          # evaluation only
    S = 100 * np.exp(np.vstack([np.zeros(2), np.cumsum(fut, axis=0)]))
    ref = float(margrabe(100.0, 100.0, real, H * DT, Q, Q))
    df = pd.DataFrame({**job, "estimator": names, "v": V[:, 0], "v_realised": real, "reference": ref,
                       "rho_window": float(np.corrcoef(X[:T, 0], X[:T, 1])[0, 1]),
                       "rho_realised": float(np.corrcoef(fut.T)[0, 1]),
                       "price_error_bp": 100 * (margrabe(100.0, 100.0, V[:, 0], H * DT, Q, Q) - ref)})
    if tradable:
        own = np.arange(H) // every
        for f in (1, 5):
            p, fv, to = hedge_batch(S, V, own, ref, f)
            df[f"pnl_{f}_bp"], df[f"fv_turnover_{f}"], df[f"turnover_{f}"] = 100 * p, fv, to
    else:
        for f in (1, 5):
            df[f"pnl_{f}_bp"], df[f"fv_turnover_{f}"], df[f"turnover_{f}"] = np.nan, np.nan, np.nan
    return df


def walk_forward(ret: pd.DataFrame, jobs: list[dict], cfg: dict) -> pd.DataFrame:
    T, H = cfg["window"], cfg["horizon"]
    A, cols = ret.to_numpy(), list(ret.columns)
    args = []
    for j in jobs:
        i, k = cols.index(j["a"]), cols.index(j["b"])
        order = [i, k, *[q for q in range(len(cols)) if q not in (i, k)]]
        args.append((A[j["s"] - T: j["s"] + H][:, order], j, T, H, cfg["reestimate_every"], bool(j.get("tradable", True))))
    if cfg["workers"] <= 1:
        return pd.concat(map(_one, args), ignore_index=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        return pd.concat(ex.map(_one, args, chunksize=8), ignore_index=True)


def _walk_forward_category(cat: str, px_tr: pd.DataFrame, px_po: pd.DataFrame, utc_map: dict,
                           spec: dict, cfg: dict, start, end, grid_dates: list[pd.Timestamp],
                           screen_map: dict[str, dict]) -> pd.DataFrame:
    """Walk-forward every synchronous pair in a category using complete-history synchronous background assets."""
    T, H = cfg["window"], cfg["horizon"]
    tradable = bool(spec.get("tradable", True))
    exclude_bg = set(spec.get("exclude_background", []))
    r_bg_tr = single_session_returns(px_tr)
    r_bg_po = single_session_returns(px_po)
    t_end = pd.Timestamp(str(end))
    args = []
    for raw_p in spec.get("pairs", []):
        p = _pair_spec(raw_p)
        a, b, po = p["a"], p["b"], p["price_only"]
        slot = f"{a}/{b}"
        if a not in px_tr.columns or b not in px_tr.columns:
            continue
        sync = (utc_map.get(a) == utc_map.get(b)) if utc_map else True
        if not sync:
            continue
        pair_utc = utc_map.get(a) if utc_map else None
        px_pair = (px_po if po else px_tr)[[a, b]]
        r_ab, _ = aligned_returns(px_pair)
        if len(r_ab) < T + H:
            continue
        r_bg = r_bg_po if po else r_bg_tr
        bg_candidates = [c for c in r_bg.columns if c not in (a, b) and c not in exclude_bg
                         and (pair_utc is None or utc_map.get(c) == pair_utc)]
        sc = screen_map.get(slot, {})
        used_s = set()
        for gd in grid_dates:
            s = int(r_ab.index.searchsorted(gd))
            if s < T or s + H > len(r_ab) or s in used_s:
                continue
            if (r_ab.index[s] - gd).days > 5 or r_ab.index[s + H - 1] > t_end:
                continue
            used_s.add(s)
            win_dates = r_ab.index[s - T: s + H]
            # Background assets must have complete single-session returns across the window and nonzero variance in [0, T)
            if bg_candidates:
                bg_sub = r_bg.loc[win_dates, bg_candidates]
                ok_bg = bg_sub.notna().all(axis=0) & (bg_sub.iloc[:T].std(axis=0) > 0)
                bg_cols = [c for c in bg_candidates if ok_bg[c]]
                X = np.column_stack([r_ab.iloc[s - T: s + H][[a, b]].to_numpy(), bg_sub[bg_cols].to_numpy()]) if bg_cols else r_ab.iloc[s - T: s + H][[a, b]].to_numpy()
            else:
                bg_cols = []
                X = r_ab.iloc[s - T: s + H][[a, b]].to_numpy()
            job = {"s": s, "date": r_ab.index[s], "grid_date": gd, "category": cat, "slot": slot, "a": a, "b": b,
                   "price_only": po, "tradable": tradable, "n_assets": int(X.shape[1]),
                   "eligibility": sc.get("eligibility", "eligible"), "rho_stratum": sc.get("rho_stratum", ""),
                   "vr21_dev": sc.get("vr21_dev", np.nan), "formation_rho": sc.get("rho_dev", np.nan)}
            args.append((X, job, T, H, cfg["reestimate_every"], tradable))
    if not args:
        return pd.DataFrame()
    if cfg["workers"] <= 1:
        return pd.concat(map(_one, args), ignore_index=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        return pd.concat(ex.map(_one, args, chunksize=8), ignore_index=True)


# ---- inference & summary tables --------------------------------------------------------------------------------

def block_compare(df: pd.DataFrame, a: str, b: str, col: str, block: int, draws: int, seed: int = 0) -> dict:
    """Pooled log RMSE ratio and RMSE difference, resampling blocks of start dates with all pairs of a date together.

    Confidence intervals and p-values invert the exact same percentile block-bootstrap distribution ``BL``.
    """
    empty = {"a": a, "b": b, "outcome": col, "block_dates": int(block), "dates": 0, "contracts": 0,
             "rmse_a": np.nan, "rmse_b": np.nan, "pct": np.nan, "pct_lo": np.nan, "pct_hi": np.nan,
             "pct_lo90": np.nan, "pct_hi90": np.nan, "diff_bp": np.nan, "diff_lo": np.nan, "diff_hi": np.nan,
             "diff_lo90": np.nan, "diff_hi90": np.nan, "p_a_better": np.nan, "p_a_worse": np.nan,
             "p_two_sided": np.nan, "top5_date_share_a": np.nan, "top5_date_share_b": np.nan}
    sub = df[df.estimator.isin([a, b])].dropna(subset=[col])
    if sub.empty:
        return empty
    dcol = "grid_date" if "grid_date" in sub.columns else "date"
    sq = sub.assign(sq=lambda d: d[col] ** 2).groupby([dcol, "estimator"], observed=True)["sq"]
    s_df = sq.sum().unstack().dropna(subset=[a, b])
    n_df = sq.count().unstack().loc[s_df.index]
    if s_df.empty:
        return empty
    n = n_df[a].to_numpy()
    x, y = s_df[a].to_numpy(), s_df[b].to_numpy()
    eff_block = min(int(block), len(n))
    ix = block_bootstrap_indices(len(n), eff_block, draws, np.random.default_rng(seed))
    f = lambda i: (np.sqrt(x[i].sum(-1) / n[i].sum(-1)), np.sqrt(y[i].sum(-1) / n[i].sum(-1)))
    (ra, rb), (Ba, Bb) = f(np.arange(len(n))), f(ix)
    BL = np.log(Ba / Bb)
    BD = Ba - Bb
    L = np.quantile(BL, [0.025, 0.05, 0.95, 0.975])
    D = np.quantile(BD, [0.025, 0.05, 0.95, 0.975])
    B = len(BL)
    p_a_better = float((np.sum(BL >= 0.0) + 1) / (B + 1))
    p_a_worse = float((np.sum(BL <= 0.0) + 1) / (B + 1))
    p_two_sided = float(min(1.0, 2.0 * min(p_a_better, p_a_worse)))
    k_top = min(5, len(x))
    top5_a = float(np.sort(x)[-k_top:].sum() / max(x.sum(), 1e-300))
    top5_b = float(np.sort(y)[-k_top:].sum() / max(y.sum(), 1e-300))
    return {"a": a, "b": b, "outcome": col, "block_dates": int(block), "dates": len(n), "contracts": int(n.sum()),
            "rmse_a": float(ra), "rmse_b": float(rb), "pct": float(ra / rb - 1),
            "pct_lo": float(np.expm1(L[0])), "pct_hi": float(np.expm1(L[3])),
            "pct_lo90": float(np.expm1(L[1])), "pct_hi90": float(np.expm1(L[2])),
            "diff_bp": float(ra - rb), "diff_lo": float(D[0]), "diff_hi": float(D[3]),
            "diff_lo90": float(D[1]), "diff_hi90": float(D[2]),
            "p_a_better": p_a_better, "p_a_worse": p_a_worse, "p_two_sided": p_two_sided,
            "top5_date_share_a": top5_a, "top5_date_share_b": top5_b}


def pair_dispersion(df: pd.DataFrame, comparisons_list: list[tuple[str, str]],
                    col: str = "price_error_bp") -> pd.DataFrame:
    """Per-pair RMSE comparison and leave-one-pair-out contribution (audit item M2)."""
    rows = []
    for a, b in comparisons_list:
        sub = df[df.estimator.isin([a, b])].dropna(subset=[col])
        if sub.empty:
            continue
        for slot, g in sub.groupby("slot", observed=True):
            ga = g[g.estimator == a][col].to_numpy()
            gb = g[g.estimator == b][col].to_numpy()
            if len(ga) == 0 or len(gb) == 0:
                continue
            ra = float(np.sqrt(np.mean(ga**2)))
            rb = float(np.sqrt(np.mean(gb**2)))
            cat = str(g["category"].iloc[0]) if "category" in g.columns else ""
            elig = str(g["eligibility"].iloc[0]) if "eligibility" in g.columns else ""
            strat = str(g["rho_stratum"].iloc[0]) if "rho_stratum" in g.columns else ""
            rows.append({"a": a, "b": b, "outcome": col, "category": cat, "slot": slot,
                         "eligibility": elig, "rho_stratum": strat, "contracts": int(len(ga)),
                         "rmse_a": ra, "rmse_b": rb,
                         "pct": float(ra / rb - 1) if rb > 0 else np.nan,
                         "diff_bp": float(ra - rb)})
    return pd.DataFrame(rows)


def lopo_summary(df: pd.DataFrame, a: str, b: str, col: str = "price_error_bp") -> dict:
    """Leave-one-pair-out pooled RMSE ratio range and per-pair dispersion summary."""
    sub = df[df.estimator.isin([a, b])].dropna(subset=[col])
    if sub.empty:
        return {}
    pdisp = pair_dispersion(sub, [(a, b)], col)
    slots = list(pdisp["slot"].unique())
    lopo_pcts = []
    if len(slots) > 1:
        for drop in slots:
            g = sub[sub["slot"] != drop]
            ra = float(np.sqrt(np.mean(g[g.estimator == a][col].to_numpy() ** 2)))
            rb = float(np.sqrt(np.mean(g[g.estimator == b][col].to_numpy() ** 2)))
            if rb > 0:
                lopo_pcts.append(ra / rb - 1.0)
    pcts = pdisp["pct"].dropna().to_numpy()
    diffs = pdisp["diff_bp"].dropna().to_numpy()
    return {
        "n_pairs": int(len(pcts)),
        "share_a_better": float(np.mean(pcts < 0.0)) if len(pcts) else np.nan,
        "share_a_worse": float(np.mean(pcts > 0.0)) if len(pcts) else np.nan,
        "pair_pct_min": float(np.min(pcts)) if len(pcts) else np.nan,
        "pair_pct_median": float(np.median(pcts)) if len(pcts) else np.nan,
        "pair_pct_max": float(np.max(pcts)) if len(pcts) else np.nan,
        "pair_diff_min_bp": float(np.min(diffs)) if len(diffs) else np.nan,
        "pair_diff_median_bp": float(np.median(diffs)) if len(diffs) else np.nan,
        "pair_diff_max_bp": float(np.max(diffs)) if len(diffs) else np.nan,
        "lopo_pct_min": float(min(lopo_pcts)) if lopo_pcts else np.nan,
        "lopo_pct_max": float(max(lopo_pcts)) if lopo_pcts else np.nan,
    }


def tables(df: pd.DataFrame, cfg: dict, sel: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .analysis import main_estimators
    raw_blocks = cfg["analysis"]["block_dates"]
    blocks = [int(raw_blocks)] if isinstance(raw_blocks, (int, np.integer)) else [int(x) for x in raw_blocks]
    draws = int(cfg["analysis"]["bootstrap_draws"])
    keep = main_estimators(sel)
    le = np.log(df.v / df.v_realised)
    df = df.assign(log_err=le, qlike=np.exp(-le) + le - 1)
    has_hedge = df["pnl_1_bp"].notna().any()
    if has_hedge:
        for bps in (5.0, 10.0):
            df[f"pnl_1_bp_cost{bps:g}"] = df.pnl_1_bp - bps * 1e-2 * df.fv_turnover_1
    dcol = "grid_date" if "grid_date" in df.columns else "date"
    s = []
    for e, g in df[df.estimator.isin(keep)].groupby("estimator", observed=True):
        gh = g.dropna(subset=["pnl_1_bp"]) if has_hedge else g.iloc[0:0]
        s.append({"estimator": e, "label": LABELS[e], "contracts": len(g), "dates": int(g[dcol].nunique()),
                  "price_rmse_bp": float(np.sqrt(np.mean(g.price_error_bp**2))),
                  "price_bias_bp": float(g.price_error_bp.mean()),
                  "rel_price_rmse": float(np.sqrt(np.mean(g.price_error_bp**2)) / (100 * g.reference.mean())),
                  "log_var_bias": float(g.log_err.mean()), "log_var_rmse": float(np.sqrt(np.mean(g.log_err**2))),
                  "qlike": float(g.qlike.mean()),
                  "hedge_rmse_bp": float(np.sqrt(np.mean(gh.pnl_1_bp**2))) if len(gh) else np.nan,
                  "hedge_sd_bp": float(gh.pnl_1_bp.std()) if len(gh) else np.nan,
                  "hedge_es95_bp": float(expected_shortfall(gh.pnl_1_bp)) if len(gh) else np.nan,
                  "turnover": float(gh.turnover_1.mean() / 100) if len(gh) else np.nan})
    cols = ("price_error_bp", "pnl_1_bp", "pnl_1_bp_cost5", "pnl_1_bp_cost10") if has_hedge else ("price_error_bp",)
    rows = []
    for blk in blocks:
        for col in cols:
            for b in dict.fromkeys(["direct_sample", sel["strongest_direct"]]):
                rows += [block_compare(df, a, b, col, block=blk, draws=draws)
                         for a in keep if a != b and IDENTICAL.get(a) != b]
    return pd.DataFrame(s).sort_values("price_rmse_bp"), pd.DataFrame(rows)


def _write_group(df: pd.DataFrame, prefix: str, T_dir: Path, cfg: dict, sel: dict) -> dict:
    s, c = tables(df, cfg, sel)
    s.to_csv(T_dir / f"{prefix}_summary.csv", index=False)
    c.to_csv(T_dir / f"{prefix}_comparisons.csv", index=False)
    cand = sel.get("candidate", "c3_combo")
    key_pairs = [("lw_cc", "direct_sample"), (cand, sel["strongest_direct"]),
                 ("lw_identity", "direct_sample"), ("nls", "direct_sample"), ("dcc", sel["strongest_direct"])]
    pd_df = pair_dispersion(df, key_pairs, "price_error_bp")
    if len(pd_df):
        pd_df.to_csv(T_dir / f"{prefix}_pair_dispersion.csv", index=False)
    u = df.drop_duplicates(["date", "slot"])
    cols_agg = {"contracts": ("date", "size"), "first": ("date", "min"), "last": ("date", "max"),
                "formation_rho": ("formation_rho", "mean"), "window_rho": ("rho_window", "mean"),
                "realised_rho": ("rho_realised", "mean")}
    if "vr21_dev" in u.columns:
        cols_agg["vr21_dev"] = ("vr21_dev", "first")
    grp_cols = [c_ for c_ in ("category", "slot", "a", "b", "eligibility", "rho_stratum") if c_ in u.columns]
    u.groupby(grp_cols, dropna=False).agg(**cols_agg).reset_index().to_csv(T_dir / f"{prefix}_pairs.csv", index=False)
    dcol = "grid_date" if "grid_date" in u.columns else "date"
    return {"contracts": int(len(u)), "pairs": int(u["slot"].nunique()), "start_dates": int(u[dcol].nunique()),
            "first": str(u["date"].min().date()), "last_start": str(u["date"].max().date()),
            "window_rho_quantiles": u.rho_window.quantile([0, .1, .5, .9, 1]).round(3).tolist(),
            "lopo_lw_cc_vs_direct_sample": lopo_summary(df, "lw_cc", "direct_sample", "price_error_bp"),
            "lopo_candidate_vs_direct": lopo_summary(df, cand, sel["strongest_direct"], "price_error_bp")}


def run_pairs(cfg: dict, period: str, sel: dict) -> dict:
    include_sealed = period.startswith("confirmation")
    if include_sealed:
        from .simulate import _UNLOCKED
        if not _UNLOCKED:
            raise PermissionError("the later period is evaluated once, by `phase2 confirm`")
    a, b = cfg["periods"][period]
    P = Paths(cfg["name"]).make()
    T_dir = P.tables / period
    T_dir.mkdir(parents=True, exist_ok=True)
    status, t0 = {}, time.perf_counter()

    # Step 1: pre-specified development-only screening (never touches sealed data)
    screening = screen_pairs(cfg) if any(spec.get("source") not in (None, "cached") for spec in cfg["categories"].values()) else pd.DataFrame()
    if len(screening):
        screening.to_csv(T_dir / "screening.csv", index=False)
    screen_by_cat = {cat: g.set_index("pair").to_dict("index") for cat, g in screening.groupby("category")} if len(screening) else {}

    # Step 2: load categories and build a shared trading calendar grid for contemporaneous block resampling
    loaded, cal_dates = {}, []
    for name, spec in cfg["categories"].items():
        if spec.get("source") is None:
            status[name] = {"status": NOT_RUN}
            continue
        if spec["source"] == "cached":
            got = load_category(name, spec, cfg, b)
            if got is None:
                status[name] = {"status": NOT_RUN}
            else:
                loaded[name] = ("cached", got)
            continue
        got = _load_category_frames(name, spec, b, include_sealed=include_sealed)
        if got is None:
            status[name] = {"status": NOT_RUN}
            continue
        loaded[name] = ("frames", got)
        if name != "dual_listings":
            cal_dates.append(got[0].index)
    ref_cal = pd.DatetimeIndex(sorted(set().union(*(set(ix) for ix in cal_dates)))) if cal_dates else (
        next(iter(loaded.values()))[1][0].index if loaded else pd.DatetimeIndex([]))
    grid_dates = build_grid_dates(ref_cal, a, b, cfg["horizon"], cfg["step"]) if len(ref_cal) else []

    # Step 3: run each category
    all_frames = []
    for name, spec in cfg["categories"].items():
        if name not in loaded:
            continue
        kind, got = loaded[name]
        if kind == "cached":
            ret, src, sectors, fixed = got
            jobs = schedule(ret, cfg, a, b, sectors, fixed)
            if not jobs:
                status[name] = {"status": "not run: history too short", **src}
                continue
            df = walk_forward(ret, jobs, cfg)
            df.to_parquet(P.raw / f"{period}__{name}.parquet")
            meta_cat = _write_group(df, name, T_dir, cfg, sel)
            status[name] = {"status": "run", **src, **meta_cat}
            continue

        px_tr, px_po, utc_map, src = got
        # Descriptive multi-horizon table for asynchronous cross-time-zone pairs
        async_pairs = [_pair_spec(p) for p in spec.get("pairs", [])
                       if _pair_spec(p)["a"] in px_tr.columns and _pair_spec(p)["b"] in px_tr.columns
                       and utc_map and utc_map.get(_pair_spec(p)["a"]) != utc_map.get(_pair_spec(p)["b"])]
        async_info = {}
        if async_pairs:
            adf = asynchronous_summary(px_tr, async_pairs, a, b)
            adf.to_csv(T_dir / f"{name}_asynchronous.csv", index=False)
            async_info = {"asynchronous_pairs_descriptive_only": len(adf)}

        df = _walk_forward_category(name, px_tr, px_po, utc_map, spec, cfg, a, b, grid_dates, screen_by_cat.get(name, {}))
        if df.empty:
            status[name] = {"status": "not run: history too short", **src, **async_info}
            continue
        df.to_parquet(P.raw / f"{period}__{name}.parquet")
        meta_cat = _write_group(df, name, T_dir, cfg, sel)
        status[name] = {"status": "run", "tradable": bool(spec.get("tradable", True)), **src, **meta_cat, **async_info}
        all_frames.append(df)

    # Step 4: pooled tables separated by pre-specified variance-ratio screening rule
    pooled_status = {}
    if all_frames:
        full = pd.concat(all_frames, ignore_index=True)
        pools = {
            "eligible_all": full[full["eligibility"] == "eligible"],
            "eligible_high_rho": full[(full["eligibility"] == "eligible") & (full["rho_stratum"] == "high")],
            "eligible_moderate_rho": full[(full["eligibility"] == "eligible") & (full["rho_stratum"] == "moderate")],
            "model_does_not_apply": full[full["eligibility"] == "model_does_not_apply"],
        }
        for pname, psub in pools.items():
            if len(psub):
                pooled_status[pname] = _write_group(psub, pname, T_dir, cfg, sel)

    screen_counts = screening["eligibility"].value_counts().to_dict() if len(screening) else {}
    meta = {"period": period, "bounds": [str(a), str(b)], "finished_utc": now(),
            "wall_seconds": time.perf_counter() - t0, "categories": status, "pooled": pooled_status,
            "screening_counts": screen_counts, "selection_used": sel, "source_sha256": source_hash(),
            "environment": environment(),
            "status": "CONFIRMATORY" if period == "confirmation" else "NOT CONFIRMATORY",
            "labels": "contracts are synthetic; no market option prices were used"}
    write_json(P.meta / f"run_{period}.json", meta)
    return meta
