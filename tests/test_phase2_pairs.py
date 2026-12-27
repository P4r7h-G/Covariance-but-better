"""Real-pair pipeline, tested on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from covariancelab.config import find_root, load_config
from covariancelab.phase2 import pairs as pr


@pytest.fixture
def cfg():
    return {**load_config(find_root() / "configs" / "phase2_pairs.yaml"), "window": 60, "formation_days": 120, "horizon": 21,
            "workers": 1, "analysis": {"bootstrap_draws": 200, "block_dates": 3}}


def returns(n=700, seed=0):
    rng = np.random.default_rng(seed)
    z, m = rng.standard_normal((n, 6)), rng.standard_normal((n, 1))
    x = 0.5 * m + z
    x[:, 1] = x[:, 0] + 0.2 * z[:, 1]                                          # A1, A2 nearly identical
    return pd.DataFrame(0.01 * x, index=pd.bdate_range("2012-01-02", periods=n), columns=["A1", "A2", "A3", "B1", "B2", "B3"])


SECT = {c: c[0] for c in ["A1", "A2", "A3", "B1", "B2", "B3"]}


def test_split_and_dividend_adjustment():
    d = pd.date_range("2020-01-01", periods=4)
    df = pd.DataFrame({"date": d, "ticker": "X", "close": [100, 50, 49, 49], "dividend": [0, 0, 1, 0], "split": [1, 2, 1, 1]})
    assert np.allclose(pr.total_return_index(df)["X"], 1.0)


def test_currency_conversion_never_fills_missing_rates():
    d = pd.date_range("2020-01-01", periods=3)
    px = pd.DataFrame({"X": [1.0, 2, 3], "Y": [1.0, 1, 1]}, index=d)
    out = pr.to_currency(px, {"X": "GBP", "Y": "USD"}, pd.DataFrame({"GBP": [1.5, 1.2]}, index=d[[0, 2]]), "USD")
    assert out.X.tolist()[::2] == pytest.approx([1.5, 3.6]) and np.isnan(out.X.iloc[1]) and (out.Y == 1).all()
    with pytest.raises(ValueError):
        pr.to_currency(px, {"X": "EUR"}, pd.DataFrame(index=d), "USD")


def test_missing_sessions_are_dropped_not_filled():
    px = pd.DataFrame({"X": [1, 2, np.nan, 4, 5, 6.0], "Y": [1.0] * 6}, index=pd.date_range("2020-01-01", periods=6))
    r, q = pr.aligned_returns(px)
    assert list(r.index.day) == [2, 5, 6] and r.X.iloc[1] == pytest.approx(np.log(5 / 4))
    assert q["incomplete_sessions"] == 1 and q["returns_dropped_next_to_gaps"] == 1


def test_asynchronous_closes_are_detected_and_reduced_by_aggregation():
    rng = np.random.default_rng(1)
    f = rng.standard_normal(20001)
    a = f[1:] + 0.05 * rng.standard_normal(20000)
    b = 0.5 * f[1:] + 0.5 * f[:-1] + 0.05 * rng.standard_normal(20000)          # b closes half a day earlier
    r = pd.DataFrame({"a": a, "b": b}, index=pd.date_range("1970-01-01", periods=20000))
    assert pr.asynchrony_ratio(r.a - r.b) > 3
    w = pr.aggregate_returns(r, 5)
    daily, weekly = np.var(r.a - r.b), np.var(w.a - w.b) / 5
    assert len(w) == 4000 and w.index[-1] == r.index[-1] and weekly < 0.35 * daily
    assert pr.asynchrony_ratio(rng.standard_normal(20000)) == pytest.approx(1, abs=0.05)


def test_selection_uses_training_data_only(cfg):
    r = returns()
    a = pr.schedule(r, cfg, "2012-06-01", "2014-06-30", SECT)
    assert a and all((j["a"], j["b"]) == ("A1", "A2") for j in a if j["slot"] == "A")
    first = a[0]["s"]
    r2 = r.copy()
    r2.iloc[first:] = np.random.default_rng(9).standard_normal(r2.iloc[first:].shape)
    b = pr.schedule(r2, cfg, "2012-06-01", "2014-06-30", SECT)
    y = a[0]["date"].year
    assert [j for j in a if j["date"].year == y] == [j for j in b if j["date"].year == y]
    assert all(r.index[j["s"] + cfg["horizon"] - 1] <= pd.Timestamp("2014-06-30") for j in a)


def test_estimates_do_not_depend_on_later_returns(cfg):
    r = returns()
    jobs = pr.schedule(r, cfg, "2013-01-02", "2013-06-30", SECT)[:2]
    r2 = r.copy()
    r2.iloc[jobs[0]["s"]:] *= 3.0
    a, b = pr.walk_forward(r, jobs[:1], cfg), pr.walk_forward(r2, jobs[:1], cfg)
    assert np.allclose(a.v, b.v) and not np.allclose(a.v_realised, b.v_realised)


def test_later_period_is_sealed_and_missing_categories_are_reported(cfg, tmp_path, monkeypatch):
    with pytest.raises(PermissionError):
        pr.run_pairs(cfg, "confirmation", {})
    with pytest.raises(PermissionError):
        pr.run_pairs(cfg, "confirmation_not_fresh", {})
    r = returns(500)
    long = np.exp(r[["A1", "A2"]].cumsum()).stack().reset_index()
    long.columns = ["date", "ticker", "close"]
    long.to_csv(tmp_path / "share_classes.csv", index=False)
    monkeypatch.setattr(pr, "Paths", lambda n: __import__("covariancelab.config", fromlist=["Paths"]).Paths(n, tmp_path))
    c = {**cfg, "periods": {"development": ["2012-06-01", "2013-12-31"]},
         "screen": {"start": "2012-06-01", "end": "2013-12-31", "k_days": 21, "max_variance_ratio": 2.0, "min_returns": 100},
         "categories": {"share_classes": {"source": str(tmp_path / "share_classes.csv"), "pairs": [["A1", "A2"]]},
                        "related_etfs": {"source": None, "pairs": []}}}
    m = pr.run_pairs(c, "development", {"ewma_lambda": 0.99, "strongest_direct": "direct_garch"})
    assert m["categories"]["related_etfs"]["status"] == pr.NOT_RUN and m["categories"]["share_classes"]["status"] == "run"
    s = pd.read_csv(tmp_path / "results/tables/phase2_pairs/development/share_classes_summary.csv")
    assert np.allclose(s[s.estimator.isin(["sample", "direct_sample"])].price_rmse_bp.diff().dropna(), 0)


def test_variance_ratio_screening_multi_block_async_and_index_rules(tmp_path, monkeypatch):
    """Test vr21 < 2 screen, multi-block bootstrap (6 & 12-15), untradable price-only index, and async dual listings."""
    rng = np.random.default_rng(42)
    n = 900
    dates = pd.bdate_range("2011-01-03", periods=n)
    # Pair 1 (RW1/RW2): random-walk spread (vr21 ~ 1 -> eligible)
    f = rng.normal(0, 0.01, n)
    rw1 = np.exp(np.cumsum(f + rng.normal(0, 0.002, n))) * 100
    rw2 = np.exp(np.cumsum(f + rng.normal(0, 0.002, n))) * 100
    # Pair 2 (MR1/MR2): mean-reverting spread noise (vr21 >> 2 -> model_does_not_apply)
    mr_base = np.cumsum(rng.normal(0, 0.01, n))
    mr1 = np.exp(mr_base + rng.normal(0, 0.003, n)) * 100
    mr2 = np.exp(mr_base + rng.normal(0, 0.003, n)) * 100
    # Background stock BG1
    bg1 = np.exp(np.cumsum(rng.normal(0, 0.012, n))) * 100
    # Async dual listing (AS1 closes 21:00, AS2 closes 16:30)
    as1 = np.exp(np.cumsum(f)) * 100
    as2 = np.exp(np.cumsum(0.5 * f + 0.5 * np.roll(f, 1))) * 100
    # Price-only index pair (ETF pays dividend, IDX does not; mean-reverting tracking noise -> vr21 >> 2)
    etf_div = np.zeros(n)
    etf_div[100::63] = 0.5
    etf_px = np.exp(mr_base + rng.normal(0, 0.0008, n)) * 100
    idx_px = np.exp(mr_base) * 100

    def write_cat(fname, series_map, utc_map=None, div_map=None):
        rows = []
        for t, px in series_map.items():
            rows.append(pd.DataFrame({
                "date": dates, "ticker": t, "close": px,
                "dividend": div_map.get(t, 0.0) if div_map else 0.0, "split": 1.0,
                "currency": "USD", "close_utc": (utc_map or {}).get(t, "21:00"),
            }))
        pd.concat(rows, ignore_index=True).to_csv(tmp_path / fname, index=False)

    write_cat("eq.csv", {"RW1": rw1, "RW2": rw2, "MR1": mr1, "MR2": mr2, "BG1": bg1})
    write_cat("idx.csv", {"ETF": etf_px, "IDX": idx_px, "BG1": bg1}, div_map={"ETF": etf_div})
    write_cat("dual.csv", {"AS1": as1, "AS2": as2, "RW1": rw1, "RW2": rw2}, utc_map={"AS1": "21:00", "AS2": "16:30"})

    monkeypatch.setattr(pr, "Paths", lambda n_: __import__("covariancelab.config", fromlist=["Paths"]).Paths(n_, tmp_path))
    cfg = {
        "name": "phase2_pairs", "window": 120, "formation_days": 120, "min_formation_rho": 0.6,
        "horizon": 21, "step": 21, "reestimate_every": 21, "workers": 1, "max_missing": 0.01,
        "screen": {"start": "2011-07-01", "end": "2013-12-31", "k_days": 21, "max_variance_ratio": 2.0,
                   "min_returns": 200, "high_rho_threshold": 0.90},
        "periods": {"development": ["2011-07-01", "2013-12-31"], "confirmation": ["2020-01-01", "2026-11-30"]},
        "analysis": {"bootstrap_draws": 100, "block_dates": [6, 12, 15]},
        "categories": {
            "equities": {"source": str(tmp_path / "eq.csv"), "sealed_source": str(tmp_path / "DOES_NOT_EXIST.csv"),
                         "tradable": True, "pairs": [{"a": "RW1", "b": "RW2"}, {"a": "MR1", "b": "MR2"}]},
            "etf_index": {"source": str(tmp_path / "idx.csv"), "tradable": False,
                          "pairs": [{"a": "ETF", "b": "IDX", "price_only": True}]},
            "dual_listings": {"source": str(tmp_path / "dual.csv"), "tradable": True,
                              "pairs": [{"a": "AS1", "b": "AS2"}]},
        },
    }
    sel = {"ewma_lambda": 0.99, "strongest_direct": "direct_garch"}
    m = pr.run_pairs(cfg, "development", sel)
    T = tmp_path / "results/tables/phase2_pairs/development"
    sc = pd.read_csv(T / "screening.csv").set_index("pair")
    assert sc.loc["RW1/RW2", "eligibility"] == "eligible" and sc.loc["RW1/RW2", "vr21_dev"] < 2.0
    assert sc.loc["MR1/MR2", "eligibility"] == "model_does_not_apply" and sc.loc["MR1/MR2", "vr21_dev"] >= 2.0
    assert sc.loc["AS1/AS2", "eligibility"] == "descriptive_asynchronous"
    assert sc.loc["ETF/IDX", "eligibility"] == "model_does_not_apply" and not sc.loc["ETF/IDX", "tradable"]
    # Multi-block bootstrap recorded all three block lengths
    comp = pd.read_csv(T / "eligible_all_comparisons.csv")
    assert set(comp["block_dates"].unique()) == {6, 12, 15}
    # Untradable index suppresses hedging
    idx_sum = pd.read_csv(T / "etf_index_summary.csv")
    assert idx_sum["hedge_rmse_bp"].isna().all()
    # Asynchronous dual listings produce 1, 5, 10, 21-day descriptive table and no model-based pricing summary
    adf = pd.read_csv(T / "dual_listings_asynchronous.csv")
    assert len(adf) == 1 and all(f"vr_{k}d" in adf.columns for k in (1, 5, 10, 21)) and adf["vr_21d"].iloc[0] > 2.0
    assert not (T / "dual_listings_summary.csv").exists()
    # Open period never attempted to read sealed_source (which doesn't exist)
    assert m["status"] == "NOT CONFIRMATORY"
    # Audit items M2 & M3: pair dispersion CSV written and block_compare p-values match percentile CIs
    assert (T / "eligible_all_pair_dispersion.csv").exists()
    assert {"p_two_sided", "p_a_better", "p_a_worse", "top5_date_share_a"}.issubset(comp.columns)
    for _, row in comp.dropna(subset=["pct_lo", "pct_hi", "p_two_sided"]).iterrows():
        excl = (row["pct_lo"] > 0.0) or (row["pct_hi"] < 0.0)
        # B=100 has step 2/101 ~ 0.02; verify directional consistency
        if row["p_two_sided"] <= 0.03:
            assert excl
        if row["p_two_sided"] >= 0.08:
            assert not excl


