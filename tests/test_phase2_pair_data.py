"""Offline tests for scripts/phase2_download_prices.py. All prices here are synthetic; nothing is downloaded."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("phase2_download_prices", ROOT / "scripts" / "phase2_download_prices.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
CFG = yaml.safe_load(m.CONFIG.read_text(encoding="utf-8"))
Q = CFG["quality"]


def series(start="2018-01-01", n=300, seed=0, dividend_at=None, dividend=0.0):
    """Vendor-style series: the adjusted close reduces earlier prices by each dividend."""
    ix = pd.bdate_range(start, periods=n)
    c = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n))), index=ix)
    div = pd.Series(0.0, index=ix)
    if dividend_at is not None:
        div.iloc[dividend_at] = dividend
    f = (1 - div / c.shift()).fillna(1.0)
    adj = c * f[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return pd.DataFrame({"close": c, "adj_close": adj, "dividend": div, "split": 0.0, "volume": 1000.0})


def test_universe_is_well_formed_and_avoids_version_1_tickers():
    old = yaml.safe_load((ROOT / "configs" / "historical.yaml").read_text())["universe"]
    assert not set(m.universe(CFG)) & {t for s in old.values() for t in s}
    for c in CFG["categories"].values():
        for p in c["pairs"]:
            assert p["a"] != p["b"] and p["why"] and p["expect"] in ("near_duplicate", "high", "moderate")
    p = CFG["periods"]
    assert p["development"][1] < p["validation"][0] and p["validation"][1] < p["confirmation"][0]
    assert CFG["sealed_from"] == p["confirmation"][0]


def test_split_keeps_sealed_rows_out_of_the_open_file(tmp_path):
    d = series("2019-06-03", 300)
    m.split_and_save(d, "^X=Y", "2020-01-01", tmp_path)
    a, b = (pd.read_parquet(tmp_path / k / "IDX_X_Y.parquet") for k in ("open", "sealed"))
    assert a.index.max() < pd.Timestamp("2020-01-01") <= b.index.min()
    assert len(a) + len(b) == len(d)


def test_clean_series_with_a_dividend_has_no_problems():
    c = m.check(series(dividend_at=100, dividend=1.0), "AAA", Q, pd.bdate_range("2018-01-01", periods=300))
    assert c["problems"] == "" and c["usable"] and c["dividends"] == 1


def test_missing_sessions_are_reported_and_not_filled():
    d = series()
    full = d.index
    d = d.drop(full[50:60])
    c = m.check(d, "AAA", Q, full)
    assert c["missing_share"] == pytest.approx(10 / 300) and not c["usable"]
    assert len(m.export({"AAA": d}, ["AAA"], {}, CFG["exchanges"])) == 290


def test_stale_duplicate_and_reversing_prices_are_flagged():
    d = series()
    d.iloc[100:160, 0] = d.iloc[100, 0]
    assert "stale prices" in m.check(d, "AAA", Q)["problems"]
    d = series()
    assert "duplicates" in m.check(pd.concat([d, d.iloc[[5]]]).sort_index(), "AAA", Q)["problems"]
    d.iloc[100, 0] *= 0.7
    assert "suspected bad prints" in m.check(d, "AAA", Q)["problems"]


def test_dividend_booked_in_the_wrong_unit_is_flagged():
    d = series(dividend_at=100, dividend=1.0)
    d["dividend"] *= 100                                   # pence listed, pounds used in the adjusted close
    assert "dividend or split mismatch" in m.check(d, "AAA.L", Q)["problems"]


def test_split_that_never_reached_the_price_is_flagged():
    d = series()
    d.iloc[:100, :2] /= 1.339
    d.iloc[100, 3] = 1.339
    assert m.check(d, "AAA", Q)["split_not_in_price"] == str(d.index[100].date())


def test_repairs_remove_the_false_split_without_touching_other_returns():
    day, k, _ = m.UNDO_SPLIT["BF-A"]
    true = series("2017-06-01")
    bad = true.copy()
    bad.loc[bad.index < day, ["close", "adj_close"]] /= k
    np.testing.assert_allclose(m.repair(bad, "BF-A")["close"], true["close"])


def test_reused_symbols_are_never_exported():
    d = series()
    out = m.export({"PARA": d, "AAA": d}, ["PARA", "AAA"], {}, CFG["exchanges"])
    assert set(out["ticker"]) == {"AAA"}
    assert not m.check(d, "PARA", Q)["usable"]


def test_export_converts_pence_and_never_reapplies_splits(tmp_path):
    from covariancelab.phase2.pairs import read_long_csv, total_return_index
    d = series(dividend_at=100, dividend=2.0)
    d.iloc[150, 3] = 2.0                                   # vendor closes already include this split
    e = m.export({"AAA.L": d}, ["AAA.L"], {"AAA.L": "GBp"}, CFG["exchanges"])
    assert set(e["currency"]) == {"GBP"} and set(e["split"]) == {1.0} and set(e["close_utc"]) == {"16:30"}
    e.to_csv(tmp_path / "x.csv", index=False)
    tr = np.log(total_return_index(read_long_csv(tmp_path / "x.csv"))["AAA.L"]).diff().dropna()
    want = np.log((d["close"] + d["dividend"]) / d["close"].shift()).dropna()
    np.testing.assert_allclose(tr, want, atol=1e-12)


def test_exchange_rates_use_the_row_that_matches_the_local_close():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.bdate_range("2018-01-01", periods=3))
    t = m.fx_table({"CAD": s, "JPY": s})
    assert t["CAD"].iloc[:2].tolist() == [2.0, 3.0] and np.isnan(t["CAD"].iloc[2])
    assert t["JPY"].tolist() == [1.0, 2.0, 3.0]


def test_download_needs_consent(capsys):
    assert m.main([]) == 2
    assert "accept-yahoo-terms" in capsys.readouterr().err


def test_modified_download_is_detected(tmp_path):
    h = m.split_and_save(series(), "AAA", "2020-01-01", tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"tickers": {"AAA": {"currency": "USD", "files": h}}}))
    series(seed=1).to_parquet(tmp_path / "open" / "AAA.parquet")
    with pytest.raises(ValueError, match="differs from the manifest"):
        m.run_checks(CFG, tmp_path)


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs the git checkout")
def test_raw_prices_and_notes_are_ignored_by_git():
    for p in ("data/raw/phase2/open/SPY.parquet", "data/raw/phase2/export/sealed/dual_listings.csv", "data/external/notes/digest.md"):
        assert subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode == 0
    assert not subprocess.run(["git", "ls-files", "data/raw", "data/external"], cwd=ROOT, capture_output=True, text=True).stdout


def test_release_zip_leaves_out_raw_prices_and_notes():
    from covariancelab.experiments.release import members
    assert not [p for p in members(ROOT) if {"raw", "external"} & set(p.relative_to(ROOT).parts)]
