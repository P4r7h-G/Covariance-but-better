import json

import numpy as np
import pandas as pd
import pytest

from covariancelab.config import Paths
from covariancelab.data import historical as hist
from covariancelab.data.market_adapter import OptionMarketAdapter, implied_average_correlation, validate_quotes
from covariancelab.data.sample import load_sample
from covariancelab.evaluation.inference import (block_bootstrap_indices, block_log_ratio, expected_shortfall, holm,
                                                pooled_log_rmse_ratio)
from covariancelab.experiments import pipeline
from covariancelab.experiments.replicate import Cell, run_replicate


def prices(n=300):
    r = np.random.default_rng(0).normal(0, 0.01, (n, 3))
    return pd.DataFrame(100 * np.exp(r.cumsum(0)), index=pd.bdate_range("2020-01-01", periods=n), columns=list("ABC"))


def test_cleaning_reports_problems_and_never_fills():
    p = prices()
    p.iloc[10, 0] = np.nan
    p["D"] = np.nan
    p = pd.concat([p, p.iloc[[50]]])
    out, rep = hist.clean_prices(p)
    assert rep["dropped_tickers"] == {"D": 1.0}
    assert rep["duplicate_dates_removed"] == 1 and rep["incomplete_dates_removed"] == 1
    assert p.index[10] not in out.index and not out.isna().any().any()
    assert out.index.is_monotonic_increasing


def test_cleaning_flags_large_moves():
    p = prices()
    p.iloc[100:, 1] *= 0.5
    assert any(k.startswith("B ") for k in hist.clean_prices(p)[1]["moves_over_35pct"])


def test_no_download_without_cache_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("COVARIANCELAB_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no cached prices"):
        hist.load_prices({"universe": {"x": ["A"]}, "start": "2020-01-01", "end": "2021-01-01"}, download=False)


def test_empty_download_raises_connection_error(tmp_path, monkeypatch):
    yf = pytest.importorskip("yfinance")
    monkeypatch.setenv("COVARIANCELAB_ROOT", str(tmp_path))
    monkeypatch.setattr(yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ConnectionError, match="sample"):
        hist.download_prices(["A"], "2020-01-01", "2021-01-01")


def test_bundled_sample_is_labelled_synthetic():
    px, meta = load_sample()
    assert meta["synthetic"] is True and px.shape[1] == meta["assets"] and not px.isna().any().any()


def test_option_quotes_need_timestamps_and_are_never_invented():
    q = pd.DataFrame({"timestamp": ["2026-01-02 10:00"] * 3, "underlying": "X", "expiry": "2026-02-01",
                      "strike": [100, 101, 102], "option_type": "C", "bid": [1.0, 2.0, np.nan], "ask": [1.2, 1.5, 1.0]})
    out, rep = validate_quotes(q)
    assert len(out) == 1 and rep.dropped_crossed == 1 and rep.dropped_missing == 1
    with pytest.raises(ValueError):
        validate_quotes(q.drop(columns="timestamp"))
    with pytest.raises(TypeError):
        OptionMarketAdapter()


def test_implied_correlation_round_trip():
    w, s, rho = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.4]), 0.35
    x = w * s
    v = (1 - rho) * np.sum(x**2) + rho * x.sum() ** 2
    assert implied_average_correlation(np.sqrt(v), w, s) == pytest.approx(rho)


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(1).uniform(0, 0.2, 9)
    np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])


def test_expected_shortfall():
    assert expected_shortfall(np.arange(-10, 10), 0.9) == pytest.approx(9.5)


def test_bootstrap_size_and_power():
    rng = np.random.default_rng(0)
    rej, cover = [], []
    for s in range(200):
        a, b = rng.chisquare(1, (2, 100, 2))
        r = pooled_log_rmse_ratio([a], [b], draws=300, seed=s)
        rej.append(r["p_improve"] < 0.05)
        cover.append(r["pct_lo"] <= 0 <= r["pct_hi"])
    assert np.mean(rej) < 0.10 and np.mean(cover) > 0.89
    b = rng.chisquare(1, (400, 2))
    r = pooled_log_rmse_ratio([0.7 * b], [b], draws=300)
    assert r["pct"] == pytest.approx(np.sqrt(0.7) - 1) and r["p_improve"] < 0.01 and r["p_practical"] < 0.01
    same = pooled_log_rmse_ratio([b], [b * 1.001], draws=300)
    assert same["p_equivalence"] < 0.01


def test_block_bootstrap_keeps_blocks():
    ix = block_bootstrap_indices(50, 6, 10, np.random.default_rng(0))
    assert ix.shape == (10, 50) and np.all((np.diff(ix[:, :6], axis=1) % 50) == 1)
    e = np.random.default_rng(1).normal(size=(80, 3)) ** 2
    assert block_log_ratio(e, e, 6, draws=100)["pct"] == 0


def test_replicate_is_reproducible_and_split_dependent():
    c = Cell("t", "factor", 10, 60, 21, 1.0, True)
    run = lambda split: run_replicate(c, split, 0, 1, ["sample", "ds_price"], ["sample"], {}, 256, 512)
    a, b, d = run("train"), run("train"), run("test")
    for k in a:
        pd.testing.assert_frame_equal(pd.DataFrame(a[k]), pd.DataFrame(b[k]))
    assert a["pricing"][0]["err"] != d["pricing"][0]["err"]


def test_protocol_is_sealed(tmp_path):
    P = Paths("t", tmp_path).make()
    cfg = {"name": "t", "analysis": {"margin": 0.05, "bootstrap_draws": 10}, "replications": {}, "master_seed": 1}
    sel = {"options": {}, "strongest_conventional": "nls", "derivative_specific": "ds_price",
           "best_individual_component": "abl_010"}
    h = pipeline.freeze_protocol(cfg, P, sel)
    assert pipeline.freeze_protocol(cfg, P, {**sel, "derivative_specific": "ds_book"}) == h      # never overwritten
    f = P.meta / "protocol.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "practical_threshold": 0.0}))
    with pytest.raises(RuntimeError, match="changed"):
        pipeline.verify_protocol(P)


def test_protocol_cannot_be_written_after_test_results(tmp_path):
    P = Paths("t", tmp_path).make()
    (P.raw / "test").mkdir()
    (P.raw / "test" / "x.parquet").touch()
    with pytest.raises(RuntimeError, match="refusing"):
        pipeline.freeze_protocol({"name": "t"}, P, {})


@pytest.mark.parametrize("argv", [["price"], ["price", "--kind", "spread", "--strike", "5"]])
def test_cli_price(argv, capsys):
    from covariancelab.cli import main
    assert main(argv) == 0 and "price" in capsys.readouterr().out
