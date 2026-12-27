"""Load every dashboard page headlessly and fail on any exception."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["Overview", "Derivative Explorer", "Covariance Laboratory", "Kalman Filter Laboratory", "Model Comparison",
         "Hedging Laboratory", "Research Methodology", "Limitations"]


@pytest.mark.parametrize("page", PAGES)
def test_page_loads(page):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title


@pytest.mark.parametrize("contract", ["Single-stock call", "Spread option", "Basket call", "Worst-of call"])
def test_explorer_contracts(contract):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="page").set_value("Derivative Explorer").run()
    at.sidebar.selectbox[0].set_value(contract).run()
    assert not at.exception, [e.value for e in at.exception]
    assert float(at.metric[0].value) > 0


def test_illustrative_pages_are_labelled():
    for page in ("Derivative Explorer", "Covariance Laboratory", "Kalman Filter Laboratory"):
        at = AppTest.from_file(APP, default_timeout=120).run()
        at.radio(key="page").set_value(page).run()
        assert any("not a research result" in c.value for c in at.caption)


def test_streamlit_config_parses():
    """AppTest does not read this file, so a broken one (for example with a byte-order mark) would go unnoticed."""
    import tomllib
    from covariancelab.config import find_root
    assert "theme" in tomllib.loads((find_root() / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
