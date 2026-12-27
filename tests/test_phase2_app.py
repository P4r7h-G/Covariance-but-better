"""The Phase II dashboard page loads and labels unconfirmed results."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_phase2_page_loads_and_is_labelled():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    at.radio(key="page").set_value("Phase II: Correlated Pairs").run()
    assert not at.exception, [e.value for e in at.exception]
    confirmed = (ROOT / "results/tables/phase2_research/confirmation/pricing_cells.parquet").exists()
    if not confirmed:
        assert any("NOT confirmatory" in w.value or "No Phase II results" in w.value for w in at.warning)
    else:
        assert any("Confirmation data." in s.value for s in at.success)
        assert not any("NOT confirmatory" in w.value for w in at.warning)
