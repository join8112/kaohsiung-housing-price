"""Smoke test: the Streamlit app starts and values a home for each building type."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_values_every_building_type():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    btype = next(s for s in at.selectbox if s.label == "建物型態")
    for option in btype.options:
        next(s for s in at.selectbox if s.label == "建物型態").select(option).run()
        assert not at.exception, option
        unit = float(at.metric[0].value.replace(",", ""))
        assert 5 < unit < 150, (option, unit)
