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


def _number(at, label):
    return next(n for n in at.number_input if n.label == label)


def test_changing_total_floors_keeps_the_chosen_floor():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    _number(at, "所在樓層").set_value(12).run()
    _number(at, "總樓層").set_value(20).run()
    assert _number(at, "所在樓層").value == 12
    _number(at, "總樓層").set_value(9).run()       # cannot be above the top floor
    assert not at.exception
    assert _number(at, "所在樓層").value == 9


def test_total_price_label_says_whether_parking_is_included():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert "不含車位" in at.metric[1].label
    at.radio[0].set_value("有，含在總價內").run()
    assert not at.exception
    assert "不含" not in at.metric[1].label and "含車位" in at.metric[1].label
