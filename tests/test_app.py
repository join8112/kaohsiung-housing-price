"""Smoke test: the Streamlit app starts and values a home for each building type."""
import re
from pathlib import Path

import pyarrow as pa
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


def test_the_chosen_floor_survives_switching_the_building_type():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    btype = lambda: next(s for s in at.selectbox if s.label == "建物型態")  # noqa: E731
    _number(at, "所在樓層").set_value(12).run()
    for other in ("透天厝", "公寓"):                # no floor input / at most 5 floors by default
        btype().select(other).run()
        btype().select("大樓").run()
        assert not at.exception
        assert _number(at, "所在樓層").value == 12, other


def test_land_area_is_estimated_until_the_user_enters_one():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    estimate = lambda: next(float(re.search(r"估算為 ([\d.]+) 坪", c.value)[1])  # noqa: E731
                            for c in at.caption if "自動估算" in c.value)
    small = estimate()
    _number(at, "建坪（不含車位）").set_value(100.0).run()
    assert estimate() > 2 * small
    _number(at, "土地持分（坪）").set_value(20.0).run()
    _number(at, "建坪（不含車位）").set_value(90.0).run()
    assert not at.exception
    assert _number(at, "土地持分（坪）").value == 20.0      # a value the user typed is kept
    assert not any("自動估算為" in c.value for c in at.caption)


def test_warns_about_an_unusual_home():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.warning
    _number(at, "總樓層").set_value(3).run()
    assert "總樓層 3 層" in at.warning[0].value


def test_total_price_label_says_whether_parking_is_included():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert "不含車位" in at.metric[1].label
    at.radio[0].set_value("有，含在總價內").run()
    assert not at.exception
    assert "不含" not in at.metric[1].label and "含車位" in at.metric[1].label


def _factor_labels(at) -> list[str]:
    """Bar labels of the price-factor chart (the first chart in the app)."""
    chart = (at.get("vega_lite_chart") or at.get("arrow_vega_lite_chart"))[0]
    bars = next(t for t in (pa.ipc.open_stream(d.data.data).read_all() for d in chart.proto.datasets)
                if "因素" in t.column_names)
    return bars.column("因素").to_pylist()


def test_road_deal_count_is_not_shown_as_zero_when_no_road_is_chosen():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert "路段成交量（未指定路段）" in _factor_labels(at)
    road = next(s for s in at.selectbox if s.label == "路名")
    road.select("中山東路").run()
    assert not at.exception
    count = next(label for label in _factor_labels(at) if label.startswith("路段成交量"))
    assert re.fullmatch(r"路段成交量（[1-9]\d* 筆）", count)
