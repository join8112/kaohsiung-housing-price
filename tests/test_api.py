"""Tests for the FastAPI valuation service (api/main.py)."""
import json
import math

import pytest
from fastapi.testclient import TestClient

from api.main import HouseRequest, app, predictor

client = TestClient(app)

CONDO = {
    "district": "鳳山區", "btype": "大樓", "area_ping": 35, "age_years": 10,
    "total_floors": 15, "floor": 7, "rooms": 3, "halls": 2, "baths": 2,
    "road": "中山東路", "parking": "separate",
}
HOUSE = {
    "district": "鳳山區", "btype": "透天厝", "area_ping": 50, "age_years": 25,
    "total_floors": 4, "rooms": 4, "halls": 2, "baths": 3,
}


def post(body, **params):
    return client.post("/predict", json=body, params=params)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info_reports_test_metrics():
    info = client.get("/model/info").json()
    assert info["test_metrics"]["MdAPE_%"] > 0
    assert "road_te" in info["features"]


def test_districts_and_roads():
    d = client.get("/districts").json()
    assert "鳳山區" in d["districts"] and "透天厝" in d["building_types"]
    roads = client.get("/districts/鳳山區/roads").json()["roads"]
    assert "中山東路" in roads
    assert client.get("/districts/台北區/roads").status_code == 404


def test_predict_condo_is_in_plausible_range():
    r = post(CONDO)
    assert r.status_code == 200, r.text
    p = r.json()
    # Kaohsiung unit prices are mostly 15-45 (10k NTD / ping)
    assert 10 < p["unit_price_10k_per_ping"] < 80
    assert math.isclose(p["total_price_10k"], p["unit_price_10k_per_ping"] * 35, rel_tol=1e-3)
    iv = p["interval_80"]
    assert iv["unit_low"] < p["unit_price_10k_per_ping"] < iv["unit_high"]
    assert p["road_used"] == "中山東路"
    assert len(p["top_factors"]) == 8


@pytest.mark.parametrize("body", [CONDO, HOUSE])
def test_interval_uses_residual_quantiles_of_the_building_type(body):
    p = post(body).json()
    q10, q90 = predictor.meta["interval_log_resid_by_btype"][body["btype"]]
    unit = p["unit_price_10k_per_ping"]
    assert math.isclose(p["interval_80"]["unit_low"], unit * math.exp(q10), rel_tol=1e-3)
    assert math.isclose(p["interval_80"]["unit_high"], unit * math.exp(q90), rel_tol=1e-3)


def test_every_building_type_has_its_own_interval():
    by_type = predictor.meta["interval_log_resid_by_btype"]
    assert set(by_type) == set(predictor.building_types)
    width = {k: q90 - q10 for k, (q10, q90) in by_type.items()}
    assert width["透天厝"] > width["大樓"]  # houses are harder to value than flats


@pytest.mark.parametrize("parking, included", [("none", False), ("separate", False), ("included", True)])
def test_response_says_whether_the_price_includes_parking(parking, included):
    assert post({**CONDO, "parking": parking}).json()["price_includes_parking"] is included


def test_warns_when_district_has_no_deals_of_the_building_type():
    assert post(CONDO).json()["data_warning"] is None
    flat = {"district": "甲仙區", "btype": "公寓", "area_ping": 30, "age_years": 30, "total_floors": 5, "floor": 3}
    assert "沒有任何成交" in post(flat).json()["data_warning"]


@pytest.mark.parametrize("change, message", [
    ({"btype": "公寓", "total_floors": 30}, "總樓層 30 層"),
    ({"btype": "透天厝", "total_floors": 40, "floor": None}, "總樓層 40 層"),
    ({"btype": "大樓", "total_floors": 3, "floor": 2}, "總樓層 3 層"),
    ({"btype": "公寓", "total_floors": 5, "floor": 3, "area_ping": 190}, "建坪 190 坪"),
])
def test_warns_about_homes_unlike_the_training_data(change, message):
    assert post(CONDO).json()["input_warning"] is None
    assert post(HOUSE).json()["input_warning"] is None
    assert message in post({**CONDO, **change}).json()["input_warning"]


def test_default_land_area_scales_with_floor_area():
    small, large = (post({**CONDO, "area_ping": a}).json() for a in (35, 100))
    ratio = large["land_area_ping_default"] / small["land_area_ping_default"]
    assert 2.4 < ratio < 3.3                       # flats: close to 100 / 35
    given = post({**CONDO, "area_ping": 100, "land_area_ping": large["land_area_ping_default"]}).json()
    assert math.isclose(given["unit_price_10k_per_ping"], large["unit_price_10k_per_ping"], rel_tol=2e-3)


def test_default_land_area_when_the_district_has_no_such_homes():
    flat = {"district": "甲仙區", "btype": "公寓", "area_ping": 30, "age_years": 30, "total_floors": 5, "floor": 3}
    citywide, typical_area = predictor.meta["land_default_by_btype"]["公寓"]
    assert 0.5 * citywide < post(flat).json()["land_area_ping_default"] < 2 * citywide
    assert 10 < typical_area < 60


def test_home_without_rooms_is_not_assumed_to_be_partitioned():
    row = lambda rooms: predictor.build_row(HouseRequest(**{**CONDO, "rooms": rooms}).to_input())[0]  # noqa: E731
    assert row(3)["partition"] == 1 and row(0)["partition"] == 0


def test_top_factors_multiply_to_the_prediction():
    """All factors, trade time included, take the baseline to the predicted unit price."""
    house = HouseRequest(**CONDO).to_input()
    p = predictor.predict([house], top_k=len(predictor.features))[0]
    assert "t" in [f["feature"] for f in p["top_factors"]]
    product = p["baseline_unit_price"] * math.prod(1 + f["effect_pct"] / 100 for f in p["top_factors"])
    assert math.isclose(product, p["unit_price_10k_per_ping"], rel_tol=2e-3)


def test_house_without_floor():
    r = post(HOUSE)
    assert r.status_code == 200, r.text
    assert r.json()["road_used"] is None  # no road given -> district average


def test_unknown_road_falls_back_with_warning():
    p = post({**CONDO, "road": "不存在路"}).json()
    assert p["road_used"] is None and "不存在路" in p["road_warning"]
    no_road = post({k: v for k, v in CONDO.items() if k != "road"}).json()
    assert p["unit_price_10k_per_ping"] == no_road["unit_price_10k_per_ping"]


def test_newer_home_is_worth_more():
    new = post({**CONDO, "age_years": 2}).json()["unit_price_10k_per_ping"]
    old = post({**CONDO, "age_years": 40}).json()["unit_price_10k_per_ping"]
    assert new > old


def test_explain_false_omits_factors():
    p = post(CONDO, explain=False).json()
    assert p["top_factors"] is None


@pytest.mark.parametrize("bad", [
    {"district": "台北區"},
    {"btype": "別墅"},
    {"area_ping": -5},
    {"floor": None},
    {"floor": 20},             # above total_floors
    {"parking": "maybe"},
])
def test_invalid_input_returns_422(bad):
    assert post({**CONDO, **bad}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["area_ping", "age_years", "land_area_ping"])
def test_non_finite_numbers_return_422(field, value):
    body = json.dumps({**CONDO, field: "@"}).replace('"@"', value)
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"][-1] == field


def test_batch_matches_single():
    r = client.post("/predict/batch", json={"houses": [CONDO, HOUSE]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["unit_price_10k_per_ping"] == post(CONDO).json()["unit_price_10k_per_ping"]


def test_batch_limit():
    assert client.post("/predict/batch", json={"houses": []}).status_code == 422
    assert client.post("/predict/batch", json={"houses": [CONDO] * 101}).status_code == 422
