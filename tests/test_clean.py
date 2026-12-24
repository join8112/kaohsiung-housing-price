import math

import pandas as pd

from khp.clean import (chinese_to_int, clean_sales, extract_road, parse_floor, parse_roc_date,
                       parse_total_floors, parse_trade_counts, short_building_type)


def test_parse_roc_date():
    assert parse_roc_date("1130921") == pd.Timestamp("2024-09-21")
    assert parse_roc_date("0990105") == pd.Timestamp("2010-01-05")
    assert parse_roc_date("990105") == pd.Timestamp("2010-01-05")
    assert parse_roc_date("1050800") == pd.Timestamp("2016-08-01")  # day 00
    assert pd.isna(parse_roc_date(""))
    assert pd.isna(parse_roc_date("11313"))


def test_chinese_to_int():
    assert chinese_to_int("五") == 5
    assert chinese_to_int("十") == 10
    assert chinese_to_int("十二") == 12
    assert chinese_to_int("二十") == 20
    assert chinese_to_int("三十八") == 38
    assert chinese_to_int("一百零一") == 101
    assert chinese_to_int("12") == 12


def test_parse_floor():
    assert parse_floor("五層") == (5.0, 1, False)
    assert parse_floor("十二層，十三層") == (12.0, 2, False)
    assert parse_floor("地下一層，一層") == (1.0, 2, False)
    f, n, whole = parse_floor("全")
    assert math.isnan(f) and n == 0 and whole
    assert math.isnan(parse_floor("見其他登記事項")[0])


def test_parse_total_floors():
    assert parse_total_floors("十五層") == 15.0
    assert math.isnan(parse_total_floors(""))


def test_parse_trade_counts():
    assert parse_trade_counts("土地2建物1車位1") == (2.0, 1.0, 1.0)


def test_extract_road():
    assert extract_road("高雄市三民區建工路６０１巷１～３０號") == "建工路"
    assert extract_road("高雄市前鎮區中山二路１號") == "中山二路"
    assert extract_road("高雄市鳳山區光遠路一段２號") == "光遠路一段"
    assert extract_road("高雄市苓雅區四維三路") == "四維三路"
    assert extract_road("高雄市仁武區仁武里仁雄路１號") == "仁雄路"
    assert extract_road("高雄市鳳山區文英里１２鄰光遠路２號") == "光遠路"
    assert extract_road("高雄市大寮區大里路１號") == "大里路"
    assert extract_road("高雄市楠梓區德民段１２３地號") is None
    assert extract_road("高雄市鼓山區鐵路街２５巷１０號") == "鐵路街"
    assert extract_road("高雄市阿蓮區中路街４５號") == "中路街"
    assert extract_road("高雄市杉林區清水路路東巷１號") == "清水路"
    assert extract_road("高雄市三民區高雄市三民區大連街３８５號") == "大連街"


def test_short_building_type():
    assert short_building_type("住宅大樓(11層含以上有電梯)") == "大樓"
    assert short_building_type("套房(1房1廳1衛)") == "套房"
    assert short_building_type("店面(店鋪)") is None


def _raw_row(serial: str, trade_date: str, note: str = "", **changes) -> dict:
    row = {
        "serial": serial, "district": "鳳山區", "target": "房地(土地+建物)", "address": "高雄市鳳山區光遠路１號",
        "land_area_m2": "20", "urban_zone": "住", "trade_date_roc": trade_date, "trade_counts": "土地1建物1車位0",
        "floor_text": "五層", "total_floors_text": "十五層", "building_type_raw": "住宅大樓(11層含以上有電梯)",
        "main_use": "住家用", "completion_roc": "1000101", "building_area_m2": "100", "rooms": "3", "halls": "2",
        "baths": "2", "partition": "有", "management": "有", "total_price": "9000000", "parking_type": "",
        "parking_area_m2": "0", "parking_price": "0", "note": note, "elevator": "有", "source_file": "115S3.zip",
    }
    return {**row, **changes}


def test_clean_sales_drops_the_newest_quarter_and_flags_presale_contracts():
    raw = pd.DataFrame([
        _raw_row("a", "1130315", "預售屋、或土地及建物分件登記案件；"),
        _raw_row("b", "1150630"),
        _raw_row("c", "1150701"),   # first day of the newest quarter
        _raw_row("d", "1150922"),   # a lone deal in the newest month
    ])
    clean, log = clean_sales(raw)
    assert clean["serial"].tolist() == ["a", "b"]
    assert clean["presale_contract"].tolist() == [1, 0]
    step = log[log["step"].str.startswith("drop the newest quarter")]
    assert step["removed"].item() == 2


def test_one_mistyped_date_does_not_hide_the_open_quarter():
    """113S1 has a deal dated 2024-12-13: the open quarter is still 2024Q1, not 2024Q4."""
    files = {"source_file": "113S1.zip"}
    raw = pd.DataFrame([_raw_row(f"old{i}", "1121115", **files) for i in range(300)]
                       + [_raw_row(f"open{i}", "1130115", **files) for i in range(40)]
                       + [_raw_row("typo", "1131213", **files)])
    clean, log = clean_sales(raw)
    assert clean["ym"].unique().tolist() == ["2023-11"]
    removed = log.set_index("step")["removed"]
    assert removed.filter(like="typing errors").item() == 1
    assert removed.filter(like="newest quarter").item() == 40


def _clean_one(**changes) -> pd.Series:
    raw = pd.DataFrame([_raw_row("x", "1150315", **changes), _raw_row("normal", "1150315"),
                        _raw_row("open", "1150801")])
    clean, _ = clean_sales(raw)
    return clean.set_index("serial").loc["x"] if "x" in set(clean["serial"]) else None


def test_parking_is_only_removed_when_its_price_and_area_are_known():
    ping = 1 / 3.30579
    parking = {"parking_type": "坡道平面", "trade_counts": "土地1建物1車位1"}
    both = _clean_one(**parking, parking_price="1000000", parking_area_m2="30")
    assert math.isclose(both["unit_price"], 800 / (70 * ping))
    assert (both["parking_unpriced"], both["parking_in_area"]) == (0, 0)
    # price but no area: subtracting the price alone would understate the unit price
    price_only = _clean_one(**parking, parking_price="1000000", parking_area_m2="0")
    assert math.isclose(price_only["unit_price"], 900 / (100 * ping))
    assert (price_only["parking_unpriced"], price_only["parking_in_area"]) == (1, 1)
    area_only = _clean_one(**parking, parking_price="0", parking_area_m2="30")
    assert math.isclose(area_only["unit_price"], 900 / (70 * ping))
    assert (area_only["parking_unpriced"], area_only["parking_in_area"]) == (1, 0)
    none = _clean_one()
    assert (none["has_parking"], none["parking_unpriced"], none["parking_in_area"]) == (0, 0, 0)


def test_non_comparable_deals_are_dropped():
    assert _clean_one() is not None
    assert _clean_one(land_area_m2="0") is None                  # building only, on leased land
    assert _clean_one(note="受民情風俗因素影響；") is None
    assert _clean_one(note="非自然因素死亡") is None
    assert _clean_one(note="其他增建；") is not None               # additions are ordinary deals


def test_presale_contract_signed_long_before_completion_counts_as_new():
    late = {"completion_roc": "1190101"}                         # almost four years after the sale
    assert _clean_one(note="預售屋、或土地及建物分件登記案件；", **late)["age_years"] == 0
    assert math.isnan(_clean_one(**late)["age_years"])           # otherwise the date is an error


def test_price_outliers_can_be_kept_and_marked():
    rng = range(60)
    raw = pd.DataFrame([_raw_row(f"n{i}", "1150315", total_price=str(9_000_000 + 50_000 * i)) for i in rng]
                       + [_raw_row("cheap", "1150315", total_price="900000"), _raw_row("open", "1150801")])
    assert "cheap" not in set(clean_sales(raw)[0]["serial"])
    marked = clean_sales(raw, keep_outliers=True)[0].set_index("serial")["price_outlier"]
    assert marked["cheap"] == 1 and marked.sum() == 1
