import numpy as np
import pandas as pd
import patsy

from khp.features import FLOOR_REF, add_basic_features
from khp.modeling import HEDONIC_RHS, as_entered_by_a_visitor, interval_table, land_elasticity


def _homes(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    btype = rng.choice(["大樓", "華廈", "公寓", "透天厝"], n)
    house = btype == "透天厝"
    return pd.DataFrame({
        "district": rng.choice(["鳳山區", "左營區", "三民區"], n), "btype": btype,
        "area_ex_park_ping": rng.uniform(10, 60, n), "land_area_ping": rng.uniform(1, 30, n),
        "age_years": rng.uniform(0, 45, n), "floor": np.where(house, np.nan, rng.integers(1, 25, n)),
        "whole_building": house.astype(int), "rooms": rng.integers(0, 6, n), "halls": rng.integers(0, 3, n),
        "baths": rng.integers(1, 4, n), "elevator": rng.integers(0, 2, n), "management": rng.integers(0, 2, n),
        "partition": 1, "has_parking": rng.integers(0, 2, n), "parking_unpriced": rng.integers(0, 2, n),
        "parking_in_area": rng.integers(0, 2, n),
        "has_addition": rng.integers(0, 2, n),
    })


def test_hedonic_design_matrix_has_full_rank():
    """透天厝 used to be both a building type and a floor category, which split its effect in half."""
    X = patsy.dmatrix(HEDONIC_RHS, add_basic_features(_homes()), return_type="dataframe")
    assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1]


def test_townhouses_have_no_floor_effect_of_their_own():
    df = add_basic_features(_homes())
    assert set(df.loc[df["btype"] == "透天厝", "floor_cat"]) == {FLOOR_REF}


def test_segments():
    df = _homes(4).assign(btype="大樓", rooms=[0, 0, 2, 3], area_ex_park_ping=[12.0, 60.0, 25.0, 35.0])
    assert add_basic_features(df)["segment"].tolist() == ["small", "other", "small", "family"]


def test_interval_table_is_calibrated_per_building_type():
    rng = np.random.default_rng(0)
    btype = np.repeat(["大樓", "透天厝"], [30000, 10000])
    sd = np.where(btype == "大樓", 0.1, 0.3)
    test = pd.DataFrame({
        "btype": btype, "pred_unit_price": 30.0, "unit_price": 30 * np.exp(rng.normal(0, sd)),
        "trade_date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 180, btype.size), unit="D"),
    })
    t = interval_table(test).set_index("btype")
    assert t.loc["大樓", "coverage_pooled_%"] > 88 and t.loc["透天厝", "coverage_pooled_%"] < 65
    assert t["coverage_holdout_%"].between(74, 86).all()


def test_default_land_area_grows_with_floor_area():
    """Flats own land in proportion to floor area; the default must recover each home's true share."""
    train = _homes(4000).assign(serial="x", total_floors=10)
    train["land_area_ping"] = np.where(train["btype"] == "透天厝", 20.0, 0.15 * train["area_ex_park_ping"])
    beta = land_elasticity(train)
    assert abs(beta["大樓"] - 1) < 0.01 and abs(beta["透天厝"]) < 0.01
    homes = add_basic_features(train.iloc[:200])
    filled = as_entered_by_a_visitor(homes, train)
    assert np.allclose(filled["log_land_area"], homes["log_land_area"], atol=0.01)
