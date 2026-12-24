"""高雄房價估價小工具 (Streamlit).

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))  # Streamlit Cloud runs the app without installing khp

from khp.predictor import HouseInput, HousePricePredictor  # noqa: E402

LABELS_ZH = {
    "district": "行政區", "btype": "建物型態", "log_area": "坪數", "log_land_area": "土地持分",
    "age_years": "屋齡", "floor": "樓層", "total_floors": "總樓層", "floor_ratio": "樓層位置",
    "rooms": "房數", "halls": "廳數", "baths": "衛浴數", "elevator": "電梯", "management": "管理組織",
    "partition": "隔間", "has_parking": "車位", "parking_unpriced": "車位含在總價內",
    "parking_in_area": "建坪含車位",
    "has_addition": "增建／頂樓加蓋", "t": "交易時間",
    "road_te": "路段行情", "road_n": "路段成交量",
}

def remember_floor() -> None:
    st.session_state["chosen_floor"] = st.session_state["floor"]


def input_labels(row: dict, road: str) -> dict[str, str]:
    """Human-readable value of each model input, shown next to its bar in the chart."""
    yes_no = lambda v: "有" if v >= 0.5 else "無"  # noqa: E731
    floor = row["floor"]
    return {
        "district": row["district"], "btype": row["btype"],
        "log_area": f"{np.exp(row['log_area']):.0f} 坪", "log_land_area": f"{np.expm1(row['log_land_area']):.1f} 坪",
        "age_years": f"{row['age_years']:.0f} 年",
        "floor": "透天" if pd.isna(floor) else f"{floor:.0f}F",
        "total_floors": f"{row['total_floors']:.0f} 層",
        "floor_ratio": "—" if pd.isna(row["floor_ratio"]) else f"{floor:.0f}/{row['total_floors']:.0f}",
        "rooms": f"{row['rooms']:.0f} 房", "halls": f"{row['halls']:.0f} 廳", "baths": f"{row['baths']:.0f} 衛",
        "elevator": yes_no(row["elevator"]), "management": yes_no(row["management"]),
        "partition": yes_no(row["partition"]), "has_parking": yes_no(row["has_parking"]),
        "parking_unpriced": "是" if row["parking_unpriced"] >= 0.5 else "否",
        "parking_in_area": "是" if row["parking_in_area"] >= 0.5 else "否",
        "has_addition": yes_no(row["has_addition"]),
        "road_te": "行政區平均" if road == "（不指定）" else road,
        # without a road the model gets road_n = 0; "0 筆" would read as "no deals on this road"
        "road_n": "未指定路段" if road == "（不指定）" else f"{row['road_n']:.0f} 筆",
        "t": meta["data_through"][:7],
    }


st.set_page_config(page_title="高雄房價估價", page_icon="🏠", layout="wide")


@st.cache_resource
def load_model() -> HousePricePredictor:
    # same serving layer as the API, so the app and /predict build features identically
    return HousePricePredictor(MODELS)


@st.cache_data
def load_reports():
    index = pd.read_csv(REPORTS / "hedonic_price_index.csv")
    quarterly = pd.read_csv(REPORTS / "sql" / "12_district_quarterly_yoy.csv")
    return index, quarterly


predictor = load_model()
meta, cats = predictor.meta, predictor.categories
index, quarterly = load_reports()

st.title("🏠 高雄市住宅估價")
st.caption(
    f"以內政部實價登錄 {meta['data_from'][:7]} 至 {meta['data_through'][:7]} 共 "
    f"{meta['n_training_rows']:,} 筆高雄住宅買賣訓練的 XGBoost 模型。"
    f"最新一段期間的樣本外測試：總價誤差中位數 {meta['test_metrics']['MdAPE_%']}%，"
    f"{meta['test_metrics']['within_10%']}% 的物件誤差在 10% 以內"
    f"（未填土地持分時，誤差中位數約 {meta['test_metrics_default_inputs']['MdAPE_%']}%）。"
    "僅供參考，不構成估價報告。"
)

tab_est, tab_market = st.tabs(["估價", "區域行情"])

with tab_est:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        district = st.selectbox("行政區", cats["district"],
                                index=cats["district"].index("鳳山區") if "鳳山區" in cats["district"] else 0)
        road_options = ["（不指定）"] + predictor.roads_in(district)
        road = st.selectbox("路名", road_options, help="只列出訓練資料中出現過的路段；不指定則用行政區平均行情")
        btype = st.selectbox("建物型態", cats["btype"],
                             index=cats["btype"].index("大樓") if "大樓" in cats["btype"] else 0)
        c1, c2 = st.columns(2)
        area = c1.number_input("建坪（不含車位）", min_value=8.0, max_value=200.0, value=35.0, step=1.0)
        age = c2.number_input("屋齡（年）", min_value=0.0, max_value=60.0, value=10.0, step=1.0)
        if btype == "透天厝":
            total_floors = st.number_input("透天樓層數", 1, 7, 4)
            floor = np.nan
        else:
            c3, c4 = st.columns(2)
            total_floors = c3.number_input("總樓層", 1, 50, 15 if btype == "大樓" else 5)
            # Changing 總樓層 changes this widget's range, and 透天厝 hides it: both would
            # reset it.  So the floor the user picked is kept under its own key, and only
            # the displayed value is capped at the top floor.
            st.session_state["floor"] = min(st.session_state.get("chosen_floor", 7), int(total_floors))
            floor = c4.number_input("所在樓層", 1, int(total_floors), key="floor", on_change=remember_floor)
        c5, c6, c7 = st.columns(3)
        rooms = c5.number_input("房", 0, 8, 3)
        halls = c6.number_input("廳", 0, 5, 2)
        baths = c7.number_input("衛", 0, 6, 2)
        parking = st.radio("車位", ["無", "有，分開計價", "有，含在總價內"], horizontal=True)
        management = st.checkbox("有管理組織", value=btype in ("大樓", "華廈"))
        elevator_default = btype in ("大樓", "華廈")
        elevator = st.checkbox("有電梯", value=elevator_default, disabled=btype in ("大樓", "華廈", "公寓"))
        addition = st.checkbox("有增建／頂樓加蓋／未登記空間", value=False)
        with st.expander("進階：土地持分"):
            land = st.number_input("土地持分（坪）", 0.0, 200.0, None, step=0.5, key="land",
                                   placeholder="留空則自動估算",
                                   help="可在權狀或謄本上查到；留空則用同行政區、同型態的典型值，依建坪換算")
            if land is None:
                st.caption(f"目前自動估算為 {predictor.default_land_area(district, btype, area):.1f} 坪")

    # --- feature row and prediction: khp.predictor, shared with the API -------
    house = HouseInput(
        district=district, btype=btype, area_ping=area, age_years=age,
        total_floors=int(total_floors), floor=None if btype == "透天厝" else int(floor),
        rooms=int(rooms), halls=int(halls), baths=int(baths),
        road=None if road == "（不指定）" else road, land_area_ping=land,
        parking={"無": "none", "有，分開計價": "separate", "有，含在總價內": "included"}[parking],
        management=management, elevator=elevator, has_addition=addition,
    )
    row, _ = predictor.build_row(house)
    road_n = row["road_n"]
    result = predictor.predict([house], top_k=8)[0]
    interval = result["interval_80"]
    parking_note = "含車位" if result["price_includes_parking"] else "不含車位"

    with right:
        st.subheader("估價結果")
        m1, m2 = st.columns(2)
        m1.metric("預估單價（萬元／坪）", f"{result['unit_price_10k_per_ping']:,.1f}", help=parking_note)
        m2.metric(f"預估總價（萬元，{parking_note}）", f"{result['total_price_10k']:,.0f}")
        st.write(f"80% 區間：單價 **{interval['unit_low']:,.1f} – {interval['unit_high']:,.1f}** 萬元／坪，"
                 f"總價 **{interval['total_low']:,.0f} – {interval['total_high']:,.0f}** 萬元")
        if "data_warning" in result:
            st.warning(result["data_warning"] + "。")
        if "input_warning" in result:
            st.warning(result["input_warning"] + "。")
        if result["price_includes_parking"]:
            st.info("車位沒有分開計價時，單價和總價都包含車位價值，所以單價通常偏高。")
        if road != "（不指定）" and road_n < 20:
            st.warning(f"{road} 的成交筆數較少（{road_n:.0f} 筆），路段行情已向行政區平均收斂。")

        # SHAP: each bar = how far one input moves this home's price away from the
        # model's average valuation of all sold homes (the last column is that baseline).
        base_price = result["baseline_unit_price"]
        values = input_labels(row, road)
        chart_df = pd.DataFrame({
            "因素": [f"{LABELS_ZH[f['feature']]}（{values[f['feature']]}）" for f in result["top_factors"]],
            "影響 %": [f["effect_pct"] for f in result["top_factors"]],
        })
        chart_df["方向"] = np.where(chart_df["影響 %"] >= 0, "讓價格較高", "讓價格較低")

        st.markdown("**和全市平均成交物件相比，各條件讓這間房子貴或便宜多少**")
        bars = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("影響 %:Q", title="對單價的影響（%）"),
            y=alt.Y("因素:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("方向:N", scale=alt.Scale(domain=["讓價格較高", "讓價格較低"],
                                                      range=["#2563eb", "#ea580c"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["因素", alt.Tooltip("影響 %:Q", format="+.1f")],
        )
        st.altair_chart(bars + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="gray").encode(x="x:Q"),
                        width="stretch")
        typical = meta.get("typical_home", {})
        st.caption(
            f"比較基準是模型對全部成交物件的平均估價 {base_price:.1f} 萬元／坪"
            + (f"（這些物件平均屋齡約 {typical['mean_age_years']:.0f} 年、坪數中位數約 {typical['median_area_ping']:.0f} 坪）"
               if typical else "")
            + "。正值代表這個條件讓價格高於基準，負值代表低於基準。例如屋齡比平均新，屋齡這一項就是正的；"
              "屋齡越大，這一項越低。「交易時間」是目前行情和整段資料期間平均行情的差距。"
              "圖中只列影響最大的 8 項；各項影響是相乘疊加，不是直接相加。"
        )

with tab_market:
    st.subheader("全市行情（品質調整後的房價指數）")
    idx = index.assign(月份=pd.to_datetime(index["ym"])).set_index("月份")
    st.line_chart(idx[["hedonic_index", "median_index"]].rename(
        columns={"hedonic_index": "品質調整指數", "median_index": "單價中位數指數"}))
    st.caption("品質調整指數控制了坪數、屋齡、型態、樓層與行政區，比單純的中位數更能反映同一類房子的價格變化。")
    st.subheader("各行政區每季單價中位數")
    pick = st.multiselect("行政區", sorted(quarterly["district"].unique()),
                          default=[d for d in ["鳳山區", "左營區", "楠梓區", "苓雅區"] if d in set(quarterly["district"])])
    if pick:
        q = quarterly[quarterly["district"].isin(pick)].pivot(index="quarter", columns="district",
                                                              values="median_unit_price")
        st.line_chart(q)
