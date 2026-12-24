# Kaohsiung Housing Prices: Analysis and Valuation Model

[中文版](README.md) · **[Live valuation app](https://kaohsiung-housing-price.streamlit.app/)** · **[Valuation API docs](https://kaohsiung-housing-price.onrender.com/docs)** · [Walkthrough notebook](notebooks/walkthrough.ipynb)

An analysis of Kaohsiung house prices from 2022 to 2026 using Taiwan's public actual-price registry, with a valuation model you can use online and an evaluation of the September 2024 mortgage credit controls.

### Two questions

1. How accurately can Kaohsiung homes be valued from public transaction records alone?
2. Did the central bank's 7th round of credit controls (effective 2024-09-20) hit small units, which investors favour, harder than family homes?

### Key results

| | Result |
|---|---|
| **Valuation accuracy** | On new 2026 deals, XGBoost has a **median error of 8.4%** on total price, with 81% of homes within ±20% (hedonic model 13.6%, baseline 18.5%) |
| **Price trend** | Quality-adjusted prices rose **31%** from 2022-01 to the September 2024 peak and have been flat to slightly down since |
| **Credit controls** | **No robust evidence** that small units were hit harder. Small units appear to gain 2.6% in price and 18% in volume relative to family homes, but neither satisfies parallel trends before the controls; net of the existing trends the effects are +0.8% and +7.4%, neither significant |

### What the project covers

- **Data engineering:** automated download of 19 quarterly files; 199k records cleaned with every step logged
- **SQL:** market levels, year-over-year change and road rankings in SQLite (CTEs, window functions)
- **Econometrics:** hedonic regression for a quality-adjusted price index; event study / DiD with a wild cluster bootstrap
- **Machine learning:** XGBoost with out-of-time validation and SHAP explanations
- **Deliverables:** [live valuation app](https://kaohsiung-housing-price.streamlit.app/), a [valuation API](#7-valuation-api-fastapi--docker) (FastAPI, Docker, GitHub Actions CI) and a [walkthrough notebook](notebooks/walkthrough.ipynb)

![Price index and volume](reports/figures/01_market_overview.png)

---

## Contents

> For a step-by-step version of the whole analysis, see the [walkthrough notebook](notebooks/walkthrough.ipynb) (executed, with all outputs).

1. [Data and cleaning](#1-data-and-cleaning)
2. [SQL analysis](#2-sql-analysis)
3. [Quality-adjusted price index](#3-quality-adjusted-price-index)
4. [Valuation model](#4-valuation-model)
5. [Policy study: the September 2024 credit controls](#5-policy-study-the-september-2024-credit-controls)
6. [Valuation web app](#6-valuation-web-app)
7. [Valuation API (FastAPI + Docker)](#7-valuation-api-fastapi--docker)
8. [Reproduce](#8-reproduce)
9. [Project layout](#9-project-layout)

---

## 1. Data and cleaning

Source: quarterly open-data releases (ROC 111S1–115S3) of the MOI Real Estate Actual Price Registration service, Kaohsiung existing-home sales (`E_LVR_LAND_A.CSV`). `scripts/download_data.py` downloads them; `src/khp/ingest.py` reads straight from the zip files, checks the zip signature, skips the English second header row, de-duplicates on the official serial number, and skips and logs malformed rows (`reports/ingest_log.csv`).

Every cleaning step is logged (`reports/cleaning_log.csv`):

| Step | Rows left | Removed |
|---|---:|---:|
| Raw Kaohsiung records (de-duplicated) | 199,465 | |
| Keep sales that include a building (drop land-only / parking-only) | 160,937 | 38,528 |
| Keep residential types (high-rise, mid-rise, walk-up, townhouse) | 160,890 | 47 |
| Keep single-building deals | 159,673 | 1,217 |
| Trade date on/after 2022-01-01 | 128,692 | 30,981 |
| Drop trade dates later than the release that contains them (typing errors) | 128,691 | 1 |
| Drop the newest quarter (2026Q3, still being registered) | 127,559 | 1,132 |
| Drop non-arm's-length deals flagged in the notes (related parties, defects, foreclosures, partial shares, …) | 112,289 | 15,270 |
| Drop commercial / industrial main use | 109,467 | 2,822 |
| Drop homes sold without land (leased land) | 109,048 | 419 |
| Area 5–300 ping, price > NT$300k | 108,903 | 145 |
| Drop outliers (robust z of log unit price > 3.5 within district × type) | **106,954** | 1,949 |

Key decisions:

- **Unit price** = (total price − separately priced parking) ÷ (building area − parking area), in NT$10k per ping (3.3 m²). Parking can only be taken out when both its price and its area are recorded. The other deals (47% of those with parking) are kept and flagged with two features: `parking_unpriced` (the price covers the parking) and `parking_in_area` (no parking area recorded, so the building area may contain it). They have to be separate: against the same home without parking, the unit price is about 24% higher when only the price covers the parking, but about 2% when the area does too.
- **Building additions are not "special" deals.** Notes mentioning additions, rooftop extensions or unregistered space originally caused the deal to be dropped. Checking the real data showed this removed 17,039 ordinary deals, including **about half of all townhouse sales**. They are now kept and flagged with `has_addition` (about +8% in the hedonic model).
- **The newest quarter is dropped.** Deals are registered after the title transfer, so a release holds only about 50%, 11% and 0% of the final number of deals for the three months of its own quarter, against 82% or more for earlier months (measured on releases 113S1–114S4). Left in, a month with a single deal would set the price index and the "current price level" used for valuations.
- **The release quarter is not read from the latest date.** Release 113S1 has a deal dated 2024-12-13 by mistake. Taking the maximum, one such typo would keep every unfinished month in the data, so the 99th percentile of each file's trade dates is used instead.
- **Homes sold without land are dropped.** Deals with a land area of 0 (for example some buildings in Yancheng on land leased from the city) sell for about half the usual unit price.
- **Pre-sale contracts are flagged.** Records noted as pre-sale contracts (18%) carry the contract date but are published about seven quarters later on average, so recent ones are not in the data yet. Their prices are usable, but **volumes over time are only comparable without them** (`presale_contract`).
- **Data-quality checks:** road names parsed for 98.9% of (partly masked) addresses; building age missing for 0.1%; median unit price 28.6 (NT$10k/ping), 86% between 15 and 45.
- Four mountain districts with 8 deals in four years are left out of modelling (too few to estimate a district effect).

## 2. SQL analysis

The clean data is loaded into SQLite (`src/khp/database.py`); six queries in `sql/` write their results to `reports/sql/`:

| Query | What it shows | Techniques |
|---|---|---|
| `10_monthly_market.sql` | Monthly volume and median unit price | CTE, `ROW_NUMBER()` median |
| `11_district_summary.sql` | Each district: last 12 months vs the 12 before | Multiple CTEs, `JOIN`, `CASE` aggregation |
| `12_district_quarterly_yoy.sql` | Year-over-year change by district × quarter | `LAG(…, 4)` |
| `13_top_roads.sql` | Top-3 most expensive roads per district | `DENSE_RANK()` |
| `14_age_premium.sql` | Median unit price by building age and type | `CASE` buckets, window-function median |
| `15_segment_monthly.sql` | Small vs family-size units per month | `CASE` segments, window-function median |

![District prices](reports/figures/02_district_prices.png)

## 3. Quality-adjusted price index

A raw median moves with the mix of homes sold; in early 2024, for instance, a wave of newly completed buildings pushed it up. The hedonic regression puts log unit price on area, age, type, floor, layout, parking, additions, district and **month fixed effects** (errors clustered by district, R² = 0.69). The month effects trace the quality-adjusted price level.

- The quality-adjusted index rose **31%** from 2022-01 to its September 2024 peak; the raw median was briefly 40% above its 2022-01 level in July 2024, the excess being mostly a composition effect from new buildings.
- After September 2024 the index was broadly flat: about 6% below the peak at end-2025 and 3% below in June 2026.
- Existing-home deals (excluding pre-sale contracts) fell from about 2,800 a month in the first half of 2024 to about 1,150 from 2025 on, down 59%. Counting pre-sale contracts would turn that into 68%, but the extra drop is only recent contracts that have not been published yet.
- Other coefficients: about −2.7% per year of building age (with a quadratic term); high-rises about +42% and townhouses about +56% over walk-ups (same area and age, against a walk-up flat on floors 2–3); additions about +8%.

> Note: the index ends in 2026-06; 2026Q3 is still being registered and is left out. About 80% of the June 2026 deals are in, so that month's volume will still rise a little.

![Age and price](reports/figures/03_age_curve.png)

## 4. Valuation model

**Validation is out-of-time**, as the model would be used in practice: past deals predict future ones.

| Split | Period | Rows | Used for |
|---|---|---:|---|
| Train | 2022-01 – 2025-06 | 93,068 | Fitting |
| Validation | 2025-07 – 2025-12 | 6,560 | Tuning, early stopping |
| Test | 2026-01 – 2026-06 | 7,211 | Scored once at the end |

Features: area, age, floor, layout, parking, additions, district, time, and a **road price level**: the smoothed (m-estimate, m = 20) mean log unit price of each (district, road), computed out-of-fold (5 folds) on the training data so a deal never sees its own price (no target leakage).

Test-period results (errors measured on total price):

| Model | MdAPE | MAPE | Within ±10% | Within ±20% | R² (log unit price) |
|---|---:|---:|---:|---:|---:|
| Baseline: district × type median, last 12 months | 18.5% | 29.3% | 30.3% | 53.0% | 0.32 |
| Hedonic OLS (+ road level, time trend) | 13.6% | 20.3% | 39.4% | 65.7% | 0.64 |
| **XGBoost** | **8.4%** | **12.9%** | **56.5%** | **80.6%** | **0.80** |

These figures use the full recorded inputs and leave out price outliers. An outlier can only be recognised from the actual price, so other ways to score the model are shown too (`reports/test_sensitivity.csv`):

| How XGBoost is scored | MdAPE | Within ±10% | Within ±20% |
|---|---:|---:|---:|
| As in the table above | 8.4% | 56.5% | 80.6% |
| With the 128 price outliers of the test period put back | 8.6% | 55.7% | 79.9% |
| With land share, management etc. left at the app and API defaults | 8.7% | 55.3% | 80.0% |

![Model comparison](reports/figures/04_model_comparison.png)

**The 80% prediction interval is set per building type** (`reports/interval_coverage.csv`). Townhouses and walk-ups are much harder to value than high-rise flats, so one shared error range is too wide for the latter and too narrow for the former:

| Type | Test deals | Error range (10th / 90th percentile) | Coverage, one shared range | Coverage, per type* |
|---|---:|---:|---:|---:|
| High-rise (大樓) | 4,050 | −12% / +16% | 89.4% | 79.1% |
| Mid-rise (華廈) | 828 | −17% / +18% | 83.9% | 79.4% |
| Townhouse (透天厝) | 1,669 | −25% / +40% | 64.0% | 82.4% |
| Walk-up (公寓) | 664 | −29% / +31% | 57.8% | 76.2% |

\* Range set on the first half of the test period and checked on the second half; the target is 80%.

SHAP values show building age matters most, followed by district, road price level, time and area:

![SHAP](reports/figures/07_shap_summary.png)

## 5. Policy study: the September 2024 credit controls

**Background.** In mid-August 2024 the central bank asked banks to cap property lending. On **2024-09-20 the 7th round of selective credit controls** took effect: the loan-to-value cap for second homes fell to 50% nationwide, owners buying again lost interest-only grace periods, and third-plus homes and corporate buyers were capped at 30%. On 2026-03-20 the second-home cap was eased to 60%.

**Design.** The controls target second-home buyers and investors, who disproportionately buy small units. So **small units** (1–2 bedrooms, or 0 bedrooms recorded and under 20 ping, more exposed) are compared with **family units** (3+ bedrooms, mostly owner-occupiers; first-time buyers and the subsidised youth mortgage were exempt) before and after the controls. Sample: existing-home apartment sales, 2022-01-01 to 2026-03-19 (the day before the first easing), 61,183 deals. The 251 homes with 0 bedrooms may be studios, or their layout may simply not have been filled in (only 8% have a bathroom recorded).

**Why pre-sale contracts are excluded.** Before the controls they were 37% of small-unit records but only 17% of family-unit records, and most of those signed after the controls have not been published yet. Left in, that data gap alone would make small-unit volume look lower.

- Price: log unit price with hedonic controls, district and month fixed effects, and small × quarter dummies (reference 2024Q2).
- Volume: deal counts by district × segment × quarter, Poisson pseudo-maximum likelihood (PPML) with district × quarter and district × segment fixed effects.

![Event study](reports/figures/05_event_study.png)

**Results:**

| Test | Estimate | Inference |
|---|---|---|
| Price DiD (small × post) | +2.6% (95% CI 1.9 to 3.3%) | Cluster SE p < 0.001; wild cluster bootstrap p = 0.001 |
| Price pre-trend (9 pre-period dummies jointly) | F(9, 29) = 4.95 | **p ≈ 0.0005: parallel trends rejected** |
| Price DiD with a small-unit linear trend | +0.8% (95% CI −0.7 to 2.4%) | **p ≈ 0.31, not significant** |
| Volume DiD (PPML) | +18.3% (95% CI 2.0 to 37.2%) | Cluster SE p = 0.027 |
| Volume pre-trend | F(9, 20) = 5.37 | **p ≈ 0.001: parallel trends rejected** |
| Volume DiD with a small-unit linear trend | +7.4% (95% CI −20 to 45%) | **p ≈ 0.64, not significant** |

**Interpretation.** Had the controls hit small units harder, their prices and volumes should have fallen relative to family units. The plain DiD points the other way: +2.6% in price and +18% in volume. Neither number can be read as an effect of the controls, though. The event study shows small-unit prices were about 1–3% behind in 2022 and had been catching up well before the controls, and small-unit volume had already jumped in 2024Q2. **Parallel trends fails for both**, and net of the existing trends the effects are +0.8% and +7.4%, neither significant. Conclusion: **no robust evidence that the credit controls hit small-unit prices or volumes harder.**

**Robustness: with pre-sale contracts included** (78,330 deals) the price DiD is +3.1%, or +1.5% with the trend (p ≈ 0.10). The volume DiD becomes −4.0% (p = 0.65), about 22 points below the existing-home estimate; that difference reflects the data gap described above.

**Inference with few clusters.** There are only 30 districts (21 in the volume panel), and cluster-robust Wald tests over-reject with few clusters. So the study also reports:

- pre-trend tests with an F distribution and G − 1 denominator degrees of freedom;
- a wild cluster restricted bootstrap p-value (Webb six-point weights, 999 replications) for the price DiD (Cameron, Gelbach & Miller 2008; Roodman et al. 2019), implemented in `policy.wild_cluster_bootstrap` with unit tests.

**Limitations.**

- The design identifies a *differential* effect only. Shocks common to both groups (the bank lending caps from August 2024, the general market cool-down) are absorbed by the fixed effects, so the effect on the market as a whole is not identified.
- Bedroom count is a proxy for buyer type; the data does not say whether a buyer already owns a home.
- The linear-trend adjustment is itself an assumption; if the pre-existing trend is non-linear, the estimate can still be biased.

## 6. Valuation web app

**Live: https://kaohsiung-housing-price.streamlit.app/** (Streamlit Community Cloud; the app sleeps when idle, so the first load can take a few tens of seconds)

`app/streamlit_app.py`: choose district, road, type, area, age, floor, layout, parking and additions to get a valuation, an 80% prediction interval (from the 10th/90th percentiles of test-period log residuals of the same building type) and a SHAP breakdown of what drives the price. The land share can be left empty: the typical value for that district and type is then scaled to the floor area. A warning appears when the district has fewer than 20 training deals of that type, or when the number of floors or the floor area is unusual for it. A second tab shows local market statistics.

![Web app](reports/figures/09_app.png)

```bash
streamlit run app/streamlit_app.py
```

## 7. Valuation API (FastAPI + Docker)

The same model served as a REST API, so other systems (or a reviewer with `curl`) can call it, with interactive docs.

**Live: https://kaohsiung-housing-price.onrender.com/docs** (Render free tier, deployed from the Dockerfile and redeployed on every commit to main; it sleeps after 15 minutes idle, so the first request can take 30–60 seconds)

| | |
|---|---|
| **Docs** | `/docs` (Swagger UI, requests can be sent from the browser), `/openapi.json` |
| **Endpoints** | `POST /predict` one home, with the 80% interval and SHAP factors; `POST /predict/batch` up to 100 homes; `GET /model/info` training window and test-set accuracy; `GET /districts`; `GET /districts/{district}/roads`; `GET /health` |
| **Validation** | Pydantic: district and building type must be ones the model knows, area / age / floor are range-checked, a non-detached home must give a floor no higher than `total_floors`; invalid input returns 422 |
| **Container** | `Dockerfile` (python:3.13-slim, model baked into the image, non-root user, `/health` healthcheck, listens on `$PORT`) |
| **CI** | GitHub Actions: pytest on Python 3.12 and 3.13, plus a job that builds the image, starts the container, waits for `/health` and asserts a `/predict` response is in a plausible range |

The serving layer is `src/khp/predictor.py`, shared by the API and the Streamlit app, and builds the feature row exactly as training (`src/khp/features.py`) does: the road-level encoding is looked up in `models/road_encoding.csv`, an unseen road falls back to the district mean, and `t` is pinned to the last month of training data — i.e. "what would this home sell for at today's price level".

```bash
# local
pip install -r api/requirements.txt
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs

# container
docker build -t khp-api .
docker run --rm -p 8000:8000 khp-api
```

```bash
curl -X POST https://kaohsiung-housing-price.onrender.com/predict -H 'Content-Type: application/json' -d '{
  "district": "鳳山區", "btype": "大樓", "area_ping": 35, "age_years": 10,
  "total_floors": 15, "floor": 7, "road": "中山東路", "parking": "separate"}'
```

```json
{
  "unit_price_10k_per_ping": 27.01,
  "total_price_10k": 945.4,
  "price_includes_parking": false,
  "interval_80": {"unit_low": 23.75, "unit_high": 31.39, "total_low": 831.3, "total_high": 1098.5},
  "road_used": "中山東路",
  "land_area_ping_default": 5.47,
  "baseline_unit_price": 26.77,
  "top_factors": [{"feature": "age_years", "effect_pct": 7.71}, {"feature": "t", "effect_pct": 7.43}]
}
```

Prices are in NT$10k, areas in ping (some fields omitted above). `price_includes_parking` is `true` only when `parking` is `included`: unit and total price then cover the parking space too. `top_factors` are SHAP values: how much each input moves the unit price above or below the model's average valuation of all homes sold; `t` is the gap between today's price level and the average over the whole data period. `land_area_ping_default` is the land share filled in from the floor area when none is given. `data_warning` is set when the district has very few training deals of that building type, and `input_warning` when the number of floors or the floor area is unusual for the type (a 30-storey walk-up, say).

## 8. Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py      # quarterly files 111S1–115S3 into data/raw/ (~285 MB)
python run_pipeline.py               # ingest → clean → sql → model → policy → figures (~2 min)
python run_pipeline.py --from model  # re-run from a later step
python -m pytest                     # unit tests
```

If the download URL stops working, download the CSV season files by hand from the [open-data page](https://plvr.land.moi.gov.tw/DownloadOpenData) (非本期下載) into `data/raw/`.

## 9. Project layout

```
scripts/download_data.py   download the quarterly files
run_pipeline.py            run every step
src/khp/
  config.py                paths, constants, keywords, policy dates
  ingest.py                read Kaohsiung files from the zips
  clean.py                 parse ROC dates, Chinese floor numbers, road names; filters, outliers, cleaning log
  database.py              load SQLite, run sql/
  features.py              features, out-of-fold road target encoding
  modeling.py              hedonic model and price index; baseline / OLS / XGBoost comparison; prediction intervals
  policy.py                event study, DiD, wild cluster bootstrap
  plots.py                 report figures
  predictor.py             serving layer shared by the API and the app (loads the model, builds features, SHAP)
sql/                       schema and six analysis queries
app/streamlit_app.py       valuation web app
api/main.py                FastAPI valuation API; api/requirements.txt is the container's minimal deps
Dockerfile, render.yaml    container build and Render deployment config
.github/workflows/ci.yml   CI: pytest plus build image, start container, hit /predict
tests/                     unit tests (cleaning rules, design matrix and intervals, policy study, API, app)
models/, reports/          trained model, tables and figures
```

---

Data: MOI Real Estate Actual Price Registration service, used under the [Open Government Data License, version 1.0](https://data.gov.tw/license). Valuations are indicative only and are not a formal appraisal.
