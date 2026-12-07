# Comprehensive Dashboard & Code Walkthrough (A–Z Reference)

> **Live Interactive Dashboard:** [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)

Use this guide during live code reviews and walkthrough Q&A to explain every feature in the Streamlit dashboard and every decision in the underlying pipeline.

---

## Part 1: Project Architecture End-to-End (How Data Flows)

1. **Raw Ingestion & Grid Alignment (`src/data_loader.py`)**
   - Reads `archive/hour.csv` (`17,379` rows) and cross-checks daily sums against `archive/day.csv` (`731` days, `0` discrepancies).
   - Expands onto a continuous 1-hour grid (`17,544` hours), filling the `165` omitted zero-rental night hours with `cnt = 0` so fixed `24h` and `168h` lags never misalign across missing timestamps.
   - Tracks `is_observed` so all CV and 28-day test metrics evaluate strictly on the `670` observed ground-truth test hours (`2012-12-04` to `2012-12-31`).
2. **Legitimate Forecast-Time Weather Layer (`src/weather_forecast.py`)**
   - Drops realized `atemp` completely.
   - Simulates `forecast` weather (3-hour within-day smoothing + calibrated daily/block errors + probabilistic `weathersit` drift + Steadman apparent temperature) alongside strictly historical `persistence` (`D-1` weather) and offline `oracle` upper bound.
3. **D-1 `23:00` Causal Feature Engineering (`src/features.py`, `src/leakage_audit.py`)**
   - Computes 39 strictly causal features (calendar/holiday proximity, fixed lags `>=24h`, prior-day origin state at `D-1 23:00`, `same_hr_same_worktype_4w` averaging the last 4 matching workday/non-workday occurrences, and forecast-vs-yesterday temperature delta).
   - Perturbation tests (`tests/test_leakage.py`) inject `999999.0` into future targets and future weather to prove bit-for-bit invariance on probe test dates.
4. **Pre-Test Tuning, Rolling Forecasting & Explainability (`src/tuning.py`, `src/run_pipeline.py`, `src/explainability.py`, `src/uncertainty.py`, `src/recommendations.py`)**
   - Tunes 6 settings on Oct–Nov 2012 CV folds, calibrates normalized split-conformal intervals, benchmarks 4 model families in `81.63s` total CPU runtime, and precomputes all 28 days × 4 models explanations, recommendations, and counterfactual checks into `artifacts/`.

---

## Part 2: Every Feature in the Streamlit Dashboard (`app.py`)

### Sidebar — Operations Controls & Inputs
1. **Quick Demo Scenarios (4 One-Click Buttons)**
   - `Normal (Dec 12)`: Jumps straight to a typical clear winter Wednesday (`5,659` predicted vs. `5,319` actual, `High` confidence).
   - `Rainy (Dec 09)`: Jumps to a wet Sunday with `15h` of forecasted rain/snow (`2,692` predicted vs. `3,228` actual, `Low` confidence).
   - `Holiday (Dec 25)`: Jumps to Christmas Day (`holiday=1`, `Low` confidence).
   - `Storm (Dec 26)`: Jumps to post-Christmas winter storm day (`1,264` predicted vs. `441` actual, `Low` confidence).
   - *Technical detail*: Uses `on_click` callbacks modifying `st.session_state["date_picker_widget"]` directly so preset buttons and the calendar input stay perfectly synchronized.
2. **Forecast Date (`st.date_input`)**
   - Bounded strictly to the 28-day held-out test window (`2012-12-04` to `2012-12-31`).
3. **Forecasting Model (`st.selectbox`)**
   - Switches dynamically between `Tuned LightGBM (Recommended)`, `Same Hour Last Week (Baseline)`, `Prophet (Classical Time Series)`, and `Chronos-Bolt (Foundation TS)`. Every KPI, chart, table, explanation, uncertainty alert, and recommendation updates faithfully.
4. **Day-Ahead Forecast Inputs (`st.table`)**
   - Read-only summary of forecast-time inputs available at 11:00 PM the night before: date/weekday, schedule type, sky outlook & forecasted rain hours, avg temperature (°C), humidity & max wind (km/h), and yesterday's observed total.

### Tab 1 — `Daily forecast & explanations`
1. **4 Equal-Height KPI Cards (`st.metric`)**
   - *28-Day Test Error*: Selected model's overall test MAE, RMSE, and Top-3 Peak MAE (updates immediately on model switch).
   - *Forecasted Daily Total*: Sum of 24 predicted hourly rentals plus delta vs. a typical comparable weekday.
   - *Actual Observed Total*: Ground-truth daily total plus selected-day hourly MAE.
   - *Forecast Reliability*: `High` / `Moderate` / `Low` status plus 80% daily prediction band.
2. **Confidence Assessment Banner (`st.success` / `st.warning` / `st.error`)**
   - Color + icon + plain-language text stating *why* reliability is high or reduced (e.g., holiday sparsity, holiday-adjacent bridge day, extended rain, cold/wind extremes, prior-day shock, or baseline/univariate model blind spots).
3. **24-Hour Interactive Fan & Line Chart (`st.echarts_chart`)**
   - Plots **Predicted Rentals** (solid line), **Actual Rentals** (dashed line), **80% Forecast Range** (stacked translucent ribbon), and **Top 3 Predicted Peaks** (pin markers) with unified hourly hover tooltips.
4. **Top 3 Predicted Peak Hours Table (`st.dataframe`)**
   - Lists Ranks `#1`–`#3` with 12-hour clock labels, expected rentals, 80% range, typical comparable weekday count at that hour, and actual count.
5. **Operator Rebalancing Recommendation & One-Click Dispatch Export (`st.info` + `st.download_button`)**
   - Translates the hourly profile into actionable truck shift strategies (*Two-Wave Commuter Rebalancing*, *Single Midday Leisure & Shopping Wave*, or *Low-Volume / Inclement Weather Standby*) plus wet-weather / float-van caveats.
   - `Download shift dispatch sheet (.csv)` exports a ready-to-use 24-hour dispatch CSV with peak flags, confidence tier, and strategy.
6. **Why the Model Predicts This Forecast (Plain-Language Breakdown)**
   - *Day-Level Summary*: Quantifies total forecast delta vs. typical comparable weekday and lists top drivers in exact rental counts.
   - *Quantified Drivers Horizontal Bar Chart & Bullets*: Visualizes exact Comparable-Day TreeSHAP concept sums (or Baseline/Prophet/Chronos equivalents).
   - *Top 3 Peak-Hour Cards*: Explains both *within-day lift* above the daily average hour and *comparable-hour drivers* relative to a typical comparable weekday at that exact hour.
7. **Post-Day Error & Failure Diagnostic (`st.expander`, guarded via `on_change="rerun"`)**
   - Clearly labeled **review only** (uses realized day-D weather). Splits LightGBM's daily miss (`Forecast − Actual`) into **Weather Forecast Surprise (`Forecast − Oracle`)** and **Behavioral / Calendar Residual (`Oracle − Actual`)**, helping explain high-error outliers like Dec 24, Dec 25, Dec 26, or Dec 08 during live review.

### Tab 2 — `Model comparison & tuning`
1. **Model Comparison Table & Grouped Bar Chart**
   - Benchmarks all 4 approaches on Test MAE, Test RMSE, Top-3 Peak MAE, Daily Total MAE, 80% Coverage, and CPU Fit/Predict Seconds, verifying total CPU runtime (`81.63s` vs. `600s` limit).
2. **Weather Input Sensitivity (`st.echarts_chart`)**
   - Compares Tuned LightGBM across `Persistence` (`42.20` MAE), `Day-Ahead Forecast` (`33.44` MAE), and `Oracle` (`30.75` MAE).
3. **Normal vs. Unusual Days Breakdown (`st.dataframe` + `st.echarts_chart`)**
   - Splits 18 Normal Days vs. 10 Unusual Days (Holidays / Rain), showing that while zero-shot `Chronos-Bolt` matches `LightGBM` on Normal Days (`32.26` vs. `32.36` MAE), `LightGBM` dominates Unusual Days (`35.41` vs. `44.10` MAE for Chronos and `91.24` MAE for Baseline).
4. **Selection Rationale & Filterable Pre-Test Tuning Results**
   - Justifies `Tuned LightGBM` on accuracy, speed, and exact TreeSHAP explainability, followed by the filterable 6-dimension Oct–Nov 2012 CV ablation table.

### Tab 3 — `Explanation check & leakage audit`
1. **Live Interactive Counterfactual Verifier**
   - Controls: *Sky & Precipitation Override* (`Keep`, `Force clear & dry`, `Force light rain/snow`), *Adjust Forecast Temperature* slider (`-10°C` to `+10°C`), and *Schedule Override* (`Keep`, `Force official holiday`, `Force regular workday`).
   - Re-runs `lgbm_bundle.joblib` in real time, updating Original vs. Counterfactual total metrics, perturbed confidence level, and the overlaid 24-hour comparison chart.
2. **28-Day Automated Faithfulness & Leakage Audit**
   - Displays batch audit metrics (`0.0001` max additivity error, `0` jargon leaks, `100.0%` counterfactual concordance, `PASSED` zero-leakage check) alongside the full 28-day per-day counterfactual verification table.

### Tab 4 — `Custom predict & batch Excel` (`src/custom_predict.py`)
1. **Manual Feature Input & Live Single-Hour Prediction (`st.form`)**
   - Supports one-click sample scenarios (*Morning commute (exact 39 features)*, *Mild afternoon rush*, *Rainy commute*, *Public holiday*) and a live unit toggle (`Physical (°C, %, km/h)` vs. `Normalized UCI [0–1]`).
   - Core inputs cover Date, Hour (`0–23`), Holiday/Workday schedule, Sky tier (`1–4`), Temp, Humidity, Wind speed, and primary demand lags (`lag_24`, `lag_168`, `prev_day_total`), while an expandable **Advanced overrides** drawer lets technical reviewers inspect or adjust all 39 causal model features.
   - Displays predicted hourly rentals, 80% conformal band, delta vs. typical comparable hour, confidence badge, and plain-language TreeSHAP drivers.
2. **Batch Excel Prediction (`.xlsx` Upload -> `.xlsx` Download)**
   - Provides two ready-to-upload templates (`Download simple operator template (.xlsx)` with a `Field_Guide` tab and `Download held-out test feature sample (.xlsx)` with 72h of 39-feature test inputs).
   - Accepts simplified operator columns, raw UCI `[0, 1]` columns, or full 39-feature workbooks via `st.file_uploader`, auto-computes derived cyclical/Steadman apparent-temperature features without using any realized target columns, previews hourly curves & rows in the UI, and exports a formatted 2-sheet `.xlsx` workbook (`Predictions` + `Summary_and_Audit`) containing `predicted_rentals`, `range_low_80`, and `range_high_80`.

### Footer Navigation & Embedded Documentation
- Quick navigation links (`Daily forecast`, `Model comparison`, `Explanation & leakage audit`) switch tabs programmatically, while `Technical write-up`, `Operations guide`, and `Walkthrough & Q&A` open full-page documentation modals directly inside the live dashboard alongside author attribution (`© Prasanna Nadrajan R · 2026`).

---

## Part 3: Live Review Defense — Explaining Failures & Design Choices
- **"Why did Dec 24 / Dec 26 overpredict even with rain forecasted?"**
  In raw UCI data, both Dec 24 and Dec 26 are tagged `holiday=0, workingday=1`. Opening the *Post-Day Diagnostic* shows that on Dec 26 (`+823` total miss), `+385` bikes came from storm forecast uncertainty (12h predicted vs. 16h realized) and `+439` came from holiday-week office closures despite `holiday=0`. On Dec 24 (`+1,670` miss), `+1,255` came from Christmas Eve schedule drop despite `holiday=0`. Critically, both days already display **`Low` confidence** ahead of time!
- **"Why did Dec 8 (Saturday) underpredict (`3,832` vs. `5,582`)?"**
  Post-hoc diagnostic shows `weather_surprise = -24` bikes (weather forecast was accurate), while `behavioral_residual = -1,726` bikes: warm weekend leisure ridership surged sharply above Friday's softer momentum (`5,008`) and early-December weekend history.
- **"Why not use Chronos-Bolt since it ran in 0.44s?"**
  Chronos-Bolt is univariate—strong on steady days (`32.26` MAE) and Top-3 peak timing, yet degrades by `+11.8` MAE on storms/holidays (`44.10` vs. LightGBM's `35.41` MAE) and cannot attribute weather/holiday drivers natively.
