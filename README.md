# Bike-Share Demand Planner with Explainable Forecasts

[![Live App](https://img.shields.io/badge/Streamlit_Cloud-Live_Dashboard-0F766E?logo=streamlit&logoColor=white)](https://bike-share-demand-dashboard.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Test MAE 33.44](https://img.shields.io/badge/Test_MAE-33.44_bikes%2Fhr-1E293B)](artifacts/model_comparison.csv)
[![CPU Pipeline 81.6s](https://img.shields.io/badge/CPU_Pipeline-81.6s-1E293B)](artifacts/leakage_audit.json)
[![Leakage Audit PASSED](https://img.shields.io/badge/Leakage_Audit-PASSED-15803D)](tests/test_leakage.py)

An end-to-end, leakage-free rolling 24-hour-ahead bike-share demand forecasting and fleet-rebalancing planner built on the UCI Bike Sharing dataset (`2011-01-01` to `2012-12-31`), pairing fast CPU gradient boosting (**Tuned LightGBM**) with plain-language explanations, honest confidence flags, counterfactual checks, manual single-hour inference, and Excel (`.xlsx`) batch scoring.

**Try the Live App:** [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)

![Daily operations overview on Tab 1 showing sidebar scenario controls, KPI cards, green confidence banner, and the 24-hour forecast chart](assets/screenshots/01_tab1_daily_overview.png)

---

## Core Engineering Highlights

- **Strict Night-Before Forecast Wall (`D-1 23:00`)**: Forecasts all 24 hours of tomorrow ($D$) using only calendar schedules, demand recorded up through `11:00 PM` tonight (all lags $\ge 24\text{h}$), and day-ahead weather—dropping same-day `casual`/`registered` rider splits and measured station `atemp`.
- **Gap-Free `17,544`-Hour Timeline**: Restores the `165` omitted zero-rental night hours missing from `archive/hour.csv` (`17,379` → `17,544` hours) so `24h` and `168h` lags stay aligned, while scoring errors strictly on the `670` logged ground-truth hours in the final 28-day test window (`2012-12-04` to `2012-12-31`).
- **Realistic Weather Ablation**: Benchmarks `Tuned LightGBM` across strictly historical `persistence` weather (`42.20` MAE), slightly noisy 3-hour day-ahead `forecast` weather (`33.44` MAE), and hindsight `oracle` weather (`30.75` MAE).
- **Model-Faithful Plain-Language Explanations**: Compares each predicted hour against regular 2012 hours sharing the same weekday and hour, scaling Poisson TreeSHAP log-margin differences cleanly into bike counts (`0.0001` max additivity error, `0` raw variable names, `100.0%` (`28/28`) counterfactual directional agreement). Explanations rewrite dynamically when switching models.
- **Operator & Self-Service Tooling**: Includes `High`/`Moderate`/`Low` reliability alerts, truck shift strategies with one-click CSV dispatch export, post-day *Weather Surprise vs. Calendar Behavior* failure breakdown, live counterfactual overrides, manual single-hour prediction, and batch Excel (`.xlsx`) upload/download.

---

## 28-Day Held-Out Test Benchmarks (`Dec 4 – Dec 31, 2012`)

| Approach | Overall MAE | Overall RMSE | Top-3 Peak MAE | Normal Days MAE (18d) | Unusual Days MAE (10d) | CPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned LightGBM (Selected)** | **33.44** | **52.95** | 66.92 | 32.36 | **35.41** | 3.55s |
| Chronos-Bolt (`small`, Zero-Shot) | 36.46 | 58.11 | **64.60** | **32.26** | 44.10 | 0.44s |
| Prophet (Daily Waves + Weather) | 58.03 | 94.88 | 118.44 | 53.91 | 65.52 | 1.99s |
| Same Hour Last Week (Baseline) | 62.88 | 110.18 | 116.94 | 47.25 | 91.24 | 0.01s |

> Zero-shot `Chronos-Bolt` matches `LightGBM` on calm dry days (`32.26` vs. `32.36` MAE) but jumps to `44.10` MAE during rain and holidays because it ignores weather and calendar flags. `Tuned LightGBM` holds `35.41` MAE on unusual days, completes fit + 28-day inference in `3.55s`, and drives exact TreeSHAP explanations. Total end-to-end CPU pipeline time (leakage audit + multi-fold Oct–Nov CV tuning + conformal calibration + all 4 models + ablations + explanations): **`81.63s`** (limit: `600s`).

---

## Dashboard Visual Tour (All 4 Tabs)

### 1. Daily Forecast, Rebalancing & Explanations (`Tab 1`)
Pick any date via quick scenario buttons (`Normal`, `Rainy`, `Holiday`, `Storm`) or the date picker, inspect forecast vs. actual curves with 80% uncertainty bands, view Top-3 peak hours, download a shift dispatch CSV, and read day- and peak-hour drivers in plain English. *(A collapsed **Post-day error & failure diagnostic** expander at the bottom separates overnight weather misses from holiday-week closures during review.)*

| Hourly Fan Chart, Top-3 Peaks & Truck Dispatch | Day & Peak-Hour Plain-Language Explanations |
| :---: | :---: |
| ![24-hour predicted versus actual chart with 80% range, Top-3 peak markers, peak table, and Two-Wave Commuter rebalancing strategy](assets/screenshots/02_tab1_chart_peaks_rebalancing.png) | ![Day-level summary, quantified horizontal driver chart, plain-language bullets, and Top-3 peak-hour explanation cards](assets/screenshots/03_tab1_explainability_drivers.png) |

---

### 2. Multi-Model Benchmarking, Regime Breakdown & CV Tuning (`Tab 2`)
Side-by-side comparison across all four model families, weather-regime sensitivity (`Persistence` → `Forecast` → `Oracle`), Normal vs. Unusual Days accuracy breakdown, selection justification, and filterable Oct–Nov 2012 cross-validation tuning results (`180-day` recency half-life for `+67%` YoY growth, workday lags, balanced depth, and Poisson count regression).

![4-model benchmark table, CPU runtime verification, grouped error comparison, and LightGBM weather sensitivity chart](assets/screenshots/04_tab2_model_comparison_weather.png)

| Normal vs. Unusual Days & Selection Rationale | Pre-Test Rolling CV Tuning Log (`Oct–Nov 2012`) |
| :---: | :---: |
| ![Accuracy split across 18 normal days vs 10 holiday and precipitation days alongside Tuned LightGBM selection rationale](assets/screenshots/05_tab2_regime_breakdown_rationale.png) | ![Filterable cross-validation tuning log covering training window recency, feature/lag sets, and tree depth](assets/screenshots/06_tab2_cv_tuning_results.png) |

---

### 3. Live Counterfactual Verification & Leakage Audit (`Tab 3`)
Test explanations live by overriding sky conditions, temperature (`-10°C` to `+10°C`), or holiday flags and watching LightGBM's hourly forecast curve react immediately—paired with the automated 28-day audit table confirming `0.0001` max additivity error, `0` raw jargon leaks, and `100.0%` directional concordance.

| Live Interactive Counterfactual Verifier | 28-Day Automated Faithfulness Audit & Footer |
| :---: | :---: |
| ![Counterfactual sky override reducing Dec 12 forecast by 1,987 bikes with updated live curve comparison](assets/screenshots/07_tab3_live_counterfactual.png) | ![28-day audit summary metrics showing 0.0001 additivity error, 0 leaks, 100% concordance, PASSED leakage check, and navigation footer](assets/screenshots/08_tab3_audit_and_footer.png) |

---

### 4. Custom Feature Predictor & Batch Excel Scoring (`Tab 4`)
Score arbitrary custom hours manually—switching seamlessly between physical units (`°C`, `%`, `km/h`) and normalized UCI scale (`[0–1]`) with optional overrides across all `39` model features—or upload an `.xlsx` spreadsheet of test features and download a formatted 2-sheet `.xlsx` workbook (`Predictions` + `Summary_and_Audit`).

| Manual Feature Input Form (`39` Causal Features) | Live Single-Hour Forecast & Plain-Language Drivers |
| :---: | :---: |
| ![Manual prediction form with quick scenario loaders, unit toggle, weather/lag inputs, and expandable 39-feature overrides](assets/screenshots/09_tab4_manual_input_form.png) | ![Single-hour prediction metrics (631 bikes at 8 AM), High confidence banner, and TreeSHAP driver bar chart](assets/screenshots/10_tab4_manual_prediction_drivers.png) |

![Batch Excel prediction workflow showing sample template downloads, xlsx file uploader, weather scale selector, and footer](assets/screenshots/11_tab4_batch_excel_workflow.png)

---

## Project Structure

```text
├── archive/                       # UCI Bike Sharing raw CSVs (hour.csv, day.csv, Readme.txt)
├── artifacts/                     # Precomputed predictions, metrics, tuning logs, SHAP bundle
├── assets/
│   └── screenshots/               # Dashboard screenshots (01..11) referenced in README
├── src/
│   ├── config.py                  # Paths, splits, physical scaling, plain-language maps
│   ├── data_loader.py             # Continuous 1h grid loader & day.csv sum validation
│   ├── weather_forecast.py        # 3-regime weather layer (forecast, persistence, oracle)
│   ├── features.py                # Strictly causal D-1 23:00 feature engineering + concept map
│   ├── leakage_audit.py           # Automated future-perturbation invariance tests
│   ├── models/                    # Baseline, Prophet, Chronos-Bolt, LightGBM + quantiles
│   ├── tuning.py                  # Pre-test rolling CV ablations (Oct-Nov 2012)
│   ├── evaluate.py                # Rolling 28-day metrics & Normal/Unusual regime breakdown
│   ├── explainability.py          # Model-faithful NLG + batch counterfactual verification
│   ├── uncertainty.py             # Conformal spread scaling & OOD/holiday rarity detector
│   ├── recommendations.py         # Shift-ready fleet rebalancing guidance
│   ├── custom_predict.py          # Manual feature inference & Excel (.xlsx) batch export
│   └── run_pipeline.py            # Full reproducible CLI runner
├── tests/                         # Pytest suite (leakage, explainability, custom Excel, AppTest)
├── app.py                         # Streamlit + Apache ECharts operator planning dashboard
├── pyproject.toml                 # Dependencies & Ruff/Pytest settings
├── requirements.txt               # Pip-compatible dependency list
└── .pre-commit-config.yaml        # Ruff lint/format, file checks, and leakage unit hook
```

---

## Setup & Run Instructions

### 1. Install Dependencies (`uv` recommended, or `pip`)
Using `uv`:
```bash
uv venv --python 3.12 .venv
uv sync
```
Or using `pip` (Python 3.12 recommended):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Operator Web App
Try the live deployed app directly at **[https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)**, or launch locally (precomputed artifacts are included in `artifacts/`, so it starts immediately):
```bash
uv run streamlit run app.py
```
*(Or `.venv/bin/streamlit run app.py`)*

### 3. Reproduce the Full Training, Tuning & Validation Pipeline
Re-runs leakage audits, pre-test rolling CV tuning, all 4 models, weather & regime ablations, TreeSHAP explanations, and counterfactual validation from scratch:
```bash
uv run python -m src.run_pipeline
```
*(First run downloads `amazon/chronos-bolt-small` weights from HuggingFace Hub and caches them locally.)*

### 4. Run Automated Tests & Pre-Commit Checks
```bash
uv run pytest -v tests/
uv run pre-commit run --all-files
```

---

## Demo Video
- **Demo Video Link**: `[Add Unlisted Loom / YouTube Link or MP4 Filename Here Before Submission]`
