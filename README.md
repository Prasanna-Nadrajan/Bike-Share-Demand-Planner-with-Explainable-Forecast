# Bike-Share Demand Planner with Explainable Forecasts

**Live Interactive Dashboard:** [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)

An end-to-end, leakage-free rolling 24-hour-ahead demand forecasting and operator decision-support tool built on the UCI Bike Sharing dataset (`2011-01-01` to `2012-12-31`).

---

## Key Capabilities
- **Strict Rolling 24-Hour-Ahead Forecasting**: Forecasts all 24 hours of tomorrow ($D$) from an origin of `23:00` on day $D-1$ across the held-out last 28 days (`2012-12-04` to `2012-12-31`).
- **Four Distinct Model Paradigms Compared on CPU**:
  1. **Tuned LightGBM (Selected Model)** — causal calendar, worktype-matched rolling lags, origin state, and day-ahead weather (`33.44 MAE`, `52.95 RMSE`, `3.55s` fit+predict).
  2. **Chronos-Bolt (`amazon/chronos-bolt-small`)** — zero-shot pretrained time-series foundation model on CPU (`36.46 MAE`, `58.11 RMSE`, `0.44s`).
  3. **Prophet** — classical additive decomposition with conditional workday/weekend daily seasonality and weather regressors (`58.03 MAE`, `94.88 RMSE`, `1.99s`).
  4. **Same Hour Last Week (`SeasonalNaive168`)** — simple baseline (`62.88 MAE`, `110.18 RMSE`, `0.01s`).
- **Realistic Day-Ahead Weather & Leakage Guardrails**: Reindexes omitted zero-rental hours onto a continuous 17,544-hour grid, enforces lags $\ge 24\text{h}$, drops realized `atemp` and target splits (`casual`/`registered`), simulates 3-hour-smoothed imperfect day-ahead weather forecasts, and benchmarks against strictly historical `persistence` (`42.20 MAE`) and `oracle` (`30.75 MAE`) weather regimes.
- **Model-Faithful Plain-Language Explanations**: Comparable-day interventional TreeSHAP with exact Aumann–Shapley rental decomposition (`0.0001` max rental additivity error, `0` raw jargon leaks, `100.0%` 28-day counterfactual concordance), dynamic updates on model switch, and calibrated `High` / `Moderate` / `Low` reliability flags.
- **Operational Differentiators**: Normal vs. Unusual Days accuracy breakdown, post-day *Weather Surprise vs. Behavioral Residual* failure diagnostic, one-click shift dispatch CSV export, live interactive counterfactual testing, and interactive **Manual Feature Inference + Batch Excel (`.xlsx`) Prediction Export**.

---

## Model Comparison (28-Day Test Period: Dec 4 – Dec 31, 2012)

| Approach | Overall MAE | Overall RMSE | Normal Days MAE (18d) | Unusual Days MAE (10d) | CPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned LightGBM (Selected)** | **33.44** | **52.95** | 32.36 | **35.41** | 3.55s |
| Chronos-Bolt (Zero-Shot Foundation TS) | 36.46 | 58.11 | **32.26** | 44.10 | 0.44s |
| Prophet (Classical TS + Weather) | 58.03 | 94.88 | 53.91 | 65.52 | 1.99s |
| Same Hour Last Week (Baseline) | 62.88 | 110.18 | 47.25 | 91.24 | 0.01s |

Total end-to-end CPU pipeline time (leakage audit + multi-fold CV tuning + conformal calibration + all 4 models + weather & regime ablations + SHAP explanations + counterfactual checks): **81.63 seconds** (well under the 10-minute / 600s CPU budget).

---

## Project Structure

```text
├── archive/                       # UCI Bike Sharing raw CSVs (hour.csv, day.csv, Readme.txt)
├── artifacts/                     # Precomputed predictions, metrics, tuning logs, SHAP bundle
├── docs/
│   ├── writeup_technical.md             # ~1-page A-Z summary for technical/ML reviewers
│   ├── writeup_non_technical.md         # ~1-page A-Z summary for operations/business stakeholders
│   ├── dashboard_and_code_walkthrough.md # Feature-by-feature Streamlit & code Q&A guide
│   ├── explanation_method_writeup.md    # Focused explanation method reference
│   └── demo_video_script.md             # Timed ~4:30 demo recording script (all 6 segments)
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

## Documentation & Demo Video
- **Technical A–Z Write-Up**: [docs/writeup_technical.md](docs/writeup_technical.md)
- **Non-Technical A–Z Write-Up**: [docs/writeup_non_technical.md](docs/writeup_non_technical.md)
- **Full Dashboard & Code Walkthrough**: [docs/dashboard_and_code_walkthrough.md](docs/dashboard_and_code_walkthrough.md)
- **Demo Video Recording Script**: [docs/demo_video_script.md](docs/demo_video_script.md)
- **Demo Video Link**: `[Add Unlisted Loom / YouTube Link or MP4 Filename Here Before Submission]`
