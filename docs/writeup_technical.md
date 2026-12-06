# Technical A–Z Overview & Explanation Methodology

> **Live Interactive Dashboard:** [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)

## 1. Problem, Data Engineering & Leakage Guardrails
We solve rolling 24-hour-ahead hourly bike-rental forecasting on the UCI Bike Sharing dataset (`2011-01-01`–`2012-12-31`), holding out the final 28 days (`2012-12-04`–`2012-12-31`, 670 observed rows) strictly for evaluation. All modeling, tuning, and calibration use only data prior to `2012-12-04`.

Three subtle dataset properties shaped the pipeline (`src/data_loader.py`, `src/features.py`):
1. **Gap-Free Hourly Grid Alignment**: `hour.csv` omits 165 zero-rental hours (`17,379` rows vs. `17,544` calendar hours, verified with zero daily-sum discrepancy against `day.csv`). Reindexing onto a continuous 1-hour grid with `0`-filled counts before computing lags guarantees `lag_24` and `lag_168` never silently misalign across missing hours, while test metrics are evaluated strictly on the 670 observed ground-truth rows.
2. **D-1 `23:00` Forecast-Origin Causality**: Predicting all 24 hours of day $D$ at `23:00` on day $D-1$ prohibits sub-day lags (`lag_1..lag_23`) and day-$D$ `casual`/`registered` splits. All 39 features derive exclusively from known calendar schedules (including `is_day_before_holiday` / `is_day_after_holiday`), historical demand anchored $\le D-1\ 23:00$ (fixed lags $\ge 24\text{h}$, prior-day summary, and `same_hr_same_worktype_4w` averaging the last 4 matching workday/non-workday occurrences), and forecast-time weather.
3. **3-Regime Day-Ahead Weather Handling (`src/weather_forecast.py`)**: Because `hour.csv` logs realized station weather rather than historical NWP forecasts, we drop realized `atemp` and simulate a realistic day-ahead forecast (`forecast` mode: within-day 3-hour smoothing + calibrated daily/block errors + probabilistic $\pm 1$ sky-class drift + Steadman apparent temperature). We benchmark it against strictly historical `persistence` (`42.20` MAE) and offline `oracle` (`30.75` MAE) bounds, and verify zero future leakage via automated target/weather perturbation tests (`src/leakage_audit.py`).

## 2. Multi-Paradigm Benchmarking, Tuning & Selection
Using two 28-day pre-test rolling CV folds (`2012-10-09`–`2012-12-03`), we tuned 6 dimensions (`src/tuning.py`): training window & exponential recency decay (capturing `+67%` 2011→2012 ridership growth, optimal half-life `180d`), feature/lag sets (`61.39` → `49.87` CV MAE), tree depth/leaves (`num_leaves=31, max_depth=7`), loss objective (`Poisson` `48.77` CV MAE beating `L2`/`L1`/`log1p`), Prophet `changepoint_prior_scale` (`0.01`), and Chronos-Bolt context length (`512h`).

| Model Family | Test MAE | Test RMSE | Normal-Day MAE (18d) | Unusual-Day MAE (10d) | CPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned LightGBM (Selected)** | **33.44** | **52.95** | 32.36 | **35.41** | 3.55s |
| Chronos-Bolt (`small`, Zero-Shot) | 36.46 | 58.11 | **32.26** | 44.10 | 0.44s |
| Prophet (Conditional Daily + Weather) | 58.03 | 94.88 | 53.91 | 65.52 | 1.99s |
| Same Hour Last Week (Baseline) | 62.88 | 110.18 | 47.25 | 91.24 | 0.01s |

Total end-to-end CPU pipeline runtime is **`81.63s`** (limit: `600s`). **Tuned LightGBM** is selected on **accuracy** (lowest overall MAE/RMSE and remarkably resilient `35.41` MAE on holidays/rain where univariate Chronos degrades to `44.10`), **speed** (`3.55s` fit+predict), and **simplicity/explainability** (exact TreeSHAP).

## 3. Model-Faithful Explanation, Uncertainty & Validation
- **Comparable-Day Interventional TreeSHAP (`src/explainability.py`)**: Rather than explaining against a global ~189-rental average, we explain hour $(D, h)$ against a pre-test 2012 non-holiday reference cohort $\mathcal{R}(w, h)$ matching weekday $w$ and hour $h$. Under Poisson log-link ($\hat{y} = \exp(z)$), we map log-margin SHAP differences $\phi_j^{\log}(x) - \phi_j^{\log}(r)$ to exact additive bike rentals via the Aumann–Shapley bridge $\Delta_j(x, r) = (\hat{y}(x) - \hat{y}(r)) \cdot \frac{\phi_j^{\log}(x) - \phi_j^{\log}(r)}{z(x) - z(r)}$, guaranteeing exact additivity (`0.0001` max error across all 672 test hours) and sign preservation.
- **Model-Switching Parity & Semantic Guard**: Switching the selector regenerates faithful explanations from the chosen model's own mechanism (7-day copy rule for Baseline, additive components for Prophet, univariate context notice for Chronos-Bolt). All 39 features map into 8 plain-language concepts checked by regex (`0` raw identifier leaks).
- **Uncertainty & Post-Day Failure Diagnostics (`src/uncertainty.py`, `app.py`)**: Combines split-conformal `[q10, q90]` spread scaling (`88.5%` empirical coverage) with training rarity flags (20 holidays / `2.8%` of days, extended precipitation, extreme cold/wind, prior-day shock) into `High`/`Moderate`/`Low` reliability badges. A separate post-hoc diagnostic compares `Forecast` vs. `Oracle` LightGBM vs. `Actual` to isolate **Weather Surprise** from **Behavioral Residual**.
- **Validation**: Batch 28-day counterfactual perturbation achieves **`100.0%` directional concordance** (`28/28` days—e.g., removing forecasted rain on Dec 9 raises LightGBM by `+1,554.7` bikes vs. `-1,513.1` cited), paired with live interactive sliders/overrides in Tab 3.

## 4. Key Limitations
1. **Simulated Weather Forecasts vs. True NWP Archives**: Stationary 3h-smoothed forecast errors approximate Met Office uncertainty but cannot replicate correlated multi-day synoptic front timing misses.
2. **Calendar Quirks & Sparse Winter Holidays**: UCI tags Christmas Eve (`2012-12-24`) and Dec 26 (`2012-12-26`) as regular workdays (`holiday=0`); post-hoc diagnostics confirm `+1,255` and `+439` bikes of overprediction stemmed from unscheduled holiday-week behavioral closures despite exact oracle weather.
3. **TreeSHAP Interaction Allocation**: Additive attribution splits nonlinear weather×rush-hour interactions across participating variables, so single-factor counterfactual totals can differ slightly from additive concept sums.
