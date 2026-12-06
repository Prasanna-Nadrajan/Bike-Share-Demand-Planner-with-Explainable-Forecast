# Explanation Method Write-Up (~1 Page)

> **Live Interactive Dashboard:** [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)

## 1. Goal & Core Principle
City bike-share operations teams make staffing and truck-rebalancing decisions before dawn based on tomorrow's predicted hourly demand. Generic feature-importance plots or ungrounded LLM summaries fail operator trust because they either expose internal variable names (such as `lag_168` or `hum`) or drift away from how the forecasting model actually behaves.

Our explanation layer guarantees **model faithfulness**, **quantified plain-language clarity**, and **honest uncertainty** across all four evaluated forecasters:
- **Selected Model (Tuned Poisson LightGBM)**: Uses **Comparable-Day Interventional TreeSHAP** with exact monotonic link decomposition.
- **Model-Switching Parity**: Switching the UI model selector dynamically regenerates explanations from the chosen model's true internals—exact 7-day-prior rule attribution for the **Same Hour Last Week** baseline, additive component differences (`trend`, `daily`, `holidays`, weather regressors) for **Prophet**, and sequence-history attribution noting omitted weather/holidays for **Chronos-Bolt**.

---

## 2. How Model-Faithful Explanations Are Derived

### Comparable-Day Attribution with Exact Additivity
Standard TreeSHAP explains why an hour differs from the global training mean (~189 rentals across all hours of all days). However, telling an operator that 5:00 PM on a rainy Tuesday has a "+200 time-of-day boost" relative to 3:00 AM obscures why that Tuesday evening is actually *down* compared to a normal Tuesday commute.

Instead, we construct a pre-test reference cohort $\mathcal{R}(w, h)$ of regular (non-holiday) 2012 training hours matching the target day's weekday $w$ and hour $h$. Because our tuned LightGBM uses a Poisson log-link ($\hat{y}(x) = \exp(z(x))$), raw TreeSHAP values $\phi_j^{\log}(x)$ live in log-margin space. To convert them into **exact additive bike-rental contributions** without distorting signs, we apply the closed-form Aumann–Shapley path-integral bridge between tomorrow's hour $x$ and each comparable reference hour $r \in \mathcal{R}(w, h)$:

$$\Delta_j(x, r) = \big(\hat{y}(x) - \hat{y}(r)\big) \cdot \frac{\phi_j^{\log}(x) - \phi_j^{\log}(r)}{z(x) - z(r)}$$

Averaging $\Delta_j(x, r)$ across $r \in \mathcal{R}(w, h)$ guarantees:
1. **Exact rental additivity**: $\sum_{j} \bar{\Delta}_j(x) = \hat{y}(x) - \mathbb{E}_{r}[\hat{y}(r)]$ to machine precision (`0.0` rental discrepancy across all 672 test hours).
2. **Sign preservation**: Because $\exp(\cdot)$ is strictly increasing, $(\hat{y}(x) - \hat{y}(r)) / (z(x) - z(r)) > 0$, preserving each driver's exact positive or negative direction.
3. **Peak-hour two-part clarity**: For each of the top 3 predicted peak hours, we quantify both (a) **within-day lift** above the day's 24-hour average (showing why demand concentrates at that hour) and (b) **comparable-hour shifts** relative to a typical comparable weekday at that hour.

### Semantic Grouping & Zero-Jargon Enforcement
All 39 causal features map exhaustively into 8 operator concepts (*Time-of-day commute rhythm*, *Day-of-week schedule*, *Public holiday & holiday-week schedule*, *Forecasted temperature & comfort*, *Forecasted sky conditions & precipitation*, *Forecasted wind*, *Recent ridership momentum*, and *Seasonal & year-over-year baseline*). An automated regex guard checks every generated string to ensure raw feature identifiers never appear in the UI.

### Honest Uncertainty & Unusual-Day Detection
Every day receives a `High`, `Moderate`, or `Low` reliability assessment combining strictly forecast-time signals:
1. **Split-conformal quantile bands** (`q10`/`q90` scaled by pre-test validation residuals, yielding `88.5%` empirical 80%-interval coverage).
2. **Training-set sparsity flags**: Official holidays (only 20 days / `2.8%` of pre-test history), holiday-adjacent bridge days, extended precipitation (`>= 3h`, `< 9%` of hours), extreme cold (<5th seasonal percentile), or high wind (>95th percentile).
3. **Recent demand shock** (yesterday's total `< 55%` of typical weekday volume) and **model blind spots** (for baseline/univariate models on weather/holiday shifts).

---

## 3. Validation of Explanations
We validated explanation trustworthiness in two ways (`src/explainability.py`, `tests/test_explanations.py`):
1. **Batch 28-Day Audit**:
   - **Exact Additivity**: Maximum discrepancy between summed concept explanations and `(forecast - comparable baseline)` across all 28 test days was **`0.0` rentals**.
   - **Jargon Guard**: **`0` violations** across all 28 days × 4 models.
   - **Counterfactual Perturbation Concordance**: Across all 28 test days, perturbing the primary actionable forecast factor cited (clearing forecasted rain/snow, switching holiday to workday, or warming forecast temperature by `+6°C`) moved LightGBM's actual prediction in the exact claimed direction **`100.0%` of the time (28/28 days)**—for example, clearing forecasted rain on Dec 9 (where rain was cited at `-1,513` rentals) increased LightGBM's forecast by `+1,555` rentals, and on Dec 26 (`-1,166` cited) increased it by `+1,077` rentals.
2. **Live Interactive Verification**: The Streamlit dashboard's *Explanation Check* tab lets operators/reviewers toggle sky conditions, temperature (`±10°C`), and holiday schedule live and observe the real model forecast curve respond immediately.

---

## 4. Limitations
1. **Simulated Day-Ahead Weather vs. Historical NWP Logs**: The UCI dataset only records realized weather (`temp`, `hum`, `windspeed`, `weathersit`, `atemp`). While we drop `atemp` and simulate 3-hour smoothed day-ahead forecasts with calibrated error (and benchmark strictly historical `persistence` weather alongside `oracle`), real numerical weather predictions can exhibit correlated multi-day storm timing biases not captured by stationary error models.
2. **Additive Approximation of Nonlinear Interactions**: TreeSHAP distributes joint interactions (e.g., freezing rain *during* rush hour vs. midnight) across participating features; on compound shock days, removing a single factor counterfactually can differ slightly from its isolated additive attribution.
3. **Calendar Quirks & Sparse Winter Holidays**: In the raw UCI schedule, Christmas Eve (`2012-12-24`) and Dec 26 (`2012-12-26`) are flagged as regular workdays (`holiday=0`) despite severe holiday-week drops (`920` and `441` actual rentals). While `is_day_before_holiday` / `is_day_after_holiday` and `lag_24` capture part of this slowdown and our uncertainty detector flags `Low` confidence, predicting exact human holiday-week behavior from two Decembers remains inherently noisy.
