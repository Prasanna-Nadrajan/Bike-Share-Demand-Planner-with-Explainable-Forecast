# Demo Video Recording Guide (Target: 3.5 to 4.5 Minutes)

Record your screen with voice-over on the running Streamlit app (`uv run streamlit run app.py`). Keep total length strictly under **5 minutes**.

---

## Pre-Recording Checklist
1. Start the app cleanly: `uv run streamlit run app.py`
2. Maximize browser window at 1080p (or zoom to 100%–110% so charts and tables read crisply).
3. Start on **Tab 1 (`Daily Forecast & Explanations`)** with **Tuned LightGBM (Recommended)** selected.

---

## Timed Shot List (6 Required Segments)

### Segment 1 — Normal Day Walkthrough (0:00 – 0:55)
- **Click**: Sidebar button **`Normal Day — Dec 12`** (`2012-12-12`, Wednesday).
- **Show on screen**: Predicted vs. Actual 24-hour chart, 80% uncertainty ribbon, Top 3 Peak Hours table (`8:00 AM`, `6:00 PM`, `5:00 PM`), and the **Confidence Assessment (`High`)** banner.
- **Voice-over**:
  > *"Here is our Bike-Share Demand Planner running rolling 24-hour-ahead forecasts for December 2012, generated as if an operator runs the tool at 11 PM the night before. On a normal Wednesday like December 12, Tuned LightGBM forecasts 5,659 bikes—close to the actual 5,319—with High confidence. Looking at the Top 3 Peak Hours, the model identifies the 8 AM (~653 bikes), 6 PM (~585), and 5 PM (~550) commute waves. In the explanation panel, operators see plain-language drivers quantified in actual rentals: slightly softer recent momentum (-460 rentals) and cooler temperatures (-271 rentals) compared to typical Wednesdays, with a concrete two-wave truck rebalancing schedule."*

### Segment 2 — Model Switch to Baseline (0:55 – 1:40)
- **Click**: Change **Forecasting Model** dropdown to **`Same Hour Last Week (Baseline)`**.
- **Show on screen**: Watch KPI **28-Day Test Error** jump from `33.4 MAE` (`53.0 RMSE`) to `62.9 MAE` (`110.2 RMSE`), watch the hourly curve shift, and read the updated explanation panel.
- **Voice-over**:
  > *"When I switch the model selector to the Same-Hour-Last-Week Baseline, the entire dashboard updates faithfully. The 28-day test MAE nearly doubles from 33.4 to 62.9 rentals per hour, and the explanation updates to describe the baseline's exact behavior—literally copying counts from December 5 without adjusting for weather or schedules."*
- **Click**: Switch back to **`Tuned LightGBM (Recommended)`**.

### Segment 3 — Unusual / Bad-Weather & Holiday Days (1:40 – 2:30)
- **Click**: Sidebar button **`Christmas — Dec 25`** (`2012-12-25`), then **`Storm Day — Dec 26`** (`2012-12-26`) (or **`Rainy Day — Dec 09`**).
- **Show on screen**: Red **`Low Confidence`** banner, uncertainty reasons (only 20 holidays in 2 years + winter holiday behavior + rain/snow + prior-day drop), and **Low-Volume Standby** operator advice.
- **Voice-over**:
  > *"On unusual days, the planner refuses to be overconfident. On Christmas Day (Dec 25), the reliability banner drops to Low Confidence and explains why in plain English: public holidays make up under 3% of historical days, winter holidays drop far sharper than summer ones, and rain is also expected. Switching to Dec 26—a post-holiday winter storm day with just 441 actual rentals—the model warns about both holiday-adjacent behavior and 12+ hours of precipitation, shifting the operator recommendation to low-volume transit standby rather than full commuter trucks."*

### Segment 4 — Model Comparison & Tuning View (2:30 – 3:15)
- **Click**: Open **Tab 2 (`Model Comparison & Tuning`)**.
- **Show on screen**: 4-model comparison table (`Tuned LightGBM`, `Chronos-Bolt`, `Prophet`, `Baseline`), Weather Regime Sensitivity chart (`Persistence` vs `Forecast` vs `Oracle`), and Pre-Test Tuning table.
- **Voice-over**:
  > *"In Model Comparison, we benchmarked four distinct families on CPU under identical rolling 24h evaluation, completing the entire pipeline in ~79 seconds—well inside the 10-minute CPU limit. Tuned LightGBM wins on accuracy (33.44 MAE vs 36.46 for zero-shot Chronos-Bolt, 58.03 for Prophet, and 62.88 for Baseline), runs 28 days of forecasts + explanations in ~3.3 seconds, and yields exact additive TreeSHAP attributions—making it our clear choice on accuracy, speed, and simplicity. Below, our pre-test CV ablations show how 180-day recency weighting, worktype-matched 4-week lags, depth control, and Poisson loss each improved validation error."*

### Segment 5 — Live Explanation Check & Leakage Statement (3:15 – 4:15)
- **Click**: Open **Tab 3 (`Explanation Check & Leakage Audit`)** (while `Storm Day — Dec 26` or `Rainy Day — Dec 09` is active!).
- **Show on screen**: Change **Sky & Precipitation Override** to **`Force Clear & Dry`** (and optionally nudge temperature slider `+6°C`), showing the counterfactual forecast curve jump up immediately, followed by the **28-Day Batch Audit** (`0.0` additivity error, `0` jargon leaks, `100%` counterfactual concordance).
- **Voice-over (Explanation Check)**:
  > *"To prove explanations aren't generic text, Tab 3 lets us test counterfactuals live. On rainy Dec 9, the explanation cites forecasted rain/humidity for roughly -1,513 rentals. When I override the forecast to Clear & Dry right here, LightGBM's forecast actually jumps up by +1,555 rentals—matching both the direction and scale claimed. Across all 28 test days, we achieve 0.0 additivity error and 100% directional concordance."*
- **Voice-over (30-Second Leakage Statement)**:
  > *"Finally, regarding data leakage: predicting day D from an origin of 11 PM on day D-1, we strictly exclude sub-24h lags (`lag_1..lag_23`), exclude day-D `casual`/`registered` splits, and reindex missing zero-rental hours so 24h and 168h lags never misalign. Because real operators lack exact realized hourly weather a day ahead, we drop ground-truth `atemp` and simulate 3-hour-smoothed day-ahead forecasts with calibrated NWP noise—while also benchmarking strictly historical persistence weather (42.2 MAE) and oracle weather (30.8 MAE) for full transparency."*
