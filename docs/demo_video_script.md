# Demo Video Recording Script (Timed: ~4 Minutes 30 Seconds)

**Format rules**: Keep total recording strictly **between 3:00 and 5:00 minutes** (aim for **4:25**). Record the running Streamlit app (locally via `uv run streamlit run app.py` or on the live deployment at [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/)) with voice-over—no slides. Read [dashboard_and_code_walkthrough.md](dashboard_and_code_walkthrough.md) beforehand for deeper Q&A context.

---

## Pre-Recording Setup
1. Launch app locally (`uv run streamlit run app.py`) or open [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/).
2. Maximize browser window at 1080p so sidebar controls, ECharts charts, and tables read cleanly.
3. Begin on **Tab 1 (`Daily forecast & explanations`)** with **`Tuned LightGBM (Recommended)`** selected.

---

## Timed Recording Script (Covers All 6 Required Segments + Dashboard Features)

### 1. Normal Day Walkthrough (0:00 – 0:55)
- **Actions**: Click sidebar preset **`Normal (Dec 12)`**. Point cursor over the 4 KPI cards, green Confidence banner, interactive 24-hour fan chart, Top-3 Peak table, rebalancing recommendation + CSV export button, and plain-language explanation cards.
- **Voice-over**:
  > *"This is our Bike-Share Demand Planner, designed as if an operations manager runs it at 11 PM tonight to schedule tomorrow's rebalancing trucks. On a normal Wednesday like December 12, Tuned LightGBM forecasts 5,659 total rentals against 5,319 actual, with a green High Confidence badge. On the 24-hour chart, the shaded band shows the 80% uncertainty range and pins mark our Top 3 predicted peaks—8 AM at 653 bikes, 6 PM at 585, and 5 PM at 550—matching the peak table below. In the explanation panel, operators see exact rental impacts in plain English with zero technical variable names: softer recent momentum (-460 rentals) and cooler temperatures (-271 rentals) compared with typical Wednesdays. On the right, the tool turns that curve into a Two-Wave Commuter Rebalancing shift plan with a one-click CSV dispatch sheet download."*

### 2. Model Switch to Baseline (0:55 – 1:40)
- **Actions**: Open **Forecasting model** dropdown in the sidebar and select **`Same Hour Last Week (Baseline)`**. Pause 2 seconds so the KPI, chart, and explanation visibly shift. Then switch back to **`Tuned LightGBM (Recommended)`**.
- **Voice-over**:
  > *"When I switch the model selector to the Same Hour Last Week Baseline, every panel updates to reflect how that simpler rule actually works. Our 28-day test error nearly doubles from 33.4 MAE to 62.9 MAE—and RMSE jumps from 53.0 to 110.2. Notice the explanation text also updates: it states plainly that it copied December 5 hour-for-hour without adjusting for tomorrow's temperature, rain, or schedule. Let's switch back to Tuned LightGBM."*

### 3. Unusual / Holiday & Storm Days + Failure Explanation (1:40 – 2:35)
- **Actions**: Click **`Holiday (Dec 25)`**, highlight the red **Low Confidence** banner and peak shifts, then click **`Storm (Dec 26)`** and briefly open the **`Post-day error & failure diagnostic`** expander at the bottom of Tab 1.
- **Voice-over**:
  > *"Operations teams need honest warnings when conditions are rare. On Christmas Day, December 25, the banner turns red for Low Confidence and explains why: public holidays are under 3% of historical days, winter holidays drop far more than summer ones, and rain is also expected. Clicking December 26—a post-holiday winter storm with just 441 actual rentals—the model flags both holiday-adjacent slowdowns and 12+ hours of precipitation, shifting advice to Low-Volume Standby at transit stations. If a reviewer asks why the model still predicted 1,264 vs 441 actual, opening our Post-Day Diagnostic separates +385 bikes from overnight storm-duration surprise and +439 bikes from holiday-week closures even though December 26 is marked as a regular workday in the raw calendar."*

### 4. Model Comparison, Regime Breakdown & Tuning View (2:35 – 3:25)
- **Actions**: Click **Tab 2 (`Model comparison & tuning`)**. Scroll steadily past the 4-model comparison table, CPU runtime badge, Weather Input Sensitivity chart, Normal vs. Unusual Days breakdown, Selection Rationale card, and Pre-Test Tuning table.
- **Voice-over**:
  > *"In Tab 2, we benchmarked four distinct families under identical rolling 24-hour CPU evaluation—completing the entire pipeline from tuning to explanations in ~82 seconds, well below the 10-minute CPU cap. Tuned LightGBM wins overall at 33.44 MAE and 52.95 RMSE. Look at the Normal versus Unusual Days breakdown: zero-shot Chronos-Bolt matches LightGBM on routine days at 32.3 MAE, but drops to 44.1 MAE when holidays or rain hit because it is univariate—whereas weather-aware LightGBM stays steady at 35.4 MAE and beats the baseline's 91.2 MAE by over 60%. Combined with ~3.5-second inference and exact TreeSHAP additivity, LightGBM is the clear winner on accuracy, speed, and simplicity. Below, our Oct–Nov 2012 CV tuning log shows how 180-day recency weighting, worktype-matched lags, balanced tree depth, and Poisson loss each lowered error."*

### 5. Live Explanation Verification (3:25 – 3:55)
- **Actions**: Click **`Rainy (Dec 09)`** in the sidebar (while still noting its `-1,513` rain impact, or open **Tab 3: `Explanation check & leakage audit`**). Set **Sky & precipitation override** to **`Force clear & dry`** and show the Counterfactual metric & dotted curve jump up. Point briefly to the 28-Day Audit (`0.0001` additivity error, `100.0%` concordance).
- **Voice-over**:
  > *"To prove explanations aren't generic canned text, Tab 3 lets us test counterfactuals live. On rainy December 9, where the explanation cited rain and humidity for roughly -1,513 rentals, forcing the sky forecast to Clear & Dry makes LightGBM's live prediction jump up by +1,555 bikes—matching both the direction and scale claimed. Across all 28 test days, automated checks confirm near-zero additivity error, zero raw feature jargon, and 100% counterfactual concordance."*

### 6. 30-Second Leakage Statement (3:55 – 4:30)
- **Actions**: Keep Tab 3 visible showing the **`Zero-leakage audit: PASSED`** metric and Tab 2 weather sensitivity numbers if desired.
- **Voice-over**:
  > *"Finally, on data leakage: predicting day D from 11 PM on day D-1, we reindexed omitted zero-rental hours so 24-hour and 168-hour lags never misalign, banned all sub-24-hour lags and day-D casual/registered splits, and proved bit-for-bit invariance when future targets are perturbed. Because operators don't know exact hourly station weather a day ahead, we dropped ground-truth `atemp` and simulated imperfect 3-hour smoothed day-ahead forecasts—while also reporting strictly historical persistence weather at 42.2 MAE and oracle weather at 30.8 MAE."*
