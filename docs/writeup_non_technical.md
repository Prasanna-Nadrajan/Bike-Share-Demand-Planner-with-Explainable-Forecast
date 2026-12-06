# Plain-English A–Z Project Guide (For Operations & Business Stakeholders)

> **Try the Live Interactive Dashboard:** [https://bike-share-demand-dashboard.streamlit.app/](https://bike-share-demand-dashboard.streamlit.app/) — test any date in December 2012, switch models, and verify explanations live without installing anything.

## 1. What Problem Does This Solve?
Every night, city bike-share dispatchers decide how many bikes to place at residential neighborhoods, transit hubs, offices, and parks before morning riders wake up. If trucks guess wrong, commuters find empty docks at 8:00 AM or full docks with nowhere to park at 5:00 PM.

Because operations crews are not data scientists, a raw prediction number isn't enough—they need to see **what tomorrow looks like hour by hour**, **why demand is expected to rise or fall in plain English**, **when to run truck shifts**, and **when a forecast shouldn't be trusted blindly**.

---

## 2. How the System Works (From Tonight to Tomorrow)
Imagine the planning team opens the dashboard at **11:00 PM tonight** to schedule tomorrow's rebalancing trucks:
1. **What the planner knows**: Tomorrow's calendar (day of week, workday vs. weekend, public holidays, and days right before/after a holiday), exact hourly bike rentals recorded up through 11:00 PM tonight, and tomorrow's weather forecast (expected temperature, rain/snow outlook, humidity, and wind).
2. **What it strictly avoids**: It never peeks at tomorrow's actual ridership or exact final weather measurements that an operator could not know the night before. To stay realistic, we tested the tool using imperfect day-ahead weather forecasts—just like a real city weather service.
3. **How we picked the best forecaster**: Over a held-out 28-day test month (December 4–31, 2012), we compared four approaches:
   - **Copy Last Week ("Same Hour Last Week")**: Simple rule-of-thumb; averages an error of **62.9 bikes per hour** (and misses badly by over **2,100 bikes/day** when rain or holidays hit).
   - **Classical Trend Forecaster (Prophet)**: Understands weekly and seasonal waves, averaging **58.0 bikes/hour** error.
   - **Pretrained AI Time-Series Model (Chronos-Bolt)**: Reads recent ridership sequences and performs great on calm routine days (**32.3 bikes/hour** error), but struggles on storms and holidays (**44.1 bikes/hour** error) because it cannot read weather forecasts or holiday schedules.
   - **Our Chosen Smart Forecaster (Tuned LightGBM)**: Combines recent ridership, workweek vs. weekend history, and tomorrow's weather forecast. It achieved the lowest overall error (**33.4 bikes/hour**, cutting baseline error nearly in half), stays accurate even on stormy/holiday days (**35.4 bikes/hour** error), finishes in ~3.5 seconds on a standard laptop, and directly explains its reasoning in exact bike counts.

---

## 3. Reading the Dashboard & Explanations
- **Daily Forecast Chart & Top-3 Peaks**: Shows the predicted 24-hour curve alongside an 80% expected range and highlights the three busiest hours (for example, 8:00 AM, 5:00 PM, and 6:00 PM on workdays, or midday on weekends) with exact bike counts.
- **Plain-Language Drivers**: Explains *why* tomorrow differs from a typical comparable weekday in real numbers—for instance: *"Projected at 2,692 rentals, about 2,533 lower than a typical Sunday due to forecasted light rain (-1,513 rentals) and cooler temperatures (-275 rentals)."* Zero technical variable names ever appear.
- **Honest Confidence Banner (`High`, `Moderate`, `Low`)**: Signals **High** on routine dry days, **Moderate** during mild showers or breezes, and **Low** on rare events like Christmas Day (only 20 holidays exist in 2 years of history) or extended winter storms—automatically advising crews to hold a standby float van and check 7:00–9:00 AM dock levels.
- **Actionable Shift Advice & Export**: Translates the curve into concrete truck windows (morning commuter staging vs. afternoon reverse rebalancing) and lets dispatchers download a 24-hour CSV shift sheet in one click.

---

## 4. How We Proved the Explanations Are Honest (& Key Limitations)
- **Live & Automated "What-If" Tests**: Instead of showing canned generic text, every number comes directly from the forecasting model. Changing a cited factor—like clearing forecasted rain on December 9—immediately moves the model's live forecast up by **+1,555 bikes**, matching the **-1,513 rain penalty** reported in the text (`100%` directional accuracy across all 28 test days). Switching the model dropdown back to *Copy Last Week* updates the explanation immediately to match that simpler rule.
- **Practical Limitations**: Weather forecasts can still surprise overnight, and special days like Christmas Eve or the day after Christmas behave like holidays even when marked as normal workdays on paper—which is why our confidence indicator flags those days red (`Low`) and our review diagnostic lets managers inspect weather surprises versus holiday-week slowdowns afterward.
