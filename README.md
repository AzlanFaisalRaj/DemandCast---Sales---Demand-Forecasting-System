# DemandCast: Sales & Demand Forecasting

Forecasts the next 4 to 12 weeks of daily sales per store and item, with a calibrated 80% prediction interval, the effect of a planned promotion, and a suggested order quantity, so a manager can order the right amount of stock.

**Live demo:** [Open the dashboard](https://demandcast---sales---demand-forecasting-system-cha7gywhbbtepcb.streamlit.app/)

**Demo video:** [Watch on YouTube](https://youtu.be/5qoV4dNMrHM)

![Dashboard](assets/dashboard.png)

## Problem

Over-ordering ties up money, under-ordering loses sales. DemandCast predicts demand per store-item so the order can be sized from the forecast instead of a guess.

## Dataset

[Store Item Demand Forecasting Dataset](https://www.kaggle.com/datasets/dhrubangtalukdar/store-item-demand-forecasting-dataset) on Kaggle, file `retail_sales.csv`: 50 stores x 50 items x 1,826 days (2019-01-01 to 2023-12-31), columns `date, store_id, item_id, sales, price, promo, weekday, month`. No missing values. The data is synthetic (the dataset page says so).

**Why this dataset and not Store Item Demand (competition), Rossmann or M5:** it has daily store x item sales with price and promo columns and five full years, which is what the yearly seasonality and the promo effect need, and it is small enough to model on a laptop. The trade-off is that it has no product categories (M5 would have allowed true "error by category") and it is synthetic.

The full file is about 195 MB, so the project uses a **100-series subset** (stores 1-10 x items 1-10, 182,600 rows) saved as `data/sample.parquet`. The dataset only has IDs; the store and item names in the dashboard are demo labels from `data/labels.json`. Because there is no category column, "error by category" uses sales-volume tiers (items ranked by 2019-2021 sales).

## Approach

| Step | What was done |
|---|---|
| EDA | Trend (sales grow every year), weekly seasonality (Mon-Wed high, weekend low), yearly seasonality (Mar-Apr peak, Sep-Oct low), promo uplift, decomposition, ADF test, ACF/PACF |
| Validation | Walk-forward only: 5 folds x 56-day horizon, train always before test, no random split. Every model runs on the same folds and the same 100 series |
| Baselines | Naive and seasonal-naive (last 7 days repeated, built from each fold's training data) |
| Statistical models | SARIMA(1,1,1)(1,1,1,7); Prophet with and without Ramadan/Eid holidays and a promo regressor |
| ML | One global LightGBM on all series: lags >= horizon (56, 63, 70, 364), rolling mean/std shifted by the horizon, calendar, holiday flags, promo, price |
| Intervals | LightGBM quantile models (P10, P50, P90), then conformal calibration on earlier backtest folds |
| Leakage control | Every sales-based feature is at least `horizon` days old; `tests/test_leakage.py` changes future sales and checks that past features do not move |
| Promo and price | Backtested twice: with the real promo flag (plan known) and with promo = 0 at the regular price (no plan). See below |
| Forecast | Direct 84-day forecast (no recursion) in two scenarios (promo off, promo on); the dashboard builds any planned promo calendar from them |
| App | Streamlit dashboard reading pre-computed forecasts |

## Results

Backtest: 56-day horizon, 5 folds, the same **100 series** for every model (500 series-fold results per model). WAPE is the primary metric (lower is better).

| Model | MAE | MAPE % | sMAPE % | WAPE % | WAPE vs seasonal-naive |
|---|---|---|---|---|---|
| **LightGBM** (promo plan known) | 2.75 | 10.72 | 10.41 | **9.89** | 55.8% lower |
| Prophet + holidays + promo (plan known) | 2.89 | 11.59 | 10.58 | 10.27 | 54.1% lower |
| **LightGBM, promo = 0 in test** (no plan) | 4.16 | 13.42 | 13.88 | **13.79** | 38.4% lower |
| Prophet + holidays + promo, promo = 0 in test | 4.00 | 13.64 | 13.31 | 13.32 | 40.5% lower |
| Prophet | 4.35 | 15.23 | 14.17 | 14.25 | 36.4% lower |
| SARIMA | 6.39 | 21.57 | 19.55 | 19.79 | 11.6% lower |
| Seasonal-naive (baseline) | 7.00 | 23.85 | 21.64 | 22.38 | - |
| Naive | 8.50 | 25.87 | 27.36 | 26.09 | 16.6% higher |

Full table with interval coverage and width: `results/final_model_comparison.csv`.

**Why WAPE is the primary metric:** MAPE divides by the actual value, so it explodes on low-volume days and is undefined on zero-sales days (here the denominator is floored at 1). WAPE is total absolute error over total sales, which weights busy days more and answers "what share of the units did we miss".

### Promo plan known or not (important)

The first LightGBM and Prophet rows are given the **real promo flag of every test day**. That is only valid if the promo calendar is known in advance. The rows marked "promo = 0 in test" use the same fitted models with promo switched off on every test day, which is what a manager gets without a plan: LightGBM error rises from 9.89% to 13.79% WAPE. Every model still beats seasonal-naive.

The dashboard takes a **planned promo calendar** as input (sidebar, "Days with a promotion"), so its forecast is made under the "plan known" condition for the days you enter, and under "no promotion" for the rest. The effect of a promotion plan is shown as a what-if (units and % vs no promotion).

**Price needed the same care.** In this data price is exactly 0.8 x the regular price on promo days, so price carries the promo flag. Setting promo = 0 but keeping the real price would still leak the plan, and "last observed price" is a discounted price for the 8 series whose last day was a promo day. Both the no-plan backtest rows and the live forecast therefore use the **regular price** (last non-promo price), and the promo scenario uses regular price x the promo ratio learned from history (`src/scenarios.py`, covered by tests). For the live forecast the change moved those 8 series by at most 0.2 units a day.

### Additional checks

- **84-day horizon** (used for the dashboard forecast, 5 folds, 100 series): LightGBM WAPE 9.98% with a known plan, 13.98% without.
- **Prediction interval:** the raw LightGBM 80% interval covered 76.0% of actuals (56-day) and 74.5% (84-day). Conformal calibration (widen P10/P90 by the offset learned on earlier folds only) gives, in the time-ordered check on folds 2 to 5, coverage **76.8% to 82.3%** (56-day) and **74.8% to 81.5%** (84-day), at about 16% wider intervals (`results/interval_calibration.csv`). The dashboard uses the calibrated interval (offset 0.53 units, `results/calibration.json`). Interval coverage of the other models is in the comparison table (SARIMA 77.5%, Prophet 85.3%, Prophet + promo 78.3%).
- **Prophet ablation** (100 series): Prophet with promo only (no holidays) scores WAPE 10.23% vs 10.27% with Ramadan/Eid holidays added. The gain over plain Prophet (14.25%) comes from the **promo regressor, not from the holidays**.
- **Ramadan/Eid:** included as features, but `is_ramadan` and `is_eid` have near-zero importance in LightGBM and no measurable benefit in Prophet on this dataset. On real Pakistani retail data I would validate them by comparing the two weeks before Eid with the same two weeks a year earlier (aligned by Eid date, not calendar date), and by checking whether adding the holiday features lowers WAPE in the Eid and Ramadan folds of the walk-forward backtest.
- **Bias:** the 84-day LightGBM forecast is about 4.6% too low in every fold (sales grow over time and the lags are 84+ days old; trees do not extrapolate a trend). The order quantity corrects this with a measured factor (see below). A better long-term fix is to forecast sales relative to a recent level.

Error by volume tier (WAPE %, 100 series, 20 series per tier):

| Model | VeryLow | Low | Mid | High | VeryHigh |
|---|---|---|---|---|---|
| LightGBM (plan known) | 17.45 | 11.98 | 7.38 | 6.45 | 6.19 |
| LightGBM, promo = 0 in test | 20.83 | 15.82 | 11.30 | 10.54 | 10.44 |
| Seasonal-naive | 30.20 | 24.53 | 19.20 | 18.81 | 19.17 |

Low-volume items are hardest for every model. All eight models: `results/error_by_volume_group.csv`.

![WAPE comparison](assets/model_comparison_wape.png)
![Error by volume group](assets/volume_group_heatmap.png)
![Forecast example](assets/forecast_example.png)
![Feature importance](assets/feature_importance.png)
![Prophet components](assets/prophet_components.png)

## Order quantity

```
order = max(0, bias x sum(P50) + z x sqrt(sum of daily variances) - stock on hand)
daily variance = ((upper - lower) / 2.563)^2        # 80% interval width -> standard deviation
```

summed over the lead time plus the review period, with `z` from the chosen service level (80%, 90% or 95%). The old rule (sum of daily P90) assumed every day is a high day at the same time. Both rules were checked on backtest cover periods of 21 days (14 lead + 7 review), 1,600 series-periods, with the bias learned from earlier folds only:

| Rule | Share of periods where demand was covered | Extra stock vs real demand |
|---|---|---|
| Old: sum of daily P90 | 98.1% | +7.9% |
| Formula without bias correction, 90% | 33.3% | -1.4% |
| **Current rule, 90% service level** | **91.4%** | **+3.3%** |
| Current rule, 80% | 81.8% | +2.3% |
| Current rule, 95% | 95.4% | +4.2% |

The textbook formula fails on its own because the model runs about 4.6% low (`bias` = 1.046, the median actual/forecast over backtest cover periods). With the bias corrected, the service level you pick is close to what you get, also for 7 and 42 day covers (`results/order_rule_check.csv`). It assumes daily errors are independent; the check above is the evidence that this is acceptable once the bias is fixed.

## How to run

Dashboard only:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Full reproduction:

```bash
pip install -r requirements-dev.txt
# put retail_sales.csv into data/raw/ and run notebooks/01_demandcast_full_pipeline.ipynb
python -m scripts.run_stat_models    # Naive, SARIMA, Prophet variants, 100 series (about 12 min, resumable)
python -m scripts.run_backtest       # LightGBM backtest, comparison, calibration, order rule check
python -m scripts.make_forecasts     # 84-day forecasts -> data/forecasts.parquet
pytest -q                            # leakage, scenario, calibration and order tests
```

Deploy: Streamlit Community Cloud, main file `app/app.py`. The dashboard needs only `requirements.txt`; the raw CSV is not required.

## Repository layout

```
demandcast/
├── app/app.py                  Streamlit dashboard (promo plan, what-if, order quantity)
├── src/                        reusable code: metrics, folds and baselines, features, holidays, scenarios,
│                               LightGBM, stat_models (SARIMA/Prophet), calibration, orders, forecast
├── scripts/                    run_stat_models, run_backtest, make_forecasts
├── tests/                      test_leakage.py (leakage, folds, metrics), test_scenarios_orders.py
├── notebooks/                  01_demandcast_full_pipeline.ipynb: one executed notebook with EDA,
│                               baselines, SARIMA, Prophet, LightGBM, evaluation and the review fixes
├── data/                       sample.parquet, forecasts.parquet, labels.json (raw CSV is git-ignored)
├── results/                    backtest, comparison, calibration and order rule tables
├── assets/                     figures used in this README
├── requirements.txt            dashboard dependencies
└── requirements-dev.txt        modelling dependencies
```

## Limitations

- The data is synthetic. Results show the method works here, not that it will work on a real retailer.
- Only 100 of 2,500 store-item series are modelled (stores 1-10 x items 1-10); the volume tiers have 2 items each in 10 stores.
- SARIMA uses one fixed order for all series. SARIMA, plain Prophet and the baselines have no promo input, so the comparison mixes models with and without promo information; the "promo = 0 in test" rows are the like-for-like no-plan comparison.
- The dashboard forecast assumes the promo plan entered is followed and that price stays at the regular price (promo days at the usual discount). A different discount depth is not modelled.
- The 84-day forecast runs about 4.6% low (growth not extrapolated). The interval is calibrated for this; the order quantity applies the bias factor; the plain "expected sales" line does not.
- Daily errors are correlated, so a weekly total is less certain than the sum of the daily bands suggests (the weekly table in the dashboard is a conservative range, not a calibrated interval).
- Volume tiers are not product categories, and store/item names are demo labels (the data has only IDs).
- Ramadan/Eid dates are approximate (+-1 day).
- Order quantity ignores holding cost, stockout cost and minimum order sizes.
- No hierarchical forecasting (store to region) was built; the promo what-if bonus is in the dashboard.

## Author

Azlan, Lahore. [Portfolio](https://azlanfaisalraj.github.io/My-portfolio/) | [GitHub](https://github.com/AzlanFaisalRaj)
