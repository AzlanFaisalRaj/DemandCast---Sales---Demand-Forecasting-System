# DemandCast: Sales & Demand Forecasting

Forecasts the next 4-12 weeks of daily sales per store and item, with an 80% prediction interval and a suggested order quantity, so a manager can order the right amount of stock.

**Live demo:** [Open the dashboard](https://demandcast---sales---demand-forecasting-system-cha7gywhbbtepcb.streamlit.app/)

**Demo video:** [Watch on YouTube](https://youtu.be/5qoV4dNMrHM)

![Dashboard](assets/dashboard.png)


## Problem

Over-ordering ties up money, under-ordering loses sales. DemandCast predicts demand per store-item so the order can be sized from the forecast instead of a guess.

## Dataset

`retail_sales.csv` (Kaggle download, _add the link_): 50 stores x 50 items x 1,826 days (2019-01-01 to 2023-12-31), columns `date, store_id, item_id, sales, price, promo, weekday, month`. No missing values.

The full file is about 195 MB, so the project uses a **100-series subset** (stores 1-10 x items 1-10, 182,600 rows) saved as `data/sample.parquet`. The dataset only has IDs; the store and item names in the dashboard are demo labels from `data/labels.json`. There is **no category column**, so "error by category" uses sales-volume tiers (items ranked by 2019-2021 sales) instead.

## Approach

| Step | What was done |
|---|---|
| EDA | Trend (sales grow every year), weekly seasonality (Mon-Wed high, weekend low), yearly seasonality (Mar-Apr peak, Sep-Oct low), promo uplift, decomposition, ADF test, ACF/PACF |
| Validation | Walk-forward only: 5 folds x 56-day horizon, train always before test, no random split. Every model runs on the same folds |
| Baselines | Naive and seasonal-naive (last 7 days repeated, built from each fold's training data) |
| Statistical models | SARIMA(1,1,1)(1,1,1,7); Prophet with and without Ramadan/Eid holidays and a promo regressor |
| ML | One global LightGBM on all series: lags >= horizon (56, 63, 70, 364), rolling mean/std shifted by the horizon, calendar, holiday flags, promo, price |
| Intervals | LightGBM quantile models (P10, P50, P90) |
| Leakage control | Every sales-based feature is at least `horizon` days old; `tests/test_leakage.py` changes future sales and checks that past features do not move |
| Forecast | Direct 84-day forecast (no recursion), assumes no promotion and the last observed price |
| App | Streamlit dashboard reading pre-computed forecasts |

## Results

Backtest: 56-day horizon, 5 folds, same 10 series (store_1, items 1-10) for every model. WAPE is the primary metric (lower is better).

| Model | MAE | sMAPE % | WAPE % | WAPE vs seasonal-naive |
|---|---|---|---|---|
| **LightGBM** | 2.75 | 11.14 | **10.52** | 54.6% lower |
| Prophet + holidays + promo | 2.88 | 11.25 | 10.85 | 53.2% lower |
| Prophet | 4.23 | 14.68 | 14.67 | 36.8% lower |
| SARIMA | 6.13 | 19.70 | 19.98 | 13.9% lower |
| Seasonal-naive (baseline) | 6.90 | 22.84 | 23.20 | - |
| Naive | 7.75 | 26.85 | 25.80 | 11.2% higher |

Additional checks:

- **LightGBM on all 100 series:** WAPE 9.89% vs 22.38% for seasonal-naive.
- **84-day horizon** (used for the dashboard forecast, 3 folds, 100 series): WAPE 10.39%.
- **Prediction interval:** the LightGBM 80% interval covered 76.1% of actuals (target 80%), so it is slightly too narrow. SARIMA and Prophet interval coverage was not measured.
- **Prophet ablation:** Prophet with promo only (no holidays) scores WAPE 10.81%, the same as with holidays (10.85%). The gain from 14.67% to about 10.8% comes from the **promo regressor, not from the holidays**.
- **Ramadan/Eid:** included as features, but `is_ramadan` and `is_eid` have near-zero importance in LightGBM and a small effect in Prophet. No measurable benefit on this dataset.

Error by volume tier (WAPE %, same 10 series):

| Model | VeryLow | Low | Mid | High | VeryHigh |
|---|---|---|---|---|---|
| LightGBM | 18.94 | 12.94 | 7.66 | 6.69 | 6.40 |
| Seasonal-naive | 31.89 | 24.80 | 20.78 | 19.42 | 19.14 |

Low-volume items are hardest for every model.

![WAPE comparison](assets/model_comparison_wape.png)
![Error by volume group](assets/volume_group_heatmap.png)
![Forecast example](assets/forecast_example.png)
![Feature importance](assets/feature_importance.png)
![Prophet components](assets/prophet_components.png)

## Order quantity

`order = max(0, sum of daily P90 forecast over (lead time + review period) - current stock)`

P90 acts as the safety buffer. Summing daily P90 values is conservative (it assumes every day is a high day at once).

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
python -m scripts.run_backtest       # LightGBM backtest + final comparison tables
python -m scripts.make_forecasts     # 84-day forecasts -> data/forecasts.parquet
python -m scripts.prophet_ablation   # holiday ablation
pytest -q                            # leakage and metric tests
```

Deploy: Streamlit Community Cloud, main file `app/app.py`. The dashboard needs only `requirements.txt`; the raw CSV is not required.

## Run it yourself

```bash
git clone https://github.com/AzlanFaisalRaj/DemandCast---Sales---Demand-Forecasting-System.git
cd DemandCast---Sales---Demand-Forecasting-System

python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

The dashboard opens at `http://localhost:8501`. It reads the pre-computed files in `data/` and `results/`, so the raw CSV is not needed. To rebuild everything (backtests, forecasts, tests), see **How to run** above.

## About the author

I'm Azlan, an AI/ML engineer and Python developer based in Lahore, Pakistan. I build practical ML tools and automation, with a focus on small clinics and pharmacies, where stock planning and routine admin eat a lot of time.

This project was built as a Week 4 task of my machine learning internship. It shows how I work: time-based validation, leakage tests, and results reported with their limits.

## Work with me

Need demand or stock forecasting for a shop or pharmacy, or a dashboard like this on your own data? I take freelance projects.

- LinkedIn: www.linkedin.com/in/muhammad-azlan-805b24375
- Portfolio: https://azlanfaisalraj.github.io/My-portfolio/
- Email: azlanfaisal2007@gmail.com

If this repo helped you, a ⭐ on GitHub is appreciated.

## Repository layout

```
demandcast/
├── app/app.py                  Streamlit dashboard
├── src/                        reusable code (metrics, folds, features, holidays, LightGBM, forecast)
├── scripts/                    run_backtest, make_forecasts, prophet_ablation
├── tests/test_leakage.py       leakage, fold and metric tests
├── notebooks/                  EDA, baselines, SARIMA, Prophet, LightGBM, evaluation
├── data/                       sample.parquet, forecasts.parquet, labels.json (raw CSV is git-ignored)
├── results/                    backtest and comparison tables
├── assets/                     figures used in this README
├── requirements.txt            dashboard dependencies
└── requirements-dev.txt        modelling dependencies
```

## Limitations

- The data looks synthetic. Results show the method works here, not that it will work on a real retailer.
- Only 100 of 2,500 store-item series are modelled. SARIMA and Prophet were backtested on 10 series (all store_1) because they are slow, so the volume-tier table has 2 items per tier.
- SARIMA uses one fixed order for all series and has no promo input; plain Prophet and the baselines have no promo input either, so the comparison mixes models with and without promo information.
- Forecasts assume no promotion and the last observed price. A real promo plan will change demand.
- Volume tiers are not product categories, and store/item names are demo labels (the data has only IDs).
- Ramadan/Eid dates are approximate (+-1 day).
- Order quantity ignores holding cost, stockout cost and minimum order sizes.
- No bonus features (hierarchical forecasting, promo what-if) were built.