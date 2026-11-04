"""Ablation: how much of 'Prophet + holidays + promo' comes from the holidays?

Fits Prophet with the promo regressor only (no holidays) on the same 10 series and
5 folds as the main comparison, and writes results/prophet_ablation.csv.
Run from the repo root:  python -m scripts.prophet_ablation
"""
import logging
from pathlib import Path

import pandas as pd
from prophet import Prophet

from src.backtest import make_folds
from src.metrics import mae, smape, wape

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parent.parent


def main():
    df = pd.read_parquet(ROOT / "data" / "sample.parquet")
    df["date"] = pd.to_datetime(df["date"])
    folds = make_folds(df["date"], horizon=56, n_folds=5)
    series = pd.read_csv(ROOT / "results" / "day2_all_model_results.csv")[["store", "item"]].drop_duplicates()
    rows = []
    for store, item in series.itertuples(index=False):
        g = df[(df["store_id"] == store) & (df["item_id"] == item)].sort_values("date")
        for fold_no, (train_end, test_start, test_end) in enumerate(folds, start=1):
            tr = g[g["date"] <= train_end].rename(columns={"date": "ds", "sales": "y"})[["ds", "y", "promo"]]
            te = g[(g["date"] >= test_start) & (g["date"] <= test_end)]
            m = Prophet(interval_width=0.8, yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
            m.add_regressor("promo")
            m.fit(tr)
            pred = m.predict(te.rename(columns={"date": "ds"})[["ds", "promo"]])["yhat"].values
            rows.append({"model": "Prophet + promo (no holidays)", "store": store, "item": item, "fold": fold_no,
                         "mae": mae(te["sales"], pred), "smape": smape(te["sales"], pred), "wape": wape(te["sales"], pred)})
        print("done", store, item, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "prophet_ablation.csv", index=False)
    print(out[["mae", "smape", "wape"]].mean().round(2).to_dict())


if __name__ == "__main__":
    main()
