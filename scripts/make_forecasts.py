"""Create the 12-week forecasts shown in the dashboard.

Run from the repo root (after scripts.run_backtest):  python -m scripts.make_forecasts
Writes data/forecasts.parquet and assets/forecast_example.png.

Direct 84-day forecast: lags >= 84 days, so no recursive forecasting and the
prediction intervals do not widen artificially after day 56.
Assumptions (also in the README): promo = 0 on all future days, price = last observed price.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.forecast import make_forecasts
from src.holidays import daily_flags

ROOT = Path(__file__).resolve().parent.parent


def main(horizon=84):
    df = pd.read_parquet(ROOT / "data" / "sample.parquet")
    df["date"] = pd.to_datetime(df["date"])
    iters_path = ROOT / "results" / "lgbm_best_iterations_h84.json"
    iters = json.loads(iters_path.read_text()) if iters_path.exists() else None

    fc = make_forecasts(df, daily_flags(), horizon=horizon, n_estimators=iters)
    assert fc.shape[0] == df[["store_id", "item_id"]].drop_duplicates().shape[0] * horizon
    assert fc[["p10", "p50", "p90"]].notna().all().all()
    assert ((fc["p10"] <= fc["p50"]) & (fc["p50"] <= fc["p90"])).all()
    fc.to_parquet(ROOT / "data" / "forecasts.parquet", index=False)
    print("saved", fc.shape, "n_estimators:", iters)

    store, item = "store_1", "item_1"
    hist = df[(df["store_id"] == store) & (df["item_id"] == item)].sort_values("date").tail(90)
    f = fc[(fc["store_id"] == store) & (fc["item_id"] == item)]
    plt.figure(figsize=(14, 6))
    plt.plot(hist["date"], hist["sales"], label="Historical sales")
    plt.plot(f["date"], f["p50"], label="Forecast (P50)")
    plt.fill_between(f["date"], f["p10"], f["p90"], alpha=0.2, label="80% prediction interval")
    plt.axvline(df["date"].max(), linestyle="--", label="Forecast start")
    plt.title(f"{horizon}-day forecast: {store} / {item}")
    plt.xlabel("Date"); plt.ylabel("Sales"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(ROOT / "assets" / "forecast_example.png", dpi=200)


if __name__ == "__main__":
    main()
