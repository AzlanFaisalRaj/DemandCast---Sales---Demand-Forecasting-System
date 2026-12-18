"""Create the 12-week forecasts shown in the dashboard.

Run from the repo root (after scripts.run_backtest):  python -m scripts.make_forecasts
Writes data/forecasts.parquet and assets/forecast_example.png.

Direct 84-day forecast: lags >= 84 days, so no recursive forecasting and the
prediction intervals do not widen artificially after day 56.
Two scenarios are stored: promo = 0 (regular price) and promo = 1 (regular price x the
promo ratio from history), so the dashboard can build any planned promo calendar.
The 80% interval is widened by the conformal offset in results/calibration.json.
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
    cal_path = ROOT / "results" / "calibration.json"
    offset = json.loads(cal_path.read_text())["interval_offset_units"] if cal_path.exists() else 0.0

    fc = make_forecasts(df, daily_flags(), horizon=horizon, n_estimators=iters, interval_offset=offset)
    n_series = df[["store_id", "item_id"]].drop_duplicates().shape[0]
    assert fc.shape[0] == n_series * horizon
    num = ["p10", "p50", "p90", "lower", "upper", "promo_p50", "promo_lower", "promo_upper"]
    assert fc[num].notna().all().all()
    assert ((fc["lower"] <= fc["p50"]) & (fc["p50"] <= fc["upper"])).all()
    assert ((fc["promo_lower"] <= fc["promo_p50"]) & (fc["promo_p50"] <= fc["promo_upper"])).all()
    assert (fc["promo_p50"] >= fc["p50"]).mean() > 0.95, "a promotion should raise demand"
    fc.to_parquet(ROOT / "data" / "forecasts.parquet", index=False)
    print("saved", fc.shape, "n_estimators:", iters, "interval offset:", offset)
    print("average promo uplift on P50: %.1f%%" % ((fc["promo_p50"].sum() / fc["p50"].sum() - 1) * 100))

    store, item = "store_1", "item_1"
    hist = df[(df["store_id"] == store) & (df["item_id"] == item)].sort_values("date").tail(90)
    f = fc[(fc["store_id"] == store) & (fc["item_id"] == item)]
    plt.figure(figsize=(14, 6))
    plt.plot(hist["date"], hist["sales"], label="Historical sales")
    plt.plot(f["date"], f["p50"], label="Forecast (P50), no promotion")
    plt.fill_between(f["date"], f["lower"], f["upper"], alpha=0.2, label="80% prediction interval (calibrated)")
    plt.axvline(df["date"].max(), linestyle="--", label="Forecast start")
    plt.title(f"{horizon}-day forecast: {store} / {item}")
    plt.xlabel("Date"); plt.ylabel("Sales"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(ROOT / "assets" / "forecast_example.png", dpi=200)


if __name__ == "__main__":
    main()
