"""Production forecasts: direct multi-day forecast, no recursion.

Features use lags >= horizon, so for every future day all lags already exist
at the forecast origin. Future rows are appended with sales = NaN and go
through the SAME build_features() as the training data (no train/serve skew).

Promo and price are the only inputs that are not known from history. Each future
day's prediction depends only on that day's own promo flag and price (all sales
features are history), so two scenarios are enough to build any promo calendar:
  promo = 0, regular price             (base forecast)
  promo = 1, regular price x promo ratio  (the promo ratio is learned from history)
The dashboard picks the scenario per day from the planned promo calendar.
"""
import numpy as np
import pandas as pd

from .calibration import widen
from .features import KEYS, build_features, feature_columns
from .lgbm import fit_model
from .scenarios import apply_scenario, scenario_table


def make_forecasts(df, flags, horizon=84, n_estimators=None, interval_offset=0.0):
    """Return forecasts, one row per series and future day.

    Columns: store_id, item_id, date, model,
      p10, p50, p90          base forecast (promo = 0), raw model quantiles
      lower, upper           base 80% interval after conformal widening by `interval_offset` units
      promo_p50, promo_lower, promo_upper   same, if the day is on promo

    n_estimators: dict with keys point / p10 / p90 (e.g. from the backtest). If
    None, the LightGBM default of 600 trees is used.
    """
    cols = feature_columns(horizon)
    n_estimators = n_estimators or {}
    last = pd.to_datetime(df["date"]).max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
    table = scenario_table(df, last)

    fut = df[KEYS].drop_duplicates().merge(pd.DataFrame({"date": future_dates}), how="cross")
    fut["sales"], fut["promo"], fut["price"] = np.nan, 0, 0.0  # placeholders, set per scenario below

    full = pd.concat([df[KEYS + ["date", "sales", "promo", "price"]], fut], ignore_index=True)
    feat = build_features(full, flags, horizon)
    train = feat[feat["date"] <= last].dropna(subset=["sales"])
    future = feat[feat["date"] > last].copy()

    models = {
        "p10": fit_model(train[cols], train["sales"], objective="quantile", alpha=0.1, n_estimators=n_estimators.get("p10")),
        "p50": fit_model(train[cols], train["sales"], objective="quantile", alpha=0.5, n_estimators=n_estimators.get("point")),
        "p90": fit_model(train[cols], train["sales"], objective="quantile", alpha=0.9, n_estimators=n_estimators.get("p90")),
    }
    out = future[KEYS + ["date"]].reset_index(drop=True)
    for prefix, scenario in (("", "no_promo"), ("promo_", "promo")):
        fs = apply_scenario(future, table, scenario)
        pred = np.column_stack([np.clip(m.predict(fs[cols]), 0, None) for m in models.values()])
        pred = np.sort(pred, axis=1)  # fix quantile crossing
        lower, upper = widen(pred[:, 0], pred[:, 2], interval_offset)
        if prefix == "":
            out[["p10", "p50", "p90"]] = pred
        out[f"{prefix}p50"] = pred[:, 1]
        out[f"{prefix}lower"], out[f"{prefix}upper"] = lower, upper
    out["store_id"] = out["store_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    out["model"] = "LightGBM"
    cols_out = ["store_id", "item_id", "date", "model", "p10", "p50", "p90", "lower", "upper",
                "promo_p50", "promo_lower", "promo_upper"]
    return out[cols_out].sort_values(KEYS + ["date"]).reset_index(drop=True)
