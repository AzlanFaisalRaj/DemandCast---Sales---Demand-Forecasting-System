"""Production forecasts: direct multi-day forecast, no recursion.

Features use lags >= horizon, so for every future day all lags already exist
at the forecast origin. Future rows are appended with sales = NaN and go
through the SAME build_features() as the training data (no train/serve skew).
"""
import numpy as np
import pandas as pd

from .features import KEYS, build_features, feature_columns
from .lgbm import fit_model


def make_forecasts(df, flags, horizon=84, n_estimators=None, future_promo=0):
    """Return forecasts with columns store_id, item_id, date, p10, p50, p90, model.

    n_estimators: dict with keys point / p10 / p90 (e.g. from the backtest). If
    None, the LightGBM default of 600 trees is used.
    future_promo: promo flag assumed for the forecast days (0 = no promotion planned).
    """
    cols = feature_columns(horizon)
    n_estimators = n_estimators or {}
    last = pd.to_datetime(df["date"]).max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")

    keys = df[KEYS].drop_duplicates()
    last_price = df.sort_values("date").groupby(KEYS)["price"].last().rename("price").reset_index()
    fut = keys.merge(pd.DataFrame({"date": future_dates}), how="cross").merge(last_price, on=KEYS)
    fut["sales"] = np.nan
    fut["promo"] = future_promo

    full = pd.concat([df[KEYS + ["date", "sales", "promo", "price"]], fut], ignore_index=True)
    feat = build_features(full, flags, horizon)
    train = feat[feat["date"] <= last].dropna(subset=["sales"])
    future = feat[feat["date"] > last].copy()

    models = {
        "p10": fit_model(train[cols], train["sales"], objective="quantile", alpha=0.1, n_estimators=n_estimators.get("p10")),
        "p50": fit_model(train[cols], train["sales"], objective="quantile", alpha=0.5, n_estimators=n_estimators.get("point")),
        "p90": fit_model(train[cols], train["sales"], objective="quantile", alpha=0.9, n_estimators=n_estimators.get("p90")),
    }
    pred = np.column_stack([np.clip(m.predict(future[cols]), 0, None) for m in models.values()])
    pred = np.sort(pred, axis=1)  # fix quantile crossing
    out = future[KEYS + ["date"]].reset_index(drop=True)
    out[["p10", "p50", "p90"]] = pred
    out["store_id"] = out["store_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    out["model"] = "LightGBM"
    return out.sort_values(KEYS + ["date"]).reset_index(drop=True)
