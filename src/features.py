"""Leakage-safe feature engineering for the global LightGBM model.

Rule: every feature built from sales must be at least `horizon` days old.
Then a forecast for any day inside the horizon only needs data that existed
at the forecast origin, and no recursive forecasting is needed.
"""
import pandas as pd

KEYS = ["store_id", "item_id"]


def lag_list(horizon):
    """Lags used for a given horizon: horizon, +7, +14 and same weekday last year."""
    return [horizon, horizon + 7, horizon + 14, 364]


def feature_columns(horizon=56):
    return (
        [f"lag_{l}" for l in lag_list(horizon)]
        + ["roll28_mean", "roll28_std", "dow", "month", "weekofyear", "day",
           "is_ramadan", "is_eid", "promo", "price", "store_id", "item_id"]
    )


def build_features(data, flags, horizon=56):
    """Build features for every row of `data`.

    Needs columns: store_id, item_id, date, sales, promo, price.
    `sales` may be NaN for future rows (used when forecasting).
    All shifts happen inside each store-item series (groupby), never across series.
    """
    lags = lag_list(horizon)
    assert min(lags) >= horizon, "A lag shorter than the horizon leaks the future."

    out = data[KEYS + ["date", "sales", "promo", "price"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(KEYS + ["date"]).reset_index(drop=True)
    grouped = out.groupby(KEYS)["sales"]

    for lag in lags:
        out[f"lag_{lag}"] = grouped.shift(lag)

    # shift first, rolling second: window ends `horizon` days before the target day
    out["roll28_mean"] = grouped.transform(lambda x: x.shift(horizon).rolling(28).mean())
    out["roll28_std"] = grouped.transform(lambda x: x.shift(horizon).rolling(28).std())

    out["dow"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int)
    out["day"] = out["date"].dt.day

    f = flags[["date", "is_ramadan", "is_eid"]].copy()
    f["date"] = pd.to_datetime(f["date"])
    out = out.merge(f, on="date", how="left", validate="many_to_one")
    out[["is_ramadan", "is_eid"]] = out[["is_ramadan", "is_eid"]].fillna(0).astype(int)

    out["store_id"] = out["store_id"].astype("category")
    out["item_id"] = out["item_id"].astype("category")
    return out
