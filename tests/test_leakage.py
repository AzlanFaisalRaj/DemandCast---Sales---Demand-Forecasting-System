"""Leakage tests: changing the future must never change past features.

Run:  pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src.backtest import make_folds, seasonal_naive
from src.features import build_features, feature_columns, lag_list
from src.holidays import daily_flags
from src.metrics import mae, smape, wape


def _toy(n_days=500, n_series=3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    rows = []
    for s in range(n_series):
        sales = rng.poisson(30, n_days) + 10 * (dates.dayofweek.values < 3)
        rows.append(pd.DataFrame({"store_id": f"store_{s}", "item_id": "item_1", "date": dates,
                                  "sales": sales, "promo": rng.integers(0, 2, n_days), "price": 10.0}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("horizon", [56, 84])
def test_future_sales_do_not_change_past_features(horizon):
    df, flags = _toy(), daily_flags("2022-01-01", "2024-12-31")
    cutoff = pd.Timestamp("2023-03-01")
    a = build_features(df, flags, horizon)
    b_df = df.copy()
    b_df.loc[b_df["date"] > cutoff, "sales"] = 999_999
    b = build_features(b_df, flags, horizon)
    cols = feature_columns(horizon)
    # rows at or before the cutoff must be identical
    pd.testing.assert_frame_equal(a[a["date"] <= cutoff][cols].reset_index(drop=True),
                                  b[b["date"] <= cutoff][cols].reset_index(drop=True))
    # and rows up to `horizon` days AFTER the cutoff must not see the changed sales either
    win = (a["date"] > cutoff) & (a["date"] <= cutoff + pd.Timedelta(days=horizon))
    pd.testing.assert_frame_equal(a[win][cols].reset_index(drop=True), b[win][cols].reset_index(drop=True))


@pytest.mark.parametrize("horizon", [56, 84])
def test_all_lags_at_least_horizon(horizon):
    assert min(lag_list(horizon)) >= horizon


def test_shift_never_crosses_series():
    df, flags = _toy(), daily_flags("2022-01-01", "2024-12-31")
    feat = build_features(df, flags, 56)
    first_rows = feat.groupby(["store_id", "item_id"], observed=True).head(56)
    assert first_rows["lag_56"].isna().all()


def test_folds_are_time_ordered_and_sized():
    dates = pd.date_range("2019-01-01", "2023-12-31")
    folds = make_folds(dates, horizon=56, n_folds=5)
    assert len(folds) == 5
    for train_end, test_start, test_end in folds:
        assert train_end < test_start
        assert (test_end - test_start).days + 1 == 56
    assert folds[-1][2] == dates[-1]


def test_seasonal_naive_uses_only_training_data():
    train = pd.Series(np.arange(100, dtype=float))
    pred = seasonal_naive(train, 14, m=7)
    assert np.allclose(pred, np.tile(train.iloc[-7:].values, 2))


def test_metrics_zero_safe_and_known_values():
    y, p = np.array([100, 200, 0]), np.array([90, 220, 10])
    assert mae(y, p) == pytest.approx(40 / 3)
    assert wape(y, p) == pytest.approx(40 / 300 * 100)
    assert np.isfinite(smape(y, p))
    assert smape([0, 0], [0, 0]) == 0
