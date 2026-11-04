"""Walk-forward (rolling-origin) backtesting helpers and baseline forecasters."""
import numpy as np
import pandas as pd


def make_folds(dates, horizon=56, n_folds=5):
    """Return [(train_end, test_start, test_end), ...] ordered oldest -> newest.

    Every fold trains on data up to train_end and tests on the next `horizon`
    days. Folds are anchored at the end of the data and move back in steps of
    `horizon`. Time-based only: train is always strictly before test.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(dates).unique()).sort_values()
    if len(dates) < horizon * n_folds + 1:
        raise ValueError("Not enough dates for the requested folds.")
    folds = []
    for offset in range(n_folds - 1, -1, -1):
        test_end_idx = len(dates) - 1 - offset * horizon
        test_start_idx = test_end_idx - horizon + 1
        folds.append((dates[test_start_idx - 1], dates[test_start_idx], dates[test_end_idx]))
    for train_end, test_start, test_end in folds:
        assert train_end < test_start <= test_end
    return folds


def naive(train, h):
    """Repeat the last observed value."""
    return np.repeat(train.iloc[-1], h)


def seasonal_naive(train, h, m=7):
    """Repeat the last `m` days (weekly pattern) for the whole horizon.

    Built from the fold's own training data only. Do NOT replace this with
    series.shift(7) on the full series: that is a one-step baseline, not an
    h-day forecast.
    """
    last_season = train.iloc[-m:].values
    return np.tile(last_season, int(np.ceil(h / m)))[:h]
