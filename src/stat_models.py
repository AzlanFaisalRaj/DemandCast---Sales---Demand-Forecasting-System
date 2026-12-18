"""Baselines, SARIMA and Prophet walk-forward backtest (resumable).

For every (series, fold) one unit of work fits all statistical models on the fold's
training data and scores them on the fold's 56-day test window:

  Naive, Seasonal-Naive          baselines (no promo input)
  SARIMA                         SARIMA(1,1,1)(1,1,1,7), no promo input
  Prophet                        plain Prophet, no promo input
  Prophet + holidays + promo     Ramadan / Eid holidays and the REAL promo flag of each test day
                                 (valid only if the promo plan is known in advance)
  Prophet + holidays + promo (promo = 0 in test)
                                 same fitted model, promo = 0 on every test day
                                 (what a manager gets when no promo plan is available)
  Prophet + promo (no holidays)  ablation: promo regressor only, real promo flag

Finished units are cached on disk, so a long run can be stopped and resumed.
"""
import logging
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import naive, seasonal_naive
from .holidays import prophet_holidays
from .metrics import interval_metrics, score

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL = (1, 1, 1, 7)
MODELS_PROPHET_PROMO = "Prophet + holidays + promo"
MODEL_ORDER = ["LightGBM", "LightGBM (promo = 0 in test)", MODELS_PROPHET_PROMO,
               MODELS_PROPHET_PROMO + " (promo = 0 in test)", "Prophet", "SARIMA", "Seasonal-Naive", "Naive"]


def _row(model, store, item, fold, y, pred, lower=None, upper=None, status="success"):
    r = {"model": model, "store": store, "item": item, "fold": fold, **score(y, pred),
         "coverage": np.nan, "width": np.nan, "status": status}
    if lower is not None:
        r["coverage"], r["width"] = interval_metrics(y, np.minimum(lower, upper), np.maximum(lower, upper))
    return r


def evaluate_unit(group, fold_no, fold, holidays):
    """All statistical models for one series and one fold. Returns a list of result rows."""
    from prophet import Prophet
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    train_end, test_start, test_end = fold
    store, item = group["store_id"].iloc[0], group["item_id"].iloc[0]
    tr = group[group["date"] <= train_end]
    te = group[(group["date"] >= test_start) & (group["date"] <= test_end)]
    h = len(te)
    y = te["sales"].to_numpy(float)
    rows = [_row("Naive", store, item, fold_no, y, naive(tr["sales"], h)),
            _row("Seasonal-Naive", store, item, fold_no, y, seasonal_naive(tr["sales"], h))]

    try:
        fit = SARIMAX(tr.set_index("date")["sales"].asfreq("D"), order=SARIMA_ORDER,
                      seasonal_order=SARIMA_SEASONAL, enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=200)
        fc = fit.get_forecast(steps=h)
        ci = fc.conf_int(alpha=0.2)
        status = "converged" if fit.mle_retvals.get("converged", False) else "not_converged"
        rows.append(_row("SARIMA", store, item, fold_no, y, fc.predicted_mean.to_numpy(),
                         ci.iloc[:, 0].to_numpy(), ci.iloc[:, 1].to_numpy(), status))
    except Exception as exc:  # keep the run going, record the failure
        rows.append({"model": "SARIMA", "store": store, "item": item, "fold": fold_no, "status": f"failed: {exc}"})

    train_p = tr.rename(columns={"date": "ds", "sales": "y"})[["ds", "y", "promo"]]
    future = te.rename(columns={"date": "ds"})[["ds", "promo"]]
    kw = dict(interval_width=0.8, yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)

    plain = Prophet(**kw).fit(train_p[["ds", "y"]])
    p = plain.predict(future[["ds"]])
    rows.append(_row("Prophet", store, item, fold_no, y, p["yhat"].to_numpy(),
                     p["yhat_lower"].to_numpy(), p["yhat_upper"].to_numpy()))

    full = Prophet(holidays=holidays, **kw)
    full.add_regressor("promo")
    full.fit(train_p)
    for label, fut in ((MODELS_PROPHET_PROMO, future), (MODELS_PROPHET_PROMO + " (promo = 0 in test)", future.assign(promo=0))):
        p = full.predict(fut)
        rows.append(_row(label, store, item, fold_no, y, p["yhat"].to_numpy(),
                         p["yhat_lower"].to_numpy(), p["yhat_upper"].to_numpy()))

    ablation = Prophet(**kw)
    ablation.add_regressor("promo")
    ablation.fit(train_p)
    p = ablation.predict(future)
    rows.append(_row("Prophet + promo (no holidays)", store, item, fold_no, y, p["yhat"].to_numpy(),
                     p["yhat_lower"].to_numpy(), p["yhat_upper"].to_numpy()))
    return rows


def backtest_stat_models(df, folds, series, cache_dir, max_seconds=None):
    """Run (or resume) the statistical backtest for the given (store, item) pairs.

    Returns (results DataFrame, finished flag). With max_seconds the run stops
    after that time and can simply be called again to continue.
    """
    start, holidays = time.time(), prophet_holidays()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows, finished = [], True
    for store, item in series:
        group = df[(df["store_id"] == store) & (df["item_id"] == item)].sort_values("date")
        for fold_no, fold in enumerate(folds, start=1):
            cache = cache_dir / f"{store}__{item}__f{fold_no}.pkl"
            if cache.exists():
                rows += pickle.loads(cache.read_bytes())
                continue
            if max_seconds is not None and time.time() - start > max_seconds:
                finished = False
                continue
            unit = evaluate_unit(group, fold_no, fold, holidays)
            cache.write_bytes(pickle.dumps(unit))
            rows += unit
    return pd.DataFrame(rows), finished
