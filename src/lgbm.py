"""Global LightGBM training and walk-forward backtest (point + 80% interval)."""
import pickle
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .metrics import interval_metrics, mae, mape, smape, wape
from .scenarios import apply_scenario, scenario_table

warnings.filterwarnings("ignore", message=".*eval_set.*")  # API rename warning in newer LightGBM

BASE_PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63,
                   random_state=42, n_jobs=-1, verbosity=-1)


def fit_model(X_tr, y_tr, X_va=None, y_va=None, objective="regression", alpha=None, n_estimators=None):
    """Fit one LightGBM model. With a validation set, early stopping (50 rounds) is used."""
    params = dict(BASE_PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    model = lgb.LGBMRegressor(**params)
    if X_va is not None:
        metric = "quantile" if objective == "quantile" else "mae"
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric=metric,
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        model.fit(X_tr, y_tr)
    return model


MODEL_NAME = {"actual": "LightGBM", "no_promo": "LightGBM (promo = 0 in test)"}


def backtest_lightgbm(feat, cols, folds, valid_days=56, cache_dir=None, scenarios=("actual", "no_promo")):
    """Walk-forward backtest on every series in `feat`.

    Per fold: train = dates before the validation window, validation = the
    `valid_days` before test_start (early stopping only), test = the fold's
    test window. The models are fitted once per fold and used for every scenario:
      actual   : the real promo flag and price of each test day (a promo plan known in advance)
      no_promo : promo = 0 and the regular price on every test day (no promo plan available)
    The regular price and promo ratio come from history up to the forecast origin only.
    Returns (results per series/fold/scenario, predictions, best iterations).
    With cache_dir, finished folds are stored on disk and skipped on re-runs.
    """
    rows, preds, iters = [], [], {"point": [], "p10": [], "p90": []}
    feat = feat.dropna(subset=["sales"])
    for fold_no, (train_end, test_start, test_end) in enumerate(folds, start=1):
        cache = Path(cache_dir) / f"fold{fold_no}.pkl" if cache_dir else None
        if cache is not None and cache.exists():
            r, p, it = pickle.loads(cache.read_bytes())
            rows += r; preds.append(p)
            for k in iters: iters[k].append(it[k])
            print(f"fold {fold_no}/{len(folds)} loaded from cache", flush=True)
            continue
        fold_rows_start = len(rows)
        val_start = test_start - pd.Timedelta(days=valid_days)
        tr = feat[feat["date"] < val_start]
        va = feat[(feat["date"] >= val_start) & (feat["date"] < test_start)]
        te = feat[(feat["date"] >= test_start) & (feat["date"] <= test_end)].copy()
        table = scenario_table(feat[feat["date"] <= train_end], train_end)

        point = fit_model(tr[cols], tr["sales"], va[cols], va["sales"])
        lo = fit_model(tr[cols], tr["sales"], va[cols], va["sales"], "quantile", 0.1)
        hi = fit_model(tr[cols], tr["sales"], va[cols], va["sales"], "quantile", 0.9)
        iters["point"].append(point.best_iteration_)
        iters["p10"].append(lo.best_iteration_)
        iters["p90"].append(hi.best_iteration_)

        fold_preds = []
        for scenario in scenarios:
            ts = apply_scenario(te, table, scenario)
            ts["prediction"] = np.clip(point.predict(ts[cols]), 0, None)
            low, up = np.clip(lo.predict(ts[cols]), 0, None), np.clip(hi.predict(ts[cols]), 0, None)
            ts["lower"], ts["upper"] = np.minimum(low, up), np.maximum(low, up)
            ts["te_sales"] = te["sales"].to_numpy()  # sales are never changed by a scenario
            for (store, item), g in ts.groupby(["store_id", "item_id"], observed=True):
                cov, width = interval_metrics(g["te_sales"], g["lower"], g["upper"])
                rows.append({"model": MODEL_NAME[scenario], "store": store, "item": item, "fold": fold_no,
                             "mae": mae(g["te_sales"], g["prediction"]),
                             "mape": mape(g["te_sales"], g["prediction"]),
                             "smape": smape(g["te_sales"], g["prediction"]),
                             "wape": wape(g["te_sales"], g["prediction"]),
                             "coverage": cov, "width": width})
            fold_preds.append(ts[["date", "store_id", "item_id", "te_sales", "prediction", "lower", "upper"]]
                              .rename(columns={"te_sales": "sales"}).assign(fold=fold_no, scenario=scenario))
        fold_preds = pd.concat(fold_preds, ignore_index=True)
        fold_preds["store_id"] = fold_preds["store_id"].astype(str)
        fold_preds["item_id"] = fold_preds["item_id"].astype(str)
        preds.append(fold_preds)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps((rows[fold_rows_start:], fold_preds,
                                            {"point": point.best_iteration_, "p10": lo.best_iteration_, "p90": hi.best_iteration_})))
        print(f"fold {fold_no}/{len(folds)} done (point iters {point.best_iteration_})", flush=True)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), {k: int(np.median(v)) for k, v in iters.items()}
