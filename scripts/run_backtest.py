"""Reproduce the LightGBM backtest and the final model comparison.

Run from the repo root:  python -m scripts.run_backtest
Writes to results/:
  lightgbm_backtest_results.csv      LightGBM, 56-day horizon, all 100 series x 5 folds
  lightgbm_backtest_h84.csv          LightGBM, 84-day horizon (used for the production forecast)
  lgbm_best_iterations_h84.json      tree counts found by early stopping (reused for the final fit)
  final_model_comparison.csv         6 models on the same 10 series and 5 folds (56-day horizon)
  error_by_volume_group.csv          WAPE per model and volume group (same 10 series)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.backtest import make_folds
from src.features import build_features, feature_columns
from src.holidays import daily_flags
from src.lgbm import backtest_lightgbm

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODEL_ORDER = ["LightGBM", "Prophet + holidays + promo", "Prophet", "SARIMA", "Seasonal-Naive", "Naive"]


def volume_groups(df, train_before="2022-01-01"):
    """Volume tiers from the TRAIN period only (no future information)."""
    vol = df[df["date"] < train_before].groupby("item_id")["sales"].sum()
    grp = pd.qcut(vol.rank(method="first"), q=5, labels=["VeryLow", "Low", "Mid", "High", "VeryHigh"])
    return grp.astype(str)


def main(folds56=5, folds84=5):
    df = pd.read_parquet(ROOT / "data" / "sample.parquet")
    df["date"] = pd.to_datetime(df["date"])
    flags = daily_flags()

    # ---- 56-day horizon: comparison with SARIMA / Prophet / baselines
    h = 56
    folds = make_folds(df["date"], horizon=h, n_folds=folds56)
    feat = build_features(df, flags, horizon=h)
    res56, _, _ = backtest_lightgbm(feat, feature_columns(h), folds, cache_dir=RES / ".cache_h56")
    res56.to_csv(RES / "lightgbm_backtest_results.csv", index=False)

    # same 10 series that SARIMA / Prophet were run on (store_1, items 1-10)
    day2 = pd.read_csv(RES / "day2_all_model_results.csv")
    series10 = day2[["store", "item"]].drop_duplicates()
    lgb10 = res56.merge(series10, on=["store", "item"])
    day2 = day2.replace({"model": {"Prophet + holidays": "Prophet + holidays + promo"}})
    cols = ["model", "store", "item", "fold", "mae", "smape", "wape"]
    board = pd.concat([day2[cols], lgb10[cols + ["coverage", "width"]]], ignore_index=True)

    comp = board.groupby("model").agg(MAE=("mae", "mean"), sMAPE=("smape", "mean"), WAPE=("wape", "mean"),
                                      coverage=("coverage", "mean"), width=("width", "mean")).reset_index()
    base = comp.loc[comp["model"] == "Seasonal-Naive", "WAPE"].iloc[0]
    comp["improvement_vs_seasonal_naive_pct"] = (base - comp["WAPE"]) / base * 100
    comp["model"] = pd.Categorical(comp["model"], MODEL_ORDER, ordered=True)
    comp = comp.sort_values("model").reset_index(drop=True)
    comp.round(2).to_csv(RES / "final_model_comparison.csv", index=False)
    print(comp.round(2).to_string())

    grp = volume_groups(df).rename("vol_group").reset_index().rename(columns={"item_id": "item"})
    byg = board.merge(grp, on="item", how="left")
    heat = byg.pivot_table(index="model", columns="vol_group", values="wape", aggfunc="mean", observed=True)
    heat = heat[["VeryLow", "Low", "Mid", "High", "VeryHigh"]].reindex(MODEL_ORDER)
    heat.round(2).to_csv(RES / "error_by_volume_group.csv")

    # ---- 84-day horizon (production forecast covers 12 weeks without recursion)
    h = 84
    folds84 = make_folds(df["date"], horizon=h, n_folds=folds84)
    feat84 = build_features(df, flags, horizon=h)
    res84, _, iters = backtest_lightgbm(feat84, feature_columns(h), folds84, cache_dir=RES / ".cache_h84")
    res84.to_csv(RES / "lightgbm_backtest_h84.csv", index=False)
    (RES / "lgbm_best_iterations_h84.json").write_text(json.dumps(iters))
    print("84-day:", res84[["mae", "smape", "wape", "coverage", "width"]].mean().round(2).to_dict(), iters)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds56", type=int, default=5)
    ap.add_argument("--folds84", type=int, default=5)
    a = ap.parse_args()
    main(a.folds56, a.folds84)
