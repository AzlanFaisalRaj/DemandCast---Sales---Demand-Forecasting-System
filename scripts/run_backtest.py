"""LightGBM backtest, final model comparison, interval calibration and order-rule check.

Run from the repo root, in this order:
  python -m scripts.run_stat_models          # Naive, SARIMA, Prophet variants (slow, resumable)
  python -m scripts.run_backtest             # everything below (use --stage lgbm or --stage report to split)

Writes to results/:
  lightgbm_backtest_results.csv   LightGBM, 56-day horizon, 100 series x 5 folds, two scenarios
  lightgbm_backtest_h84.csv       LightGBM, 84-day horizon (used for the production forecast)
  lightgbm_backtest_preds_h*.parquet  test-day predictions (needed for calibration)
  lgbm_best_iterations_h84.json   tree counts found by early stopping (reused for the final fit)
  final_model_comparison.csv      all models, same 100 series, same 5 folds, MAE / MAPE / sMAPE / WAPE
  error_by_volume_group.csv       WAPE per model and volume tier
  prophet_ablation.csv            Prophet with promo only vs promo + holidays
  interval_calibration.csv        80% interval coverage before and after conformal calibration
  calibration.json                interval offset (units) and order bias factor used by the production forecast
  order_rule_check.csv            how often each order rule covers the real demand
"""
import argparse
import json
from statistics import NormalDist
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import make_folds
from src.calibration import conformal_offset, walk_forward_report, widen
from src.features import build_features, feature_columns
from src.holidays import daily_flags
from src.lgbm import backtest_lightgbm
from src.orders import Z80, bias_factor, build_windows
from src.stat_models import MODEL_ORDER

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TIERS = ["VeryLow", "Low", "Mid", "High", "VeryHigh"]


def load_data():
    df = pd.read_parquet(ROOT / "data" / "sample.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


def volume_groups(df, train_before="2022-01-01"):
    """Volume tiers from the TRAIN period only (no future information)."""
    vol = df[df["date"] < train_before].groupby("item_id")["sales"].sum()
    grp = pd.qcut(vol.rank(method="first"), q=5, labels=TIERS)
    return grp.astype(str)


def run_lightgbm(df):
    flags = daily_flags()
    for h, cache, out in ((56, ".cache_h56", "lightgbm_backtest_results.csv"), (84, ".cache_h84", "lightgbm_backtest_h84.csv")):
        folds = make_folds(df["date"], horizon=h, n_folds=5)
        feat = build_features(df, flags, horizon=h)
        res, preds, iters = backtest_lightgbm(feat, feature_columns(h), folds, cache_dir=RES / cache)
        res.round(4).to_csv(RES / out, index=False)
        preds.to_parquet(RES / f"lightgbm_backtest_preds_h{h}.parquet", index=False)
        if h == 84:
            (RES / "lgbm_best_iterations_h84.json").write_text(json.dumps(iters))
        print(f"h={h}:", res.groupby("model")[["mae", "mape", "smape", "wape", "coverage", "width"]].mean().round(2).to_dict("index"), flush=True)


def plot_heatmap(heat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(heat.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(heat.columns)), heat.columns)
    ax.set_yticks(range(len(heat.index)), heat.index)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat.values[i, j]:.1f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, label="WAPE (%)")
    ax.set_title("WAPE by sales volume tier, 100 series, 5 folds")
    ax.set_xlabel("Sales volume tier (lowest to highest)")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "volume_group_heatmap.png", dpi=200)
    plt.close(fig)


def build_report(df):
    stat = pd.read_csv(RES / "stat_model_backtest.csv")
    lgb = pd.read_csv(RES / "lightgbm_backtest_results.csv")
    cols = ["model", "store", "item", "fold", "mae", "mape", "smape", "wape", "coverage", "width"]
    board = pd.concat([stat[cols], lgb[cols]], ignore_index=True)

    # ablation: how much of "Prophet + holidays + promo" comes from the holidays?
    abl = board[board["model"].isin(["Prophet + promo (no holidays)", "Prophet + holidays + promo"])]
    abl.groupby("model")[["mae", "mape", "smape", "wape"]].mean().round(2).to_csv(RES / "prophet_ablation.csv")

    main = board[board["model"].isin(MODEL_ORDER)]
    comp = main.groupby("model").agg(MAE=("mae", "mean"), MAPE=("mape", "mean"), sMAPE=("smape", "mean"),
                                     WAPE=("wape", "mean"), coverage=("coverage", "mean"),
                                     width=("width", "mean"), rows=("fold", "size")).reset_index()
    base = comp.loc[comp["model"] == "Seasonal-Naive", "WAPE"].iloc[0]
    comp["improvement_vs_seasonal_naive_pct"] = (base - comp["WAPE"]) / base * 100
    comp["model"] = pd.Categorical(comp["model"], MODEL_ORDER, ordered=True)
    comp = comp.sort_values("model").reset_index(drop=True)
    comp.round(2).to_csv(RES / "final_model_comparison.csv", index=False)
    print(comp.round(2).to_string(), flush=True)

    grp = volume_groups(df).rename("vol_group").reset_index().rename(columns={"item_id": "item"})
    byg = main.merge(grp, on="item", how="left")
    heat = byg.pivot_table(index="model", columns="vol_group", values="wape", aggfunc="mean", observed=True)
    heat = heat[TIERS].reindex(MODEL_ORDER).round(2)
    heat.to_csv(RES / "error_by_volume_group.csv")
    plot_heatmap(heat)

    # conformal calibration of the LightGBM 80% interval (scenario: promo plan known)
    cal_rows, offsets = [], {}
    for h in (56, 84):
        p = pd.read_parquet(RES / f"lightgbm_backtest_preds_h{h}.parquet")
        p = p[p["scenario"] == "actual"]
        rep = walk_forward_report(p)
        rep.insert(0, "horizon_days", h)
        cal_rows.append(rep)
        offsets[h] = conformal_offset(p["sales"], p["lower"], p["upper"])
    cal = pd.concat(cal_rows, ignore_index=True)
    cal.round(2).to_csv(RES / "interval_calibration.csv", index=False)
    print(cal.round(2).to_string(), flush=True)
    check_order_rule(pd.read_parquet(RES / "lightgbm_backtest_preds_h84.parquet"), offsets[84])


def check_order_rule(p84, interval_offset, lead=14, review=7):
    """Check each order rule against the backtest: how often does it cover the real demand?

    For fold k the bias factor is learned from folds before k only, so the coverage is an
    honest time-ordered estimate. The production bias factor uses all folds.
    """
    p = p84[p84["scenario"] == "actual"]
    rows = []
    for window in (7, lead + review, 42):
        w = build_windows(p, window)
        ev = []
        for fold in sorted(w["fold"].unique())[1:]:
            b = bias_factor(w[w["fold"] < fold])
            cur = w[w["fold"] == fold].copy()
            cur["b"] = b
            ev.append(cur)
        ev = pd.concat(ev)
        z = {sl: NormalDist().inv_cdf(sl) for sl in (0.8, 0.9, 0.95)}
        rules = {"Old: sum of daily P90": ev["old_p90_sum"],
                 "Formula without bias correction, 90%": ev["mean"] + z[0.9] * ev["sigma"]}
        for sl in (0.8, 0.9, 0.95):
            rules[f"Current rule (bias corrected), {int(sl * 100)}%"] = ev["b"] * ev["mean"] + z[sl] * ev["sigma"]
        for name, target in rules.items():
            rows.append({"cover_days": window, "rule": name, "windows": len(ev),
                         "demand_covered_pct": float((ev["actual"] <= target).mean() * 100),
                         "extra_stock_pct": float((target.sum() / ev["actual"].sum() - 1) * 100)})
        if window == lead + review:
            production_bias = bias_factor(w)
    res = pd.DataFrame(rows).round(2)
    res.to_csv(RES / "order_rule_check.csv", index=False)
    print(res.to_string(), flush=True)
    (RES / "calibration.json").write_text(json.dumps(
        {"interval_offset_units": round(interval_offset, 4), "interval_target_coverage": 0.8,
         "order_bias_factor": round(production_bias, 4), "order_bias_window_days": lead + review,
         "horizon_days": 84, "scenario": "actual", "folds_used": 5}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "lgbm", "report"], default="all")
    a = ap.parse_args()
    data = load_data()
    if a.stage in ("all", "lgbm"):
        run_lightgbm(data)
    if a.stage in ("all", "report"):
        build_report(data)
