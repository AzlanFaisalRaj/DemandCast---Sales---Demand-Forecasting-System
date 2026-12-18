"""Backtest Naive, Seasonal-Naive, SARIMA and Prophet variants on all 100 series.

Run from the repo root:  python -m scripts.run_stat_models
Optional: --max-seconds 240 stops after that many seconds; run the same command again
to continue where it stopped (finished work is cached in results/.cache_stat).
Writes results/stat_model_backtest.csv (one row per model, series, fold).
"""
import argparse
from pathlib import Path

import pandas as pd

from src.backtest import make_folds
from src.stat_models import backtest_stat_models

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main(max_seconds=None, n_series=None):
    df = pd.read_parquet(ROOT / "data" / "sample.parquet")
    df["date"] = pd.to_datetime(df["date"])
    folds = make_folds(df["date"], horizon=56, n_folds=5)
    series = list(df[["store_id", "item_id"]].drop_duplicates().sort_values(["store_id", "item_id"])
                  .head(n_series).itertuples(index=False, name=None))
    out, finished = backtest_stat_models(df, folds, series, RES / ".cache_stat", max_seconds)
    done = out.groupby("model").size().to_dict() if len(out) else {}
    print("finished" if finished else "NOT finished yet, run again", "| rows per model:", done, flush=True)
    if finished:
        out.to_csv(RES / "stat_model_backtest.csv", index=False)
        print("saved results/stat_model_backtest.csv", out.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--n-series", type=int, default=None, help="only the first N series (default: all 100)")
    a = ap.parse_args()
    main(a.max_seconds, a.n_series)
