"""Suggested order quantity from a forecast with an 80% interval.

Old rule (too conservative): sum of daily P90 over the cover period. It treats every
day as a high-demand day at the same time. In the backtest it covered the real demand
98% of the time for a "90%" intent, with about 8% extra stock.

Current rule: demand over the cover period is approximately normal with
    mean     = bias * (sum of daily P50)
    variance = sum of daily variances, daily variance = ((upper - lower) / (2 * 1.2816))^2
    order    = max(0, mean + z(service level) * sqrt(variance) - stock)
where 2 * 1.2816 = 2.563 turns the 80% interval width into one standard deviation.

`bias` is a trend correction measured on the backtest: the 84-day LightGBM forecast is
about 4.6% too low in every fold (sales keep growing, lags are 84+ days old), so
actual / forecast over a cover period is 1.046 on median. Without it the formula covers
only about a third of the cover periods at a 90% service level (results/order_rule_check.csv).
Daily errors are treated as independent, which the check against the backtest supports
once the bias is corrected.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

from .calibration import conformal_offset, widen

Z80 = NormalDist().inv_cdf(0.9)  # 1.2816: half-width of an 80% interval in standard deviations


def order_quantity(lower, p50, upper, stock=0.0, service_level=0.90, bias=1.0):
    """Return (order, target stock level, expected demand, std of total demand)."""
    lower, p50, upper = (np.asarray(a, dtype=float) for a in (lower, p50, upper))
    sigma_day = (upper - lower) / (2 * Z80)
    mean = float(p50.sum()) * bias
    sigma = float(np.sqrt(np.sum(sigma_day ** 2)))
    target = mean + NormalDist().inv_cdf(service_level) * sigma
    return max(0.0, target - float(stock)), target, mean, sigma


def old_p90_rule(p90, stock=0.0):
    """The earlier rule (sum of daily P90 minus stock), kept for comparison."""
    need = float(np.sum(p90))
    return max(0.0, need - float(stock)), need


def build_windows(preds, window):
    """Backtest cover periods: non-overlapping `window`-day spans of every series and fold.

    `preds` (scenario "actual", 84-day horizon) needs: store_id, item_id, fold, date,
    sales, prediction, lower, upper. Fold k's interval is widened with an offset learned
    from folds before k (fold 1 uses the raw interval). Per span it records the real
    demand, the forecast total, the sum of daily P90 (raw upper) and the daily sigma sum.
    """
    p = preds.sort_values(["store_id", "item_id", "fold", "date"])
    rows = []
    for fold in sorted(p["fold"].unique()):
        past, cur = p[p["fold"] < fold], p[p["fold"] == fold]
        off = conformal_offset(past["sales"], past["lower"], past["upper"]) if len(past) else 0.0
        for (store, item), g in cur.groupby(["store_id", "item_id"]):
            lo, hi = widen(g["lower"], g["upper"], off)
            y, mu, raw_hi = g["sales"].to_numpy(), g["prediction"].to_numpy(), g["upper"].to_numpy()
            for s in range(0, len(g) - window + 1, window):
                sl = slice(s, s + window)
                rows.append({"fold": int(fold), "store_id": store, "item_id": item, "actual": y[sl].sum(),
                             "mean": mu[sl].sum(), "old_p90_sum": raw_hi[sl].sum(),
                             "sigma": float(np.sqrt((((hi[sl] - lo[sl]) / (2 * Z80)) ** 2).sum()))})
    return pd.DataFrame(rows)


def bias_factor(windows):
    """Median actual / forecast over backtest cover periods."""
    return float((windows["actual"] / windows["mean"]).median())
