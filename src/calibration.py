"""Conformal calibration of the LightGBM 80% interval (P10 to P90).

Method (conformalized quantile regression): on past backtest folds measure how far
actual sales fall outside [lower, upper] (negative if inside), take the 80th
percentile of those scores, and widen the interval by that amount on both sides.
For a fold, the offset is learned ONLY from earlier folds, so the reported
coverage after calibration is an honest, time-ordered estimate.
"""
import math

import numpy as np
import pandas as pd


def conformal_offset(y, lower, upper, target=0.8):
    """Amount (in units) to widen [lower, upper] on each side to reach `target` coverage."""
    y, lower, upper = (np.asarray(a, dtype=float) for a in (y, lower, upper))
    scores = np.maximum(lower - y, y - upper)
    n = len(scores)
    k = min(n, math.ceil((n + 1) * target))  # finite-sample correction
    return float(np.sort(scores)[k - 1])


def widen(lower, upper, offset):
    """Apply the offset. Lower bound never goes below zero sales."""
    lo = np.clip(np.asarray(lower, dtype=float) - offset, 0, None)
    hi = np.asarray(upper, dtype=float) + offset
    return np.minimum(lo, hi), np.maximum(lo, hi)


def _coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


def walk_forward_report(preds, target=0.8):
    """Coverage and width before and after calibration, fold by fold.

    `preds` needs: fold, sales, lower, upper. Fold k is calibrated with folds < k,
    so the first fold cannot be evaluated and is skipped.
    """
    rows = []
    for fold in sorted(preds["fold"].unique())[1:]:
        past, cur = preds[preds["fold"] < fold], preds[preds["fold"] == fold]
        off = conformal_offset(past["sales"], past["lower"], past["upper"], target)
        lo, hi = widen(cur["lower"], cur["upper"], off)
        y = cur["sales"].to_numpy(float)
        rows.append({"fold": int(fold), "offset_units": off,
                     "coverage_before": _coverage(y, cur["lower"].to_numpy(float), cur["upper"].to_numpy(float)),
                     "coverage_after": _coverage(y, lo, hi),
                     "width_before": float(np.mean(cur["upper"] - cur["lower"])),
                     "width_after": float(np.mean(hi - lo))})
    out = pd.DataFrame(rows)
    pooled = {"fold": "all (2 to last)"}
    for c in out.columns[1:]:
        pooled[c] = float(out[c].mean())
    return pd.concat([out, pd.DataFrame([pooled])], ignore_index=True)
