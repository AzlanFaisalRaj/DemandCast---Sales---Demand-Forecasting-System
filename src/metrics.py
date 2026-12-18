"""Error metrics. All percentage metrics are returned in percent (0-100)."""
import numpy as np


def _arr(x):
    return np.asarray(x, dtype=float)


def mae(y, p):
    """Mean absolute error (same units as sales)."""
    y, p = _arr(y), _arr(p)
    return float(np.mean(np.abs(y - p)))


def mape(y, p):
    """MAPE with denominator floored at 1, so zero-sales days do not blow up.

    Plain MAPE divides by the actual value and is undefined on zero-sales days
    and explodes on low-volume days. The floor keeps it finite. This is why
    WAPE, not MAPE, is the primary metric of this project.
    """
    y, p = _arr(y), _arr(p)
    return float(np.mean(np.abs(y - p) / np.maximum(np.abs(y), 1)) * 100)


def smape(y, p):
    """Symmetric MAPE. Days where actual and forecast are both 0 count as 0 error."""
    y, p = _arr(y), _arr(p)
    num = 2 * np.abs(y - p)
    den = np.abs(y) + np.abs(p)
    err = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
    return float(np.mean(err) * 100)


def wape(y, p):
    """Weighted APE: total absolute error / total actual. Primary metric of this project."""
    y, p = _arr(y), _arr(p)
    den = np.sum(np.abs(y))
    if den == 0:
        return float("nan")
    return float(np.sum(np.abs(y - p)) / den * 100)


def interval_metrics(y, lower, upper):
    """Return (coverage %, mean width) of a prediction interval."""
    y, lower, upper = _arr(y), _arr(lower), _arr(upper)
    if not (len(y) == len(lower) == len(upper)):
        raise ValueError("Array lengths must match.")
    if np.any(lower > upper):
        raise ValueError("Lower bound cannot exceed upper bound.")
    coverage = float(np.mean((y >= lower) & (y <= upper)) * 100)
    width = float(np.mean(upper - lower))
    return coverage, width


def score(y, p):
    """All four point metrics at once."""
    return {"mae": mae(y, p), "mape": mape(y, p), "smape": smape(y, p), "wape": wape(y, p)}
