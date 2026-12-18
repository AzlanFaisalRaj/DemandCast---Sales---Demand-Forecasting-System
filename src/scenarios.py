"""What a forecast is allowed to know about the future: promo and price.

Two facts about this dataset drive the design:

1. A forecast made today does not know the promo flag of future days unless a
   promo plan exists. The backtest must therefore be run in two ways:
   "actual"   : the real promo flag and price of each test day (valid only if the
                promo plan is known in advance)
   "no_promo" : promo = 0 and the regular price on every test day (what a manager
                gets when no plan is available)

2. In this data price is the regular price on normal days and exactly 0.8 x regular
   price on promo days. So price carries the promo flag. Setting promo = 0 while
   keeping the real price would still leak the promo plan, and using the "last
   observed price" would use a discounted price whenever the last day was a promo
   day. The regular price (last non-promo price) is used instead.

All numbers here come from history up to the forecast origin only.
"""
import numpy as np
import pandas as pd

KEYS = ["store_id", "item_id"]
SCENARIOS = ("actual", "no_promo", "promo")


def scenario_table(history, upto):
    """Per series: regular price and the promo/regular price ratio, from data up to `upto`."""
    h = history[pd.to_datetime(history["date"]) <= pd.Timestamp(upto)]
    h = h.assign(store_id=h["store_id"].astype(str), item_id=h["item_id"].astype(str))
    regular = (h[h["promo"] == 0].sort_values("date").groupby(KEYS)["price"].last().rename("regular_price"))
    mean_price = h.groupby(KEYS + ["promo"])["price"].mean().unstack("promo")
    if 1 in mean_price.columns:
        ratio = (mean_price[1] / mean_price[0]).rename("promo_ratio")
    else:
        ratio = pd.Series(1.0, index=mean_price.index, name="promo_ratio")
    table = pd.concat([regular, ratio], axis=1)
    table["promo_ratio"] = table["promo_ratio"].fillna(1.0)
    return table.reset_index()


def apply_scenario(frame, table, scenario):
    """Return a copy of `frame` with promo and price set for the scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; use one of {SCENARIOS}")
    if scenario == "actual":
        return frame.copy()
    out = frame.copy()
    keys = pd.MultiIndex.from_arrays([out["store_id"].astype(str), out["item_id"].astype(str)])
    t = table.set_index(KEYS)
    regular = t["regular_price"].reindex(keys).to_numpy()
    ratio = t["promo_ratio"].reindex(keys).to_numpy()
    if np.isnan(regular).any():
        raise ValueError("Some series have no regular (non-promo) price in the history.")
    if scenario == "no_promo":
        out["promo"], out["price"] = 0, regular
    else:
        out["promo"], out["price"] = 1, regular * ratio
    return out
