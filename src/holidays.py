"""Ramadan / Eid calendar (2019-2024).

Dates are approximate (Pakistan moon sighting can shift them by +-1 day).
Holiday dates come from the calendar, so they are known in the future and
using them as features does not leak target information.
"""
import pandas as pd

RAMADAN = {
    2019: ("2019-05-06", "2019-06-04"),
    2020: ("2020-04-24", "2020-05-23"),
    2021: ("2021-04-14", "2021-05-12"),
    2022: ("2022-04-03", "2022-05-01"),
    2023: ("2023-03-23", "2023-04-20"),
    2024: ("2024-03-11", "2024-04-09"),
}
EID_FITR = ["2019-06-05", "2020-05-24", "2021-05-13", "2022-05-03", "2023-04-22", "2024-04-10"]
EID_ADHA = ["2019-08-12", "2020-08-01", "2021-07-21", "2022-07-10", "2023-06-29", "2024-06-17"]


def prophet_holidays():
    """DataFrame in Prophet's holiday format (holiday, ds, lower_window, upper_window)."""
    rows = []
    for start, end in RAMADAN.values():
        for d in pd.date_range(start, end, freq="D"):
            rows.append({"holiday": "Ramadan", "ds": d, "lower_window": 0, "upper_window": 0})
    for name, dates in (("Eid-ul-Fitr", EID_FITR), ("Eid-ul-Adha", EID_ADHA)):
        for d in dates:
            rows.append({"holiday": name, "ds": pd.to_datetime(d), "lower_window": -1, "upper_window": 2})
    return pd.DataFrame(rows)


def daily_flags(start="2019-01-01", end="2024-12-31"):
    """One row per day with is_ramadan and is_eid (0/1) flags."""
    flags = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    flags["is_ramadan"] = 0
    flags["is_eid"] = 0
    for s, e in RAMADAN.values():
        flags.loc[(flags["date"] >= s) & (flags["date"] <= e), "is_ramadan"] = 1
    eid = pd.to_datetime(EID_FITR + EID_ADHA)
    flags.loc[flags["date"].isin(eid), "is_eid"] = 1
    return flags
