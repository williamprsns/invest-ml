"""Macro regime features: the same for every company at a date, point in time."""

from __future__ import annotations

import pandas as pd


def last_before(s: pd.Series, t: pd.Timestamp) -> float | None:
    """Last observation strictly before t (data dated t itself may not be out yet)."""
    hist = s.loc[s.index < t]
    return None if hist.empty else float(hist.iloc[-1])


def features_at(series: dict[str, pd.Series], t: pd.Timestamp) -> dict:
    out = {f"macro_{k}": last_before(s, t) for k, s in series.items()}
    if "credit_spread" in series:
        now = out.get("macro_credit_spread")
        before = last_before(series["credit_spread"], t - pd.DateOffset(years=1))
        out["macro_credit_spread_chg_1y"] = None if now is None or before is None else now - before
    return out


def add_to_panel(panel: pd.DataFrame, series: dict[str, pd.Series]) -> pd.DataFrame:
    if panel.empty or not series:
        return panel
    dates = pd.to_datetime(panel["as_of"]).unique()
    table = pd.DataFrame([{"as_of": t, **features_at(series, pd.Timestamp(t))} for t in dates])
    return panel.merge(table, on="as_of", how="left")
