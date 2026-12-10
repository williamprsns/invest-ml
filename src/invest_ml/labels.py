"""Training targets: what happened in the 12 months after each as-of date."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def price_labels(prices: pd.DataFrame, as_of_dates: list[pd.Timestamp],
                 delisted_on: pd.Timestamp | None = None, distress_delisting: bool = False) -> pd.DataFrame:
    """prices: columns month_end (Timestamp) and close_adj, for one company.

    For each as-of date, uses the last price on or before it as the start, then looks forward
    HORIZON_MONTHS. A distress delisting inside the window counts as a severe fall.
    """
    p = prices.sort_values("month_end").set_index("month_end")["close_adj"].astype(float)
    out = []
    for t in as_of_dates:
        hist = p.loc[:t]
        if hist.empty:
            continue
        start = hist.iloc[-1]
        horizon_end = t + pd.DateOffset(months=config.HORIZON_MONTHS)
        fwd = p.loc[(p.index > t) & (p.index <= horizon_end)]
        delisted_in_window = delisted_on is not None and t < delisted_on <= horizon_end
        if fwd.empty and not delisted_in_window:
            continue  # not enough future data yet: no label
        if fwd.empty:
            ret, dd = np.nan, np.nan
        else:
            path = pd.concat([pd.Series([start]), fwd.reset_index(drop=True)])
            ret = fwd.iloc[-1] / start - 1 if len(fwd) >= config.HORIZON_MONTHS - 1 else np.nan
            dd = float((path / path.cummax() - 1).min())
        severe = (not np.isnan(dd) and dd <= config.SEVERE_FALL_DRAWDOWN) or (
            delisted_in_window and distress_delisting)
        out.append({"as_of": t, "fwd_return_12m": ret, "max_drawdown_12m": dd, "severe_fall": bool(severe)})
    return pd.DataFrame(out)


def revenue_decel_labels(fund: pd.DataFrame) -> pd.DataFrame:
    """fund: one company's annual rows (fiscal_year, revenue, filed_on).

    revenue_decel at a filing = next year's growth is more than REVENUE_DECEL_POINTS below this year's.
    """
    f = fund.sort_values("fiscal_year").reset_index(drop=True)
    g = f["revenue"].astype(float).pct_change()
    nxt = g.shift(-1)
    out = pd.DataFrame({
        "as_of": pd.to_datetime(f["filed_on"]),
        "revenue_decel": (g - nxt) > config.REVENUE_DECEL_POINTS,
    })
    return out[nxt.notna() & g.notna()]
