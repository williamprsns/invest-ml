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


def combined_labels(prices: pd.DataFrame | None, as_of_dates: list[pd.Timestamp],
                    delisted_on: pd.Timestamp | None = None, distress: bool | None = None) -> pd.DataFrame:
    """Severe-fall labels for one company from whatever free evidence exists.

    1. If the company delisted within 12 months after the as-of date:
       distress (bankruptcy / removed by the exchange) -> severe fall, whatever the prices say;
       acquired -> the price path up to the deal if we have it, else not a severe fall;
       unclear -> the price path if we have one covering the window, else no label.
    2. Otherwise the 12-month price path, if it is there. No path, no label.
    Every row says where its label came from, so the training report can count them.
    """
    have_prices = prices is not None and not prices.empty
    priced = price_labels(prices, as_of_dates, delisted_on, bool(distress)) if have_prices else pd.DataFrame()
    priced = priced.set_index("as_of") if not priced.empty else priced
    rows = []
    for t in as_of_dates:
        horizon_end = t + pd.DateOffset(months=config.HORIZON_MONTHS)
        delists_in_window = delisted_on is not None and t < delisted_on <= horizon_end
        p = priced.loc[t] if (not priced.empty and t in priced.index) else None
        if delists_in_window and distress is True:
            rows.append({"as_of": t, "severe_fall": True, "source": "sec_distress",
                         "max_drawdown_12m": None if p is None else p["max_drawdown_12m"]})
        elif delists_in_window and distress is False:
            if p is not None and not pd.isna(p["max_drawdown_12m"]):
                rows.append({"as_of": t, "severe_fall": bool(p["severe_fall"]), "source": "price_to_deal",
                             "max_drawdown_12m": p["max_drawdown_12m"]})
            else:
                rows.append({"as_of": t, "severe_fall": False, "source": "sec_acquired", "max_drawdown_12m": None})
        elif delists_in_window:
            if p is not None and not pd.isna(p["max_drawdown_12m"]):
                rows.append({"as_of": t, "severe_fall": bool(p["severe_fall"]), "source": "price",
                             "max_drawdown_12m": p["max_drawdown_12m"]})
        elif p is not None and not pd.isna(p["max_drawdown_12m"]) and not pd.isna(p["fwd_return_12m"]):
            rows.append({"as_of": t, "severe_fall": bool(p["severe_fall"]), "source": "price",
                         "max_drawdown_12m": p["max_drawdown_12m"]})
    return pd.DataFrame(rows, columns=["as_of", "severe_fall", "source", "max_drawdown_12m"])


FLOAT_START_WINDOW_DAYS = 92          # d0 must fall within this many days after the as-of date
FLOAT_GAP_DAYS = (330, 400)           # d1 is the next annual float date
FLOAT_MAX_SHARE_RATIO = 3.0           # covers whose share counts moved more than this get no label


def float_labels(points: pd.DataFrame, as_of_dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Severe-fall labels from 10-K public float per share, for one company (source sec_float).

    points: float_date, value_per_share, shares, filed_on (from sec.parse_float_per_share).
    For as-of t: d0 = first float date after t (within FLOAT_START_WINDOW_DAYS), d1 = the next one
    330-400 days later. Severe = value(d1)/value(d0) - 1 <= SEVERE_FALL_DRAWDOWN. The outcome is
    public only when d1's 10-K is filed: outcome_known_on = that filing date (used by the embargo).
    """
    cols = ["as_of", "severe_fall", "source", "max_drawdown_12m", "fwd_return_12m", "outcome_known_on"]
    if points is None or points.empty:
        return pd.DataFrame(columns=cols)
    p = points.assign(float_date=pd.to_datetime(points["float_date"]),
                      filed_on=pd.to_datetime(points["filed_on"])).sort_values("float_date").reset_index(drop=True)
    rows = []
    for t in as_of_dates:
        after = p[(p["float_date"] > t) & (p["float_date"] <= t + pd.Timedelta(days=FLOAT_START_WINDOW_DAYS))]
        if after.empty:
            continue
        i0 = after.index[0]
        if i0 + 1 >= len(p):
            continue
        a, b = p.loc[i0], p.loc[i0 + 1]
        gap = (b["float_date"] - a["float_date"]).days
        if not FLOAT_GAP_DAYS[0] <= gap <= FLOAT_GAP_DAYS[1]:
            continue
        ratio = b["shares"] / a["shares"]
        if not (1 / FLOAT_MAX_SHARE_RATIO <= ratio <= FLOAT_MAX_SHARE_RATIO):
            continue
        ret = b["value_per_share"] / a["value_per_share"] - 1
        rows.append({"as_of": t, "severe_fall": bool(ret <= config.SEVERE_FALL_DRAWDOWN), "source": "sec_float",
                     "max_drawdown_12m": None, "fwd_return_12m": float(ret), "outcome_known_on": b["filed_on"]})
    return pd.DataFrame(rows, columns=cols)
