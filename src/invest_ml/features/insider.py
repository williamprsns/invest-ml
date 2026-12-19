"""Insider trading features: open-market buying and selling by a company's own insiders.

Point in time: a trade counts at an as-of date only if its Form 4 was filed on or before that date,
and only trades filed in the 365 days up to it are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_DAYS = 365
FEATURES = ["ins_buyers_12m", "ins_sellers_12m", "ins_net_value_12m"]


def features_at(trades: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Per issuer cik, the three features from trades filed in (as_of - 365 days, as_of]."""
    t = trades[(trades["filed_on"] <= as_of) & (trades["filed_on"] > as_of - pd.Timedelta(days=WINDOW_DAYS))]
    if t.empty:
        return pd.DataFrame(columns=["cik", *FEATURES])
    # one value per transaction, even when a filing has several reporting owners
    once = t.drop_duplicates(["accession", "trans_sk"])
    value = (once["shares"] * once["price"]).fillna(0.0)
    net = value.where(once["code"] == "P", -value).groupby(once["issuer_cik"]).sum()
    buyers = t[t["code"] == "P"].groupby("issuer_cik")["owner_cik"].nunique()
    sellers = t[t["code"] == "S"].groupby("issuer_cik")["owner_cik"].nunique()
    out = pd.DataFrame({"ins_buyers_12m": buyers, "ins_sellers_12m": sellers,
                        "ins_net_value_12m": np.sign(net) * np.log1p(net.abs())})
    out = out.fillna(0.0)
    out.index.name = "cik"
    return out.reset_index()


def add_to_panel(panel: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Join the features onto the panel by (cik, as_of). No trades in the window means zero."""
    if panel.empty:
        return panel
    trades = trades.copy()
    trades["filed_on"] = pd.to_datetime(trades["filed_on"])
    parts = []
    for t in pd.to_datetime(panel["as_of"]).unique():
        f = features_at(trades, pd.Timestamp(t))
        f["as_of"] = pd.Timestamp(t)
        parts.append(f)
    feats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["cik", "as_of", *FEATURES])
    feats["cik"] = feats["cik"].astype("int64")
    feats["as_of"] = pd.to_datetime(feats["as_of"]).astype("datetime64[ns]")
    out = panel.copy()
    out["as_of"] = pd.to_datetime(out["as_of"]).astype("datetime64[ns]")
    out = out.merge(feats, on=["cik", "as_of"], how="left")
    out[FEATURES] = out[FEATURES].astype(float).fillna(0.0)
    return out
