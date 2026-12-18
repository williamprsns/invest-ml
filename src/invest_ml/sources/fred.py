"""FRED macro series (free, no key). Market series that are not revised after publication."""

from __future__ import annotations

import io

import pandas as pd
import requests

CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
SERIES = {"vix": "VIXCLS", "credit_spread": "BAA10Y", "curve_slope": "T10Y2Y"}


def fetch_series(series_id: str) -> pd.Series:
    r = requests.get(CSV_URL.format(series=series_id), timeout=120)
    r.raise_for_status()
    return parse_csv(r.text)


def parse_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    date_col, val_col = df.columns[0], df.columns[1]
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    return s.dropna().sort_index()
