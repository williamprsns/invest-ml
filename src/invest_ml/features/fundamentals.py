"""Fundamental features, computed only from filings public on or before the as-of date."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def _growth(s: pd.Series) -> np.ndarray:
    """Year-on-year change; undefined (NaN) when last year's value was zero or missing, never inf."""
    s = s.astype(float)
    return _safe_div(s - s.shift(1), s.shift(1).abs())


def annual_features(fund: pd.DataFrame) -> pd.DataFrame:
    """Per fiscal year features for one company. Input: rows of invest_ml.fundamentals."""
    f = fund.sort_values("fiscal_year").reset_index(drop=True).copy()
    rev = f["revenue"].astype(float)
    op = f["operating_income"].astype(float)
    ni = f["net_income"].astype(float)
    fcf = f["cfo"].astype(float) - f["capex"].astype(float).fillna(0)
    debt = f["total_debt"].astype(float).fillna(0)
    cash = f["cash"].astype(float).fillna(0)
    eq = f["equity"].astype(float)
    sbc = f["sbc"].astype(float).fillna(0)

    out = pd.DataFrame({"fiscal_year": f["fiscal_year"], "filed_on": pd.to_datetime(f["filed_on"])})
    out["rev_growth"] = _growth(rev)
    out["rev_growth_change"] = pd.Series(out["rev_growth"]).diff()          # deceleration shows as negative
    out["op_margin"] = _safe_div(op, rev)
    out["op_margin_change"] = pd.Series(out["op_margin"]).diff()
    out["op_margin_ex_sbc"] = _safe_div(op - sbc, rev)
    out["fcf_to_net_income"] = _safe_div(fcf, ni.where(ni > 0))
    out["roic"] = _safe_div(op * 0.79, (debt + eq - cash).where(lambda s: s > 0))  # after ~21% tax
    out["net_debt_to_op"] = _safe_div(debt - cash, op.where(op > 0))
    out["share_growth"] = _growth(f["shares_diluted"])
    out["sbc_to_rev"] = _safe_div(sbc, rev)
    out["years_of_history"] = np.arange(1, len(f) + 1)
    out["loss_years_5"] = (ni < 0).astype(float).rolling(5, min_periods=1).sum()
    return out


def as_of(feats: pd.DataFrame, t: pd.Timestamp) -> pd.Series | None:
    """The latest annual feature row that had been filed by date t."""
    known = feats[feats["filed_on"] <= t]
    if known.empty:
        return None
    row = known.iloc[-1].drop(labels=["filed_on"])
    row["months_since_filing"] = (t - known.iloc[-1]["filed_on"]).days / 30.4
    return row
