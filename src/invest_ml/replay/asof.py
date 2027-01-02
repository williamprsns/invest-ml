"""What the replay may see at a decision date D (docs/REPLAY.md sections 2 and 8).

Every function here takes D and returns only information public on or before D. The loop (stage c)
reads data through these functions and nothing else, so the as-of rules live in one place and the
tests in tests/test_replay_asof.py cover all of them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .. import config
from ..features import fundamentals


@dataclass(frozen=True)
class ReplayRules:
    """The fixed rules of docs/REPLAY.md (stage a, 14 Dec 2026). One frozen block, read by code,
    never set from replay results. Changing a value is a new try (REPLAY.md section 10)."""

    first_decision: str = "2010-01-31"
    start_value_usd: float = 10_000.0
    floor_fraction: float = 0.98
    review_month: int = 12                    # floor review at the first month-end on/after 4 Dec
    interest_credit: float = 0.75             # share of forecast safe-asset interest in the budget
    company_risk_charge: float = 1.0
    index_risk_charge: float = 0.40           # simple floor yardstick, S&P 500 fund
    min_position_usd: float = 200.0
    max_positions: int = 10
    sell_outside_top_fraction: float = 0.30
    max_trades_each_way_per_quarter: int = 4
    commission_usd: float = 1.0
    cost_fraction: float = 0.002
    universe_min_float_usd: float = 300e6
    universe_10k_months: int = 15
    warmup_min_examples: int = 2_000
    warmup_min_positives: int = 200
    sec_reveal_days: int = 30                 # SEC label known this long after delisting, if no filing date
    review_first_year: int = 2013
    review_window_months: int = 36
    review_consecutive: int = 3
    max_drops_per_year: int = 1
    min_features_kept: int = 8
    dropped_min_years_out: int = 3
    random_seeds: int = 100
    horizon_months: int = config.HORIZON_MONTHS
    holdout_first_year: int = config.HOLDOUT_FIRST_YEAR


RULES = ReplayRules()

# Columns that describe the future. None may ever reach a decision at D.
FUTURE_COLUMNS = frozenset({"fwd_return_12m", "max_drawdown_12m", "severe_fall", "revenue_decel",
                            "return_12m", "outcome_known_on", "misleading_feature"})


class LeakError(AssertionError):
    """Raised when data dated after D, or a future outcome column, reaches a decision at D."""


def rules_dict(rules: ReplayRules = RULES) -> dict:
    return asdict(rules)


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def month_ends(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="ME"))


def is_quarter_end(d) -> bool:
    return _ts(d).month in (3, 6, 9, 12)


def last_quarter_end(d) -> pd.Timestamp:
    """The latest calendar quarter-end on or before d: the retrain date whose model decides at d."""
    return pd.offsets.QuarterEnd(startingMonth=3).rollback(_ts(d)).normalize()


def universe_at(d, public_float: pd.DataFrame, delistings: pd.DataFrame | None = None,
                rules: ReplayRules = RULES) -> list[int]:
    """CIKs eligible at d: a 10-K cover filed in the last 15 months with public float of at least
    $300m, using the latest cover filed by d, and not already delisted by d. Nothing filed or
    delisted after d is looked at, and nothing about today's listing status (is_active)."""
    d = _ts(d)
    if public_float.empty:
        return []
    pf = public_float[pd.to_datetime(public_float["filed_on"]) <= d].copy()
    if pf.empty:
        return []
    pf["filed_on"] = pd.to_datetime(pf["filed_on"])
    pf["float_date"] = pd.to_datetime(pf["float_date"])
    latest = pf.sort_values(["cik", "filed_on", "float_date"]).groupby("cik").tail(1)
    recent = latest[latest["filed_on"] > d - pd.DateOffset(months=rules.universe_10k_months)]
    ok = recent[recent["value_usd"].astype(float) >= rules.universe_min_float_usd]
    ciks = set(ok["cik"].astype(int))
    if delistings is not None and not delistings.empty:
        gone = delistings[pd.to_datetime(delistings["delisted_on"]) <= d]["cik"].astype(int)
        ciks -= set(gone)
    return sorted(ciks)


def features_at(d, fund: pd.DataFrame, ciks: list[int] | None = None) -> pd.DataFrame:
    """Main's fundamentals features for each company from filings with filed_on <= d
    (first-reported values: the fundamentals table never stores restatements)."""
    d = _ts(d)
    if fund.empty:
        return pd.DataFrame()
    f = fund.copy()
    f["filed_on"] = pd.to_datetime(f["filed_on"])
    f = f[f["filed_on"] <= d]
    if ciks is not None:
        f = f[f["cik"].isin(ciks)]
    rows = []
    for cik, g in f.groupby("cik"):
        r = fundamentals.as_of(fundamentals.annual_features(g), d)
        if r is not None:
            rows.append({"cik": int(cik), "as_of": d, **r.to_dict()})
    out = pd.DataFrame(rows)
    check_no_leak(out, d)
    return out


def sec_revealed_on(delistings: pd.DataFrame, rules: ReplayRules = RULES) -> pd.Series:
    """Date each SEC delisting outcome became public: its revealing filing's date if recorded
    (column revealed_on), otherwise delisted_on + 30 days. Indexed by CIK."""
    dl = delistings.copy()
    fallback = pd.to_datetime(dl["delisted_on"]) + pd.Timedelta(days=rules.sec_reveal_days)
    rev = pd.to_datetime(dl["revealed_on"]) if "revealed_on" in dl else pd.Series(pd.NaT, index=dl.index)
    return pd.Series(rev.fillna(fallback).values, index=dl["cik"].astype(int))


def known_examples(d, labels: pd.DataFrame, delistings: pd.DataFrame | None = None,
                   rules: ReplayRules = RULES) -> pd.DataFrame:
    """Training examples whose label was known by d (REPLAY.md 2.3): the 12-month window has
    closed (as_of + 12 months <= d, the embargo) and, for an SEC-outcome label, the delisting
    had been revealed by d. A sec_float label compares two yearly reports, so it is known only once the second was filed
    (outcome_known_on), often a year after its window closed. Price labels need nothing more: their prices all predate
    as_of + 12m."""
    d = _ts(d)
    if labels.empty:
        return labels
    lab = labels.copy()
    lab["as_of"] = pd.to_datetime(lab["as_of"])
    lab = lab[lab["as_of"] + pd.DateOffset(months=rules.horizon_months) <= d]
    src = lab.get("label_source", pd.Series("price", index=lab.index)).fillna("price").astype(str)
    is_float = src == "sec_float"
    if is_float.any():
        when = pd.to_datetime(lab["outcome_known_on"]) if "outcome_known_on" in lab else pd.Series(pd.NaT, index=lab.index)
        keep = ~is_float | (when.notna() & (when <= d))
        lab, src = lab[keep], src[keep]
    is_sec = src.str.startswith("sec") & (src != "sec_float")
    if is_sec.any():
        if delistings is None or delistings.empty:
            lab = lab[~is_sec]
        else:
            rev = sec_revealed_on(delistings, rules)
            when = lab.loc[is_sec, "cik"].astype(int).map(rev)
            keep_sec = when.notna() & (pd.to_datetime(when) <= d)
            lab = lab[~is_sec | keep_sec.reindex(lab.index, fill_value=False)]
    return lab


def prices_at(d, prices: pd.DataFrame) -> pd.DataFrame:
    """Each company's latest month-end adjusted close on or before d (never a later price)."""
    d = _ts(d)
    if prices.empty:
        return prices
    p = prices.copy()
    p["month_end"] = pd.to_datetime(p["month_end"])
    p = p[p["month_end"] <= d]
    return p.sort_values(["cik", "month_end"]).groupby("cik").tail(1).reset_index(drop=True)


def series_at(d, market_series: pd.DataFrame, series: str) -> float | None:
    """Latest value of a market series (DTB3 percent yield, SPY close) observed on or before d."""
    d = _ts(d)
    s = market_series[(market_series["series"] == series)
                      & (pd.to_datetime(market_series["value_date"]) <= d)]
    if s.empty:
        return None
    return float(s.sort_values("value_date").iloc[-1]["value"])


def check_no_leak(frame: pd.DataFrame, d, date_columns: tuple[str, ...] = ("filed_on", "as_of", "month_end",
                                                                         "value_date", "float_date")) -> None:
    """Fail loudly if anything dated after d, or any future-outcome column, is in a decision input."""
    d = _ts(d)
    if frame is None or frame.empty:
        return
    bad = FUTURE_COLUMNS & set(frame.columns)
    if bad:
        raise LeakError(f"future outcome columns in a decision input at {d.date()}: {sorted(bad)}")
    for c in date_columns:
        if c in frame and (pd.to_datetime(frame[c]) > d).any():
            raise LeakError(f"{c} after {d.date()} in a decision input")
