"""Building blocks for annual paper strategies, survivorship-free (from investing tries 1 to 5, 24 Dec 2026).

Used by strategy_lab.py only: nothing here feeds the risk model, its labels or its acceptance rule.
"""

from __future__ import annotations

import json
import tempfile
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config, dataset
from .features import fundamentals
from .sources import bankruptcy, sec

N_GROWTH, N_DIVIDEND, COST = 24, 16, 0.003
SAFE_ETF_FEE = 0.001
MIN_FLOAT, CAP = 300e6, 3.0
WINDOW, OLD_WINDOW = 45, 31  # days from the end of June a cover value may be; 31 up to strategy 38
REVERSE_SPLIT = 1 / 3  # nobody buys back two thirds of their shares in a year, so a fall this big is a reverse split
SPLITS = [1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50]
FEATS = ["rev_growth", "rev_growth_change", "op_margin", "op_margin_change", "op_margin_ex_sbc",
         "fcf_to_net_income", "roic", "net_debt_to_op", "share_growth", "sbc_to_rev", "years_of_history",
         "loss_years_5", "months_since_filing", "log_float", "earnings_yield", "fcf_yield", "div_yield"]


def parse_dividends(facts: dict) -> list[dict]:
    """Annual cash dividends from 10-Ks, first-reported value per period."""
    g = facts.get("facts", {}).get("us-gaap", {})
    best: dict = {}
    for tag in ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"):
        for p in g.get(tag, {}).get("units", {}).get("USD", []):
            if not str(p.get("form", "")).startswith("10-K") or "start" not in p:
                continue
            end, filed = pd.Timestamp(p["end"]), pd.Timestamp(p["filed"])
            if not 350 <= (end - pd.Timestamp(p["start"])).days <= 380:
                continue
            if end not in best or (tag == best[end]["tag"] and filed < best[end]["filed_on"]):
                best[end] = {"period_end": end, "filed_on": filed, "div": abs(float(p["val"])), "tag": tag}
    return list(best.values())


def parse_covers(facts: dict) -> list[dict]:
    """sec.parse_float_per_share with misdated covers put right. For the lab only: the risk model's labels keep theirs.

    The SEC asks for the public value on the last business day of the company's second quarter, so it belongs six months
    before the year end the same report covers. Two filing slips are undone: the year end typed instead (Boeing's report
    of February 2015 says 31 December 2014), and last year's date left in. Nothing else moves. Left alone: a first report,
    because a company that had just listed may rightly use its year end; a repeated date that also repeats last year's
    value; and any year for which an earlier report gives the right date. Uses only what each report itself says."""
    gaap, dei = facts.get("facts", {}).get("us-gaap", {}), facts.get("facts", {}).get("dei", {})
    year_end: dict[str, pd.Timestamp] = {}
    for tag in ("Assets", "StockholdersEquity", "LiabilitiesAndStockholdersEquity"):
        for p in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if str(p.get("form", "")).startswith("10-K") and p.get("end", "") <= p.get("filed", ""):
                year_end[p["accn"]] = max(pd.Timestamp(p["end"]), year_end.get(p["accn"], pd.Timestamp.min))
    counts: dict[str, dict[str, float]] = {}
    for p in dei.get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", []):
        if float(p.get("val") or 0) > 0:
            by = counts.setdefault(str(p["accn"]), {})
            by[p["end"]] = by.get(p["end"], 0.0) + float(p["val"])
    out = {r["float_date"]: {**r, "moved": False} for r in sec.parse_float_per_share(facts)}
    first = min((r["filed_on"] for r in out.values()), default=None)
    near = pd.Timedelta(days=45)
    raw = [p for p in dei.get("EntityPublicFloat", {}).get("units", {}).get("USD", [])
           if str(p.get("form", "")).startswith("10-K") and p.get("accn") in counts and p.get("accn") in year_end]
    for p in sorted(raw, key=lambda p: (p["filed"], p["accn"])):
        end, filed, val = pd.Timestamp(p["end"]), pd.Timestamp(p["filed"]), float(p["val"])
        due = year_end[p["accn"]] - pd.DateOffset(months=6)
        if val <= 0 or filed.date() <= first or abs(end - due) <= near:
            continue
        typed_year_end, left_in = abs(end - year_end[p["accn"]]) <= near, abs(end - (due - pd.DateOffset(years=1))) <= near
        was = out.get(end.date())
        if not (typed_year_end or left_in) or (left_in and was is not None and was["float_usd"] == val):
            continue
        if was is not None and was["filed_on"] == filed.date():
            del out[end.date()]  # this report's own row, under the wrong date
        same = [d for d in out if abs(pd.Timestamp(d) - due) <= near]
        if any(out[d]["filed_on"] <= filed.date() for d in same):
            continue
        for d in same:  # filed later, so on this day nobody could know it: the first report wins, as everywhere else
            del out[d]
        shares = counts[p["accn"]][max(counts[p["accn"]])]
        out[due.date()] = {"cik": int(facts["cik"]), "float_date": due.date(), "float_usd": val, "shares": shares,
                           "value_per_share": val / shares, "filed_on": filed.date(), "moved": True}
    return [out[k] for k in sorted(out)]


def june_shares(facts: dict, covers: list[dict]) -> list[dict]:
    """covers with each value divided by the shares that existed when it was measured, not months later.

    A yearly report states June's value beside a share count from the day it was filed, often February. A merger or a
    reverse split in between then reads as a gain (Devon 2020, Civeo 2019). The quarterly report of that summer states
    the count within weeks of June. Taken from the report whose count is nearest the value's date, within 75 days, and
    only if it was public when the yearly report was. Otherwise the yearly report's own count stays."""
    by: dict[str, dict] = {}
    dei = facts.get("facts", {}).get("dei", {})
    for p in dei.get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", []):
        if str(p.get("form", "")).startswith(("10-K", "10-Q")) and float(p.get("val") or 0) > 0:
            d = by.setdefault(str(p["accn"]), {"filed": pd.Timestamp(p["filed"]), "at": {}})["at"]
            d[pd.Timestamp(p["end"])] = d.get(pd.Timestamp(p["end"]), 0.0) + float(p["val"])
    counts = [(max(r["at"]), r["filed"], r["at"][max(r["at"])]) for r in by.values()]
    out = []
    for c in covers:
        d, filed = pd.Timestamp(c["float_date"]), pd.Timestamp(c["filed_on"])
        near = sorted((abs(at - d), known, n) for at, known, n in counts
                      if abs(at - d) <= pd.Timedelta(days=75) and known <= filed)
        n = near[0][2] if near else c["shares"]
        out.append({**c, "shares": n, "value_per_share": c["float_usd"] / n, "june": True})
    return out


def nearest(points: pd.DataFrame, d: pd.Timestamp, days: int) -> pd.DataFrame:
    """The cover value closest to d, if one is within so many days. Empty if not.

    OLD_WINDOW takes the first by date instead, as every result up to strategy 38 did, so those can be repeated exactly."""
    off = (points["float_date"] - d).abs()
    ok = off[off <= pd.Timedelta(days=days)]
    return points.loc[(ok if days == OLD_WINDOW else ok.sort_values(kind="stable")).index[:1]]


RESEARCH_TAGS = ("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
                 "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost")


def first_filed(facts: dict, tags: tuple[str, ...]) -> dict:
    """A yearly figure as first filed in a 10-K: {year end: (value, filed on)}.

    Tags in order of preference among those filed within 90 days of the first, so a tag a later report introduces
    never replaces the figure the year's own report gave."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    best: dict = {}
    points = [sec._annual_points(gaap.get(tag, {}).get("units", {}), False) for tag in tags]
    first = {end: min(p[end][1] for p in points if end in p) for p in points for end in p}
    for p in points:
        for end, (val, filed) in p.items():
            if end not in best and filed <= first[end] + sec.REPORT_WINDOW:
                best[end] = (val, filed)
    return best


def parse_research(facts: dict) -> list[dict]:
    """What a company spent on research each year, as first filed in a 10-K. For the lab only, never the risk model."""
    best = first_filed(facts, RESEARCH_TAGS)
    return [{"period_end": k, "filed_on": best[k][1], "research": best[k][0]} for k in sorted(best) if best[k][0] >= 0]


OVERHEAD_TAG = "SellingGeneralAndAdministrativeExpense"
OVERHEAD_PARTS = ("SellingAndMarketingExpense", "GeneralAndAdministrativeExpense")  # some state these two instead


def parse_overhead(facts: dict) -> list[dict]:
    """What a company spent on selling, marketing and head office each year, as first filed in a 10-K. For the lab only.

    The one total if its own report gave it, otherwise the two parts added up, and only if it stated both: head office
    costs alone, as banks and young drug companies give, would not be the same thing."""
    whole, parts = first_filed(facts, (OVERHEAD_TAG,)), [first_filed(facts, (tag,)) for tag in OVERHEAD_PARTS]
    best = {k: (parts[0][k][0] + parts[1][k][0], max(parts[0][k][1], parts[1][k][1])) for k in set(parts[0]) & set(parts[1])}
    for k, (val, filed) in whole.items():
        if k not in best or filed <= best[k][1] + sec.REPORT_WINDOW:  # a total a later report brings in changes nothing
            best[k] = (val, filed)
    return [{"period_end": k, "filed_on": best[k][1], "overhead": best[k][0]} for k in sorted(best) if best[k][0] > 0]


TAX_PAID_TAGS = ("IncomeTaxesPaidNet", "IncomeTaxesPaid")
PRETAX_TAGS = ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments")


def parse_tax_paid(facts: dict) -> list[dict]:
    """Income tax paid in cash each year beside the profit before tax told to shareholders, both as first filed in a
    10-K. For the lab only, never the risk model. A year needs both, and counts as public once both were."""
    paid, pretax = first_filed(facts, TAX_PAID_TAGS), first_filed(facts, PRETAX_TAGS)
    return [{"period_end": k, "filed_on": max(paid[k][1], pretax[k][1]), "tax_paid": paid[k][0], "pretax": pretax[k][0]}
            for k in sorted(set(paid) & set(pretax))]


PAID_AHEAD_TAGS = ("ContractWithCustomerLiabilityCurrent", "DeferredRevenueCurrent", "CustomerAdvancesCurrent",
                   "CustomerDepositsCurrent")
PAID_AHEAD_TOTALS = ("ContractWithCustomerLiability", "DeferredRevenue")  # some reports give only the whole amount


def parse_paid_ahead(facts: dict) -> list[dict]:
    """Money customers had paid before the company earned it, due to be earned within a year, at each year end.

    For the lab only, never the risk model. One row a year end, from the first 10-K that shows it. before is the year
    end before under the same tag in the same report, so the 2018 change of sales rules, which renamed the figure, is
    never read as growth. Within that one report a tag with the year before beside it comes first, then the tags in
    order, the whole amount last. before is NaN if the report has none."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    reports: dict = {}
    order = (*PAID_AHEAD_TAGS, *PAID_AHEAD_TOTALS)
    for tag in order:
        for p in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if str(p.get("form", "")).startswith("10-K") and "start" not in p and float(p["val"]) >= 0:
                by = reports.setdefault((pd.Timestamp(p["filed"]), p["accn"]), {}).setdefault(tag, {})
                by[pd.Timestamp(p["end"])] = float(p["val"])
    best: dict = {}
    for (filed, _), tags in sorted(reports.items()):
        here: dict = {}
        for tag in (t for t in order if t in tags):
            for end, val in tags[tag].items():
                was = [v for e, v in tags[tag].items() if 350 <= (end - e).days <= 380]
                if end not in here or (was and np.isnan(here[end]["before"])):
                    here[end] = {"period_end": end, "filed_on": filed, "paid_ahead": val, "before": was[0] if was else np.nan}
        for end, row in here.items():
            best.setdefault(end, row)
    return [best[k] for k in sorted(best)]


DOUBT_TAG, CREDITS_TAG = "DeferredTaxAssetsValuationAllowance", "DeferredTaxAssetsGross"
CREDITS_NET_TAG = "DeferredTaxAssetsNet"  # the same credits after the doubtful part is taken off


def parse_tax_doubt(facts: dict) -> list[dict]:
    """The share of its future tax credits a company's managers doubted they would ever use, at each year end.

    For the lab only, never the risk model. One row a year end, from the first 10-K that shows it. before is the share a
    year earlier in the same report, so one report's own layout can't be read as a change. The credits are the total it
    states, otherwise the total after doubts plus the doubts; one report uses one of the two for both year ends. A share
    below nought or above one is a slip, so it is left out. before is NaN if the report has none."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    reports: dict = {}
    for tag in (DOUBT_TAG, CREDITS_TAG, CREDITS_NET_TAG):
        for p in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if str(p.get("form", "")).startswith("10-K") and "start" not in p:
                by = reports.setdefault((pd.Timestamp(p["filed"]), p["accn"]), {}).setdefault(tag, {})
                by[pd.Timestamp(p["end"])] = float(p["val"])
    best: dict = {}
    for (filed, _), tags in sorted(reports.items()):
        doubt = tags.get(DOUBT_TAG, {})
        whole = tags.get(CREDITS_TAG, {})
        added = {e: v + doubt[e] for e, v in tags.get(CREDITS_NET_TAG, {}).items() if e in doubt}
        ways = [{e: doubt[e] / v for e, v in w.items() if e in doubt and v > 0 and 0 <= doubt[e] <= v} for w in (whole, added)]
        here: dict = {}
        for share in ways:
            for end, now in share.items():
                was = [v for e, v in share.items() if 350 <= (end - e).days <= 380]
                if end not in here or (was and np.isnan(here[end]["before"])):
                    here[end] = {"period_end": end, "filed_on": filed, "doubt": now, "before": was[0] if was else np.nan}
        for end, row in here.items():
            best.setdefault(end, row)
    return [best[k] for k in sorted(best)]


QUARTER_TAG = "OperatingIncomeLoss"


def parse_quarters(facts: dict) -> list[dict]:
    """Operating profit of each quarter beside the same quarter a year before, both from one quarterly report.

    For the lab only, never the risk model. One row a quarter, from the first 10-Q that shows both, so a later change to
    either can't alter it, and a change of accounting rules, which one report applies to both, is not read as a rise. A
    quarter runs 80 to 120 days (some shops have a first quarter of 16 weeks), and the two must be as long as each other
    to within 10 days. Half years and nine months are left out."""
    reports: dict = {}
    for p in facts.get("facts", {}).get("us-gaap", {}).get(QUARTER_TAG, {}).get("units", {}).get("USD", []):
        if str(p.get("form", "")).startswith("10-Q") and "start" in p:
            end, days = pd.Timestamp(p["end"]), (pd.Timestamp(p["end"]) - pd.Timestamp(p["start"])).days
            if 80 <= days <= 120:
                reports.setdefault((pd.Timestamp(p["filed"]), p["accn"]), {})[end] = (float(p["val"]), days)
    best: dict = {}
    for (filed, _), ends in sorted(reports.items()):
        end = max(ends)
        was = [v for e, (v, n) in ends.items() if 350 <= (end - e).days <= 380 and abs(n - ends[end][1]) <= 10]
        if was:
            best.setdefault(end, {"period_end": end, "filed_on": filed, "profit": ends[end][0], "before": was[0]})
    return [best[k] for k in sorted(best)]


WORN_TAG = "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment"
COST_TAG, LEFT_TAG = "PropertyPlantAndEquipmentGross", "PropertyPlantAndEquipmentNet"
WORN_WAYS = ((WORN_TAG, COST_TAG, LEFT_TAG),  # written off, cost, what is left; property companies use the other two
             ("RealEstateInvestmentPropertyAccumulatedDepreciation", "RealEstateInvestmentPropertyAtCost",
              "RealEstateInvestmentPropertyNet"),
             ("RealEstateAccumulatedDepreciation", "RealEstateGrossAtCarryingValue", ""))


def parse_worn(facts: dict) -> list[dict]:
    """How much of what its buildings and equipment cost a company has already written off, at each year end.

    For the lab only, never the risk model. One row a year end, from the first 10-K that shows it, all from that one
    report and in one way of naming it (WORN_WAYS, first come first). The cost is the total it states, otherwise what is
    left plus what is written off. A share below nought or above one is a slip, so it is left out."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    reports: dict = {}
    for tag in (t for way in WORN_WAYS for t in way):
        for p in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if str(p.get("form", "")).startswith("10-K") and "start" not in p:
                by = reports.setdefault((pd.Timestamp(p["filed"]), p["accn"]), {}).setdefault(tag, {})
                by[pd.Timestamp(p["end"])] = float(p["val"])
    best: dict = {}
    for (filed, _), tags in sorted(reports.items()):
        for worn_tag, cost_tag, left_tag in WORN_WAYS:
            for end, worn in tags.get(worn_tag, {}).items():
                left = tags.get(left_tag, {}).get(end)
                cost = tags.get(cost_tag, {}).get(end, None if left is None else left + worn)
                if cost is not None and cost > 0 and 0 <= worn <= cost:
                    best.setdefault(end, {"period_end": end, "filed_on": filed, "worn": worn / cost})
    return [best[k] for k in sorted(best)]


def unit_factor(a, b) -> float | None:
    """1 normally. A yearly change of over 50 times means one cover was in thousands or millions:
    the power of 1,000 that undoes it, or None if no such power explains it."""
    x = b["float_usd"] / a["float_usd"]
    if 1 / 50 <= x <= 50:
        return 1.0
    return next((k for k in (1e3, 1e6, 1e-3, 1e-6) if 1 / 50 <= x * k <= 50), None)


def per_share_return(a, b) -> float | None:
    """Return between two float dates. When the share count moved by a split-like multiple, the
    dollar float is used, because the per-share value would show the split as a gain or loss."""
    k = unit_factor(a, b)
    if k is None:
        return None
    ratio = b["shares"] / a["shares"]
    if ratio < REVERSE_SPLIT and b.get("june", False):  # only with the June share count, so old results still repeat
        return k * b["float_usd"] / a["float_usd"] - 1
    r = max(ratio, 1 / ratio)
    if r > 50 or (r >= 1.4 and any(abs(r / s - 1) < 0.12 for s in SPLITS)):
        return k * b["float_usd"] / a["float_usd"] - 1
    return k * b["value_per_share"] / a["value_per_share"] - 1


def outcome(points: pd.DataFrame, t: pd.Timestamp, delisted_on, distress, days: int = WINDOW):
    """(return, known_on, kind) for the year starting at the float date nearest decision date t.

    days: how far from June a cover value may be. Shops with a January year end state theirs up to 4 August, so 31 days
    lost them in the years their quarter ended in August."""
    end = t + pd.DateOffset(months=12)
    if delisted_on is not None and t < delisted_on <= end:
        known = delisted_on + pd.Timedelta(days=30)
        kind = "distress" if distress is True else "acquired" if distress is False else "unclear"
        return {"distress": -1.0, "acquired": 0.0, "unclear": -0.3}[kind], known, kind
    near, nxt = nearest(points, t, days), nearest(points, end, days)
    if near.empty or nxt.empty:
        return -0.3, end + pd.Timedelta(days=365), "missing"
    a, b = near.iloc[0], nxt.iloc[0]
    ret = per_share_return(a, b)
    if ret is None:
        return -0.3, b["filed_on"], "missing"
    return float(min(ret, CAP)), b["filed_on"], "float"


def start_value(points: pd.DataFrame, t: pd.Timestamp, days: int = WINDOW) -> float:
    """Public value per share at the float date outcome() measures from. For showing trades only, never a feature:
    it is filed after t."""
    near = nearest(points, t, days)
    return float("nan") if near.empty else float(near.iloc[0]["value_per_share"])


def eligible(points: pd.DataFrame, t: pd.Timestamp, delisted_on):
    """Latest cover known at t if the company qualifies, else None."""
    known = points[points["filed_on"] <= t]
    if known.empty or (delisted_on is not None and delisted_on <= t):
        return None
    last = known.sort_values(["filed_on", "float_date"]).iloc[-1]
    ok = (last["float_usd"] >= MIN_FLOAT and last["float_date"].month in (6, 7)
          and last["filed_on"] > t - pd.DateOffset(months=15))
    return last if ok else None


def true_float(fl: float, shares: float, r: pd.Series) -> float:
    """Publicly held value in dollars. Some covers state it in thousands or more, so a small company looks like a giant
    (Garmin at 6 trillion dollars). Undone only when two things known that day agree: over $1,000 a share, and over 100
    times the larger of a year's sales and the company's equity. Amazon, NVR and the like pass the first but not the second."""
    size = np.nanmax([0.0, *(abs(float(r[k])) for k in ("revenue", "equity") if pd.notna(r[k]))])
    n = max(float(shares), float(r["shares_diluted"]) if pd.notna(r["shares_diluted"]) else 0.0)
    for _ in range(4):
        if size <= 0 or fl <= 1_000 * n or fl <= 100 * size:
            break
        fl /= 1_000
    return fl


def capital_fields(known: pd.DataFrame) -> dict:
    """Two lab-only figures from the yearly reports already public at the decision date (sorted by fiscal year).

    capital is debt plus equity. capital_growth compares the last two reports, only if they are one year apart.
    gross_to_capital is profit before research, marketing and head office costs, over that capital.
    Neither is in FEATS, so no model sees them. Missing or non-positive capital gives NaN, never a guess."""
    cap = (known["total_debt"].fillna(0) + known["equity"]).where(lambda s: s > 0)
    now, last = cap.iloc[-1], known.iloc[-1]
    out = {"capital_growth": np.nan, "gross_to_capital": float(last["gross_profit"] / now)}
    if len(known) > 1 and last["fiscal_year"] - known.iloc[-2]["fiscal_year"] == 1:
        out["capital_growth"] = float(now / cap.iloc[-2] - 1)
    return out


def past_returns(points: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Two lab-only figures on how the company's own shares did before the decision date, dividends left out.

    Uses only covers already filed at t, so the newest value is about a year old: past_return is the last known
    year and past_worst the worst of up to five. Pairs of values 330 to 400 days apart only. Neither is in FEATS,
    so no model sees them. past_worst needs two known years; anything missing gives NaN, never a guess."""
    known = points[points["filed_on"] <= t].sort_values("float_date")
    recent = known[known["float_date"] > t - pd.DateOffset(months=75)]
    rets = []
    for i in range(1, len(recent)):
        a, b = recent.iloc[i - 1], recent.iloc[i]
        r = per_share_return(a, b) if 330 <= (b["float_date"] - a["float_date"]).days <= 400 else None
        rets.append(np.nan if r is None else min(r, CAP))
    last5 = pd.Series(rets[-5:], dtype=float)
    fresh = len(recent) > 1 and recent.iloc[-1]["float_date"] > t - pd.DateOffset(months=15)
    return {"past_return": float(last5.iloc[-1]) if fresh else np.nan,
            "past_worst": float(last5.min()) if fresh and last5.notna().sum() >= 2 else np.nan}


def filing_speed(known: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Two lab-only figures on how promptly a company published its yearly accounts, public the day they were filed.

    days_to_file runs from the year's end to the filing. It mostly follows size, because the SEC gives small companies
    longer, so days_to_file_change compares it with the company's own year before: above zero means later than usual.
    known: yearly reports already filed at t, sorted by fiscal year. A company whose newest accounts are over a year
    old has not reported its last year yet, so it gets NaN, never a fast time from an older year. No model sees them."""
    end = pd.to_datetime(known["period_end"])
    days = (pd.to_datetime(known["filed_on"]) - end).dt.days.astype(float)
    out = {"days_to_file": np.nan, "days_to_file_change": np.nan}
    if (t - end.iloc[-1]).days <= 366:
        out["days_to_file"] = float(days.iloc[-1])
        if len(known) > 1 and 350 <= (end.iloc[-1] - end.iloc[-2]).days <= 380:
            out["days_to_file_change"] = float(days.iloc[-1] - days.iloc[-2])
    return out


def research_fields(research: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp, value: float) -> dict:
    """Two lab-only figures on research spending: over the company's public value, and over its sales.

    last: the newest yearly accounts public at t. Only the figure for that same year counts, and only if it was filed
    by t. A company that states none is blank, not zero, because many that do research never say how much. No model
    sees either."""
    out = {"research_to_value": np.nan, "research_to_rev": np.nan}
    if research is None or research.empty:
        return out
    d = research[(research["filed_on"] <= t) & (research["period_end"] == pd.Timestamp(last["period_end"]))]
    if d.empty:
        return out
    spent = float(d.iloc[0]["research"])
    out["research_to_value"] = spent / value
    if pd.notna(last["revenue"]) and last["revenue"] > 0:
        out["research_to_rev"] = spent / float(last["revenue"])
    return out


def paid_ahead_fields(paid: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp) -> dict:
    """Two lab-only figures on money customers paid in advance: the amount over a year's sales, and its rise in the year
    over the same sales. That rise is cash taken in that the sales figure does not count yet.

    last: the newest yearly accounts public at t. Only the figure for that same year end counts, and only if filed by t.
    A company that states none is blank, not zero. No model sees either."""
    out = {"paid_ahead_to_rev": np.nan, "paid_ahead_rise": np.nan}
    if paid is None or paid.empty or pd.isna(last["revenue"]) or last["revenue"] <= 0:
        return out
    d = paid[(paid["filed_on"] <= t) & (paid["period_end"] == pd.Timestamp(last["period_end"]))]
    if d.empty:
        return out
    now, before = float(d.iloc[0]["paid_ahead"]), float(d.iloc[0]["before"])
    return {"paid_ahead_to_rev": now / float(last["revenue"]), "paid_ahead_rise": (now - before) / float(last["revenue"])}


def tax_paid_field(tax: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp) -> dict:
    """A lab-only figure: income tax paid in cash over the profit before tax reported for the same year.

    A company tells the tax office about its profit too, under stricter rules, so a high figure backs up the profit in
    the accounts. last: the newest yearly accounts public at t. Only that same year counts, and only if filed by t. Blank
    if either side was not stated or there was no profit before tax. A net refund stays below zero. No model sees it."""
    if tax is None or tax.empty:
        return {"tax_paid_to_profit": np.nan}
    d = tax[(tax["filed_on"] <= t) & (tax["period_end"] == pd.Timestamp(last["period_end"])) & (tax["pretax"] > 0)]
    return {"tax_paid_to_profit": np.nan if d.empty else float(d.iloc[0]["tax_paid"]) / float(d.iloc[0]["pretax"])}


def overhead_field(overhead: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp, value: float) -> dict:
    """A lab-only figure: a year's selling, marketing and head office costs over the company's public value.

    last: the newest yearly accounts public at t. Only the figure for that same year counts, and only if filed by t.
    A company that states none is blank, not zero. No model sees it."""
    if overhead is None or overhead.empty:
        return {"overhead_to_value": np.nan}
    d = overhead[(overhead["filed_on"] <= t) & (overhead["period_end"] == pd.Timestamp(last["period_end"]))]
    return {"overhead_to_value": np.nan if d.empty else float(d.iloc[0]["overhead"]) / value}


def tax_doubt_field(doubts: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp) -> dict:
    """A lab-only figure: how far managers' doubt about ever using their tax credits eased in the year, as a share of
    those credits. Above nought means they now expect profits they did not expect a year before.

    last: the newest yearly accounts public at t. Only that same year end counts, and only if filed by t. Blank if no doubt
    was stated, or if there was none a year earlier to ease. No model sees it."""
    if doubts is None or doubts.empty:
        return {"tax_doubt_eased": np.nan}
    d = doubts[(doubts["filed_on"] <= t) & (doubts["period_end"] == pd.Timestamp(last["period_end"])) & (doubts["before"] > 0)]
    return {"tax_doubt_eased": np.nan if d.empty else float(d.iloc[0]["before"]) - float(d.iloc[0]["doubt"])}


def quarter_field(quarters: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp, value: float) -> dict:
    """A lab-only figure: how much more operating profit the newest quarter made than the same quarter a year before,
    over the company's public value. It is news from after the yearly accounts that every other figure rests on.

    last: the newest yearly accounts public at t. Only a quarter that ended after them and at most 150 days before t
    counts, and only if filed by t, so an old quarter is never read as news. Blank otherwise. No model sees it."""
    if quarters is None or quarters.empty:
        return {"quarter_profit_rise": np.nan}
    q = quarters[(quarters["filed_on"] <= t) & (quarters["period_end"] > pd.Timestamp(last["period_end"]))
                 & (quarters["period_end"] >= t - pd.Timedelta(days=150))].sort_values("period_end")
    return {"quarter_profit_rise": np.nan if q.empty else float(q.iloc[-1]["profit"] - q.iloc[-1]["before"]) / value}


def worn_field(worn: pd.DataFrame | None, last: pd.Series, t: pd.Timestamp) -> dict:
    """A lab-only figure: the share of its buildings' and equipment's cost a company has written off. Near one means old
    equipment, near nought new.

    last: the newest yearly accounts public at t. Only that same year end counts, and only if filed by t. Blank if not
    stated. No model sees it."""
    if worn is None or worn.empty:
        return {"equipment_worn": np.nan}
    d = worn[(worn["filed_on"] <= t) & (worn["period_end"] == pd.Timestamp(last["period_end"]))]
    return {"equipment_worn": np.nan if d.empty else float(d.iloc[0]["worn"])}


def why_missing(points: pd.DataFrame, t: pd.Timestamp, days: int = WINDOW) -> tuple[str, int]:
    """For the audit only: why outcome() found no result, and how many days off the nearest cover value is.

    Dates only, never a value or a return, and no cover dated after August 2021 is looked at."""
    dated = points.loc[points["float_date"] <= pd.Timestamp("2021-08-31"), "float_date"]
    for label, d in (("start", t), ("end", t + pd.DateOffset(months=12))):
        off = (dated - d).dt.days
        if off.empty or off.abs().min() > days:
            return label, int(off.loc[off.abs().idxmin()]) if len(off) else 9999
    return "units", 0


def cohort_rows(cik, points, divs, fund, dates, delisted_on, distress, fix_units: bool = True,
                days: int = WINDOW, research: pd.DataFrame | None = None,
                advance: pd.DataFrame | None = None, tax: pd.DataFrame | None = None,
                overhead: pd.DataFrame | None = None, doubts: pd.DataFrame | None = None,
                quarters: pd.DataFrame | None = None, worn: pd.DataFrame | None = None) -> list[dict]:
    feats = fundamentals.annual_features(fund)
    raw = fund.assign(filed_on=pd.to_datetime(fund["filed_on"])).sort_values("fiscal_year")
    rows = []
    for t in dates:
        last = eligible(points, t, delisted_on)
        f = fundamentals.as_of(feats, t) if last is not None else None
        if f is None:
            continue
        public = raw[raw["filed_on"] <= t]
        r = public.iloc[-1]
        fl = true_float(last["float_usd"], last["shares"], r) if fix_units else last["float_usd"]
        if fl < MIN_FLOAT:  # only looked big enough because of the units
            continue
        fcf = float(r["cfo"]) - (0.0 if pd.isna(r["capex"]) else float(r["capex"]))
        dk = divs[(divs["filed_on"] <= t) & (divs["period_end"] > t - pd.DateOffset(months=20))]
        div = float(dk.sort_values("period_end").iloc[-1]["div"]) if not dk.empty else 0.0
        ret, known_on, kind = outcome(points, t, delisted_on, distress, days)
        fut = divs[(divs["period_end"] > t) & (divs["period_end"] <= t + pd.DateOffset(months=12))]
        paid = float(fut.iloc[0]["div"]) if not fut.empty else 0.0
        rows.append({"cik": cik, "as_of": t, **f.to_dict(), "log_float": np.log10(fl),
                     "earnings_yield": float(r["net_income"]) / fl, "fcf_yield": fcf / fl,
                     "div_yield": div / fl, "fcf": fcf, "div": div, **capital_fields(public), **past_returns(points, t),
                     **filing_speed(public, t), **research_fields(research, r, t, fl),
                     **paid_ahead_fields(advance, r, t), **tax_paid_field(tax, r, t),
                     **overhead_field(overhead, r, t, fl), **tax_doubt_field(doubts, r, t),
                     **quarter_field(quarters, r, t, fl), **worn_field(worn, r, t),
                     "why_missing": why_missing(points, t, days) if kind == "missing" else None,
                     "ret": ret, "known_on": known_on, "kind": kind, "div_ret": min(paid / fl, 0.08),
                     "start_value": start_value(points, t, days)})
    return rows


def fit(train: pd.DataFrame):
    y = train.groupby("as_of")["ret"].rank(pct=True)
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=50,
                                         l2_regularization=1.0, random_state=0).fit(train[FEATS], y)


def quality_gate(cohort: pd.DataFrame) -> pd.Series:
    """Try 3: above-median return on capital and below-median debt among companies known at that date."""
    return (cohort["roic"] > cohort["roic"].median()) & (cohort["net_debt_to_op"] < cohort["net_debt_to_op"].median())


def pick(cohort: pd.DataFrame, train: pd.DataFrame, gate: bool = False) -> pd.DataFrame:
    t = cohort["as_of"].iloc[0]
    if (train["known_on"] > t).any() or (train["as_of"] >= t).any():
        raise AssertionError("look-ahead: training outcome not public at decision date")
    m = fit(train)
    c = cohort.assign(score=m.predict(cohort[FEATS])).sort_values(["score", "cik"], ascending=[False, True])
    if gate:
        c = c[quality_gate(cohort).reindex(c.index)]
    growth = c[(c["rev_growth"] >= 0.10) & (c["fcf"] > 0)].head(N_GROWTH).assign(sleeve="growth")
    rest = c[~c["cik"].isin(growth["cik"])]
    div = rest[(rest["div"] > 0) & (rest["fcf"] >= rest["div"])].head(N_DIVIDEND).assign(sleeve="dividend")
    return pd.concat([growth, div])


def size_weights(h: pd.DataFrame, cap: float = 0.10) -> pd.Series:
    """Try 4: weights in proportion to the float known at the decision date, none above the cap."""
    w = 10 ** h["log_float"]
    w = w / w.sum()
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any() or over.all():
            break
        fixed = w >= cap - 1e-12
        w = w.where(~fixed, cap)
        w[~fixed] *= (1 - cap * fixed.sum()) / w[~fixed].sum()
    return w


def summarise_weighted(h: pd.DataFrame, w: pd.Series, prev: dict) -> dict:
    """Same outcomes and cost rate as summarise, with weights. prev: last year's {cik: weight after its return}."""
    now = dict(zip(h["cik"], w, strict=True))
    traded = sum(abs(now.get(c, 0) - prev.get(c, 0)) for c in set(now) | set(prev)) if prev else 1.0
    grown = w * (1 + h["ret"])
    return {"price": (w * h["ret"]).sum() - COST * traded, "total": (w * (h["ret"] + h["div_ret"])).sum() - COST * traded,
            "traded": traded, "top": float(w.max()),
            "after": dict(zip(h["cik"], grown / grown.sum() if grown.sum() > 0 else w, strict=True))}


def summarise(h: pd.DataFrame, prev: set) -> dict:
    turnover = 1 - len(prev & set(h["cik"])) / max(len(h), 1)
    cost = 2 * COST * turnover if prev else COST
    alt = h["ret"].where(~h["kind"].isin(["acquired"]), 0.2).where(~h["kind"].isin(["missing", "unclear"]), 0.0)
    return {"price": h["ret"].mean() - cost, "total": (h["ret"] + h["div_ret"]).mean() - cost,
            "alt": (alt + h["div_ret"]).mean() - cost, "turnover": turnover,
            "kinds": h["kind"].value_counts().to_dict(),
            "growth": h[h["sleeve"] == "growth"]["ret"].mean(), "dividend": h[h["sleeve"] == "dividend"]["ret"].mean()}


def fund_frame(rows: list[dict]) -> pd.DataFrame:
    """Rows from sec.parse_annual_fundamentals in the shape the database gives them."""
    f = pd.DataFrame(rows)
    num = [c for c in f.columns if c not in ("cik", "period_end", "filed_on", "source")]
    f[num] = f[num].apply(pd.to_numeric, errors="coerce").astype(float)
    return f


def compare_rows(old: list[dict], new: list[dict]) -> list[dict]:
    """For the audit of the parser change: each figure of each year both versions hold, whether it is blank and moved."""
    was = {r["fiscal_year"]: r for r in old}
    skip = {"cik", "fiscal_year", "period_end", "filed_on", "source"}
    return [{"fiscal_year": r["fiscal_year"], "field": k, "blank_old": was[r["fiscal_year"]][k] is None, "blank_new": v is None,
             "changed": None not in (v, was[r["fiscal_year"]][k]) and abs(v - was[r["fiscal_year"]][k]) > 0.01 * abs(v)}
            for r in new if r["fiscal_year"] in was for k, v in r.items() if k not in skip]


def compare_accounts(conn) -> pd.DataFrame:
    """Old and new parser on the SEC file, 2012 to 2019 accounts (all public by June 2020) of companies in the test."""
    import requests

    ciks = dataset._read(conn, f"select distinct cik from {config.SCHEMA}.fundamentals")
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    rows = []
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(sec.BULK_FACTS_URL, headers={"User-Agent": ua}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        zf = zipfile.ZipFile(tmp.name)
        names = set(zf.namelist())
        for cik in ciks["cik"]:
            nm = f"CIK{int(cik):010d}.json"
            if nm in names:
                facts = json.loads(zf.read(nm))
                try:  # the test only holds companies with at least this much publicly held
                    big = any(p["float_usd"] >= MIN_FLOAT for p in sec.parse_float_per_share(facts))
                except (KeyError, ValueError):
                    continue
                if big:
                    rows += compare_rows(sec.parse_annual_fundamentals(facts, window=None), sec.parse_annual_fundamentals(facts))
    d = pd.DataFrame(rows)
    d = d[d["fiscal_year"].between(2012, 2019)]
    return d.groupby("field")[["blank_old", "blank_new", "changed"]].mean().assign(n=d.groupby("field").size()).reset_index()


def load(conn, last_decision: pd.Timestamp | None = None, reparse: bool = False, fix_units: bool = True,
         fix_dates: bool = True, fix_shares: bool = True):
    """Panel of June cohorts, T-bill yields, companies and decision dates; none after last_decision.

    reparse reads each company's accounts from the SEC file with today's parser instead of the database, for the audit
    of a parser change. fix_units=False keeps company sizes as misfiled, as every result up to strategy 30 had them.
    fix_shares=False divides by the yearly report's own share count, as every result up to strategy 43 did.
    fix_dates=False keeps cover dates as misfiled and the 31-day window, as every result up to strategy 38 had them."""
    import requests

    fund = dataset._read(conn, f"select * from {config.SCHEMA}.fundamentals")
    comp = dataset._read(conn, f"select cik, name, ticker, sector from {config.SCHEMA}.companies").set_index("cik")
    dl = dataset._read(conn, f"select cik, delisted_on, distress from {config.SCHEMA}.delistings").set_index("cik")
    num = [c for c in fund.columns if c not in ("cik", "period_end", "filed_on", "source")]
    fund[num] = fund[num].apply(pd.to_numeric, errors="coerce").astype(float)
    funds = dict(tuple(fund.groupby("cik")))
    today = pd.Timestamp.today().normalize()
    end = min(today, last_decision or today)
    dates = [d for d in (pd.Timestamp(y, 6, 30) for y in range(2010, today.year + 1)) if d <= end]
    rows = []
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(sec.BULK_FACTS_URL, headers={"User-Agent": ua}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        zf = zipfile.ZipFile(tmp.name)
        names = set(zf.namelist())
        for cik, f in funds.items():
            nm = f"CIK{int(cik):010d}.json"
            if nm not in names:
                continue
            facts = json.loads(zf.read(nm))
            try:
                covers = parse_covers(facts) if fix_dates else sec.parse_float_per_share(facts)
                pts = pd.DataFrame(june_shares(facts, covers) if fix_shares else covers)
            except (KeyError, ValueError):
                continue
            if pts.empty:
                continue
            if reparse:
                parsed = sec.parse_annual_fundamentals(facts)
                if not parsed:
                    continue
                f = fund_frame(parsed)
            for c in ("float_date", "filed_on"):
                pts[c] = pd.to_datetime(pts[c])
            if last_decision is not None:  # the wider window must not reach further into the locked years than before
                pts = pts[pts["float_date"] <= last_decision + pd.offsets.MonthEnd(13)]
                if pts.empty:
                    continue
            divs = pd.DataFrame(parse_dividends(facts), columns=["period_end", "filed_on", "div", "tag"])
            for c in ("period_end", "filed_on"):
                divs[c] = pd.to_datetime(divs[c])
            spent = pd.DataFrame(parse_research(facts), columns=["period_end", "filed_on", "research"])
            for c in ("period_end", "filed_on"):
                spent[c] = pd.to_datetime(spent[c])
            advance = pd.DataFrame(parse_paid_ahead(facts), columns=["period_end", "filed_on", "paid_ahead", "before"])
            for c in ("period_end", "filed_on"):
                advance[c] = pd.to_datetime(advance[c])
            tax = pd.DataFrame(parse_tax_paid(facts), columns=["period_end", "filed_on", "tax_paid", "pretax"])
            for c in ("period_end", "filed_on"):
                tax[c] = pd.to_datetime(tax[c])
            over = pd.DataFrame(parse_overhead(facts), columns=["period_end", "filed_on", "overhead"])
            for c in ("period_end", "filed_on"):
                over[c] = pd.to_datetime(over[c])
            doubts = pd.DataFrame(parse_tax_doubt(facts), columns=["period_end", "filed_on", "doubt", "before"])
            for c in ("period_end", "filed_on"):
                doubts[c] = pd.to_datetime(doubts[c])
            quarters = pd.DataFrame(parse_quarters(facts), columns=["period_end", "filed_on", "profit", "before"])
            for c in ("period_end", "filed_on"):
                quarters[c] = pd.to_datetime(quarters[c])
            worn = pd.DataFrame(parse_worn(facts), columns=["period_end", "filed_on", "worn"])
            for c in ("period_end", "filed_on"):
                worn[c] = pd.to_datetime(worn[c])
            d = dl.loc[cik] if cik in dl.index else None
            when = pd.Timestamp(d["delisted_on"]) if d is not None and pd.notna(d["delisted_on"]) else None
            flag = None if d is None or pd.isna(d["distress"]) else bool(d["distress"])
            window = WINDOW if fix_dates else OLD_WINDOW
            books = bankruptcy.new_books(facts)  # an outcome, never a feature: see bankruptcy.put_right
            rows += [{**r, "new_books_known": bankruptcy.new_books_known(books, r["as_of"])} for r in
                     cohort_rows(cik, pts, divs, f, dates, when, flag, fix_units, window, spent, advance, tax, over,
                                 doubts, quarters, worn)]
    panel = pd.DataFrame(rows)
    panel[FEATS] = panel[FEATS].astype(float).replace([np.inf, -np.inf], np.nan)
    tb = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3", na_values=".")
    tb.columns = ["d", "v"]
    tb = tb.dropna().assign(d=lambda x: pd.to_datetime(x["d"])).set_index("d")["v"]
    return panel, tb, comp, dates, today
