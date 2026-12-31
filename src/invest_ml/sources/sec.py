"""SEC EDGAR: company list and point-in-time annual fundamentals from XBRL company facts.

Point-in-time rule: for each fiscal period we keep the value as FIRST filed, with its filing
date, so later restatements never leak into features for earlier dates.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import requests

from .. import config

TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
BULK_FACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# The SEC allows at most 10 requests a second.
_MIN_INTERVAL = 0.12
_last_call = 0.0

# Field -> XBRL concepts in priority order. Companies switch concepts over time (e.g. ASC 606),
# so each period takes the first concept that has a value for it.
FLOW_CONCEPTS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    # The second is what many companies used in their own report until about 2018; the total then came only a year later.
    "cfo": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}
INSTANT_CONCEPTS: dict[str, list[str]] = {
    "total_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
}


def _get(url: str) -> dict:
    global _last_call
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    wait = _MIN_INTERVAL - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        _last_call = time.monotonic()
        r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"}, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def fetch_company_list() -> list[dict]:
    """Currently listed US companies. Delisted ones must be added from another source."""
    data = _get(TICKERS_URL)
    fields = data["fields"]
    out = []
    for row in data["data"]:
        rec = dict(zip(fields, row, strict=True))
        out.append({
            "cik": int(rec["cik"]),
            "ticker": rec.get("ticker"),
            "name": rec.get("name") or "",
            "exchange": rec.get("exchange"),
            "is_active": True,
        })
    return out


def fetch_company_facts(cik: int) -> dict:
    return _get(FACTS_URL.format(cik=cik))


def fetch_submissions(cik: int) -> dict:
    return _get(SUBMISSIONS_URL.format(cik=cik))


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _annual_points(units: dict, instant: bool) -> dict[date, tuple[float, date]]:
    """end_date -> (value, first filed date), from 10-K filings only."""
    best: dict[date, tuple[float, date]] = {}
    for unit_name, points in units.items():
        if unit_name not in ("USD", "shares"):
            continue
        for p in points:
            if not str(p.get("form", "")).startswith("10-K"):
                continue
            end = _d(p["end"])
            if not instant:
                if "start" not in p:
                    continue
                days = (end - _d(p["start"])).days
                if not 340 <= days <= 380:
                    continue
            filed = _d(p["filed"])
            cur = best.get(end)
            if cur is None or filed < cur[1]:
                best[end] = (float(p["val"]), filed)
    return best


# A year's accounts are the figures in its own report: those filed within this many days of the first filing that shows
# its sales or profit. Next year's report comes about a year later, so its comparatives never get in.
REPORT_WINDOW = timedelta(days=90)


def parse_annual_fundamentals(facts: dict, window: timedelta | None = REPORT_WINDOW) -> list[dict]:
    """Turn a companyfacts JSON into one point-in-time row per fiscal year.

    With a window, a figure or a tag that first appears in a later year's report is left out: before, one such figure
    delayed the whole row by a year or more, and a later tag (the 2018 sales rule) replaced the figure first reported.
    window=None gives the old rows, for the audit that compares the two."""
    cik = int(facts["cik"])
    gaap = facts.get("facts", {}).get("us-gaap", {})
    by_end: dict[date, dict] = {}
    first: dict[date, date] = {}  # period end -> first filing that shows its sales or profit
    for concept in FLOW_CONCEPTS["revenue"] + FLOW_CONCEPTS["net_income"]:
        for end, (_, filed) in _annual_points(gaap.get(concept, {}).get("units", {}), False).items():
            first[end] = min(filed, first.get(end, filed))

    def collect(concept_map: dict[str, list[str]], instant: bool) -> None:
        for field, concepts in concept_map.items():
            for concept in concepts:
                node = gaap.get(concept)
                if not node:
                    continue
                for end, (val, filed) in _annual_points(node.get("units", {}), instant).items():
                    if window is not None and end in first and filed > first[end] + window:
                        continue  # first shown in a later report: not part of this year's own accounts
                    row = by_end.setdefault(end, {})
                    if field not in row:  # first concept in priority order wins
                        row[field] = (val, filed)

    collect(FLOW_CONCEPTS, instant=False)
    collect(INSTANT_CONCEPTS, instant=True)

    rows = []
    for end, fields in sorted(by_end.items()):
        if "revenue" not in fields and "net_income" not in fields:
            continue  # balance-sheet-only dates (e.g. prior-year comparatives) are not periods
        filed_on = max(f for _, f in fields.values())  # usable only once every field was public
        row = {
            "cik": cik,
            "fiscal_year": end.year,
            "period_end": end,
            "filed_on": filed_on,
            "source": "sec_companyfacts",
        }
        for field in list(FLOW_CONCEPTS) + list(INSTANT_CONCEPTS):
            row[field] = fields[field][0] if field in fields else None
        rows.append(row)

    # One row per fiscal_year (the table key): keep the latest period end in a year.
    dedup: dict[int, dict] = {}
    for r in rows:
        dedup[r["fiscal_year"]] = r
    return list(dedup.values())


def latest_annual_reports(submissions: dict, since: date | None = None) -> list[dict]:
    """10-K filings listed in a company's submissions JSON (recent block only)."""
    recent = submissions.get("filings", {}).get("recent", {})
    out = []
    for i, form in enumerate(recent.get("form", [])):
        if form != "10-K":
            continue
        filed = _d(recent["filingDate"][i])
        if since and filed < since:
            continue
        acc = recent["accessionNumber"][i]
        out.append({
            "accession": acc,
            "form": form,
            "filed_on": filed,
            "primary_document": recent["primaryDocument"][i],
            "url": (
                f"https://www.sec.gov/Archives/edgar/data/{int(submissions['cik'])}/"
                f"{acc.replace('-', '')}/{recent['primaryDocument'][i]}"
            ),
        })
    return out


class DocumentGone(RuntimeError):
    """The SEC answered 404 or 410: this document is not served any more. Other errors still raise."""


class DocumentUnavailable(RuntimeError):
    """The SEC kept answering 429 or 5xx after retries: try this document again on a later run."""


def fetch_document_text(url: str) -> str:
    """Download a filing document and strip it to plain text. Raises as fetch_document does."""
    return plain_text(fetch_document(url))


def plain_text(page: str) -> str:
    import html
    import re

    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", page)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fetch_document(url: str) -> str:
    """Download a filing document as it is.

    Raises DocumentGone on 404/410, and DocumentUnavailable if 429 or 5xx persists after retries.
    """
    global _last_call
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    wait = _MIN_INTERVAL - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        _last_call = time.monotonic()
        r = requests.get(url, headers={"User-Agent": ua}, timeout=120)
        if r.status_code == 429 or r.status_code >= 500:
            if attempt < 3:
                time.sleep(2 ** attempt)
            continue
        break
    else:
        raise DocumentUnavailable(f"{r.status_code} for {url}")
    if r.status_code in (404, 410):
        raise DocumentGone(f"{r.status_code} for {url}")
    r.raise_for_status()
    return r.text


def parse_float_per_share(facts: dict) -> list[dict]:
    """Public float per share from 10-K cover pages, one row per float measurement date.

    value = dei:EntityPublicFloat / dei:EntityCommonStockSharesOutstanding from the same filing
    (matched by accession). First-reported only: each float date keeps the earliest 10-K that
    gave it, with that filing's date, so later amendments never change history. Used only for
    labels (outcomes), never as a feature.
    """
    cik = int(facts["cik"])
    dei = facts.get("facts", {}).get("dei", {})
    fl = dei.get("EntityPublicFloat", {}).get("units", {}).get("USD", [])
    sh = dei.get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])
    shares_by_accn: dict[str, dict[str, float]] = {}
    for p in sh:
        try:
            accn, end, val = str(p["accn"]), str(p["end"]), float(p["val"])
        except (KeyError, TypeError, ValueError):
            continue
        if val > 0:
            shares_by_accn.setdefault(accn, {})[end] = shares_by_accn.get(accn, {}).get(end, 0.0) + val
    best: dict[date, dict] = {}
    for p in fl:
        if not str(p.get("form", "")).startswith("10-K"):
            continue
        try:
            accn, end, filed, val = str(p["accn"]), _d(p["end"]), _d(p["filed"]), float(p["val"])
        except (KeyError, TypeError, ValueError):
            continue
        counts = shares_by_accn.get(accn)
        if val <= 0 or filed < end or not counts:
            continue
        shares = counts[max(counts)]  # latest share-count date on that cover
        cur = best.get(end)
        if cur is None or filed < cur["filed_on"]:
            best[end] = {"cik": cik, "float_date": end, "float_usd": val, "shares": shares,
                         "value_per_share": val / shares, "filed_on": filed}
    return [best[k] for k in sorted(best)]


def parse_public_float(facts: dict) -> list[dict]:
    """Public float from 10-K cover pages (dei:EntityPublicFloat), one row per measurement date.

    Point in time: each measurement date keeps the value as FIRST filed, with that filing's date,
    so a later 10-K/A or restated cover never changes what the replay could see earlier.
    """
    cik = int(facts["cik"])
    node = facts.get("facts", {}).get("dei", {}).get("EntityPublicFloat")
    if not node:
        return []
    best: dict[date, dict] = {}
    for p in node.get("units", {}).get("USD", []):
        form = str(p.get("form", ""))
        if not form.startswith("10-K"):
            continue
        try:
            end, filed, val = _d(p["end"]), _d(p["filed"]), float(p["val"])
        except (KeyError, TypeError, ValueError):
            continue
        if val <= 0 or filed < end:
            continue  # a float "measured" after its own filing date is a data error
        cur = best.get(end)
        if cur is None or filed < cur["filed_on"]:
            best[end] = {"cik": cik, "float_date": end, "value_usd": val, "filed_on": filed, "form": form}
    return [best[k] for k in sorted(best)]
