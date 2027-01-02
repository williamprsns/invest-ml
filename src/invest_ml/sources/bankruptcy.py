"""Companies whose old shares were cancelled in a bankruptcy while the company itself carried on, for the lab only.

No risk model, label or feature uses this. A company that leaves the market in a bankruptcy is already a total loss in
the lab. One that comes back under the same SEC number is not: its new shares are compared with the old ones, and that
can read as a gain of 300% (Chesapeake and Noble, June 2020). Two things must both hold, from dates and names only:

1. A bankruptcy report (8-K item 1.03) from 15 months before the decision to the end of the year held.
2. A sign, in the year held, that the old owners lost the company. Either its accounts started afresh: the accounting
   rules ask for that only when the old owners end up with less than half of it. Or one 8-K lists all three of new
   shares handed out outside a public sale (3.02), changed shareholders' rights (3.03) and a change of control (5.01).
"""

from __future__ import annotations

import json
import re
import zipfile
from collections.abc import Iterable

import pandas as pd

COURT = pd.DateOffset(months=15)  # how long before the decision the bankruptcy may have been reported
COLUMNS = ["cik", "filed", "items"]
LOST = {"3.02", "3.03", "5.01"}
# What a company states when its books start afresh. Not liabilities: an arm of a healthy company can state those. Not
# ReorganizationValue either: companies still in court use it for other things.
NEW_BOOKS = re.compile(r"FreshStartAdjustment|Postconfirmation(?!.*(Liabilit|Debt|Payable))")


def _items(text) -> frozenset[str]:
    return frozenset(s.strip() for s in str(text or "").split(",") if s.strip())


def reports(pages: Iterable[dict]) -> list[tuple[pd.Timestamp, frozenset[str]]]:
    """Every 8-K that lists item 1.03 or 3.03, oldest first. Corrections (8-K/A) are left out: the first one counts."""
    out = []
    for p in pages:
        for form, filed, items in zip(p.get("form", []), p.get("filingDate", []), p.get("items", []), strict=False):
            if form == "8-K" and (found := _items(items)) & {"1.03", "3.03"}:
                out.append((pd.Timestamp(filed), found))
    return sorted(out, key=lambda r: (r[0], sorted(r[1])))


def read_bulk(path, ciks: Iterable[int]) -> pd.DataFrame:
    """reports() of each company, from the SEC's bulk file. Older filings sit on extra pages, which are read too."""
    rows = []
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for cik in sorted({int(c) for c in ciks}):
            nm = f"CIK{cik:010d}.json"
            if nm not in names:
                continue
            filings = json.loads(zf.read(nm)).get("filings", {})
            older = [json.loads(zf.read(f["name"])) for f in filings.get("files", []) if f["name"] in names]
            rows += [(cik, d, i) for d, i in reports([filings.get("recent", {}), *older])]
    return pd.DataFrame(rows, columns=COLUMNS)


def new_books(facts: dict) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Each day a company's accounts started afresh after a bankruptcy, with the day that was first filed."""
    first: dict[str, str] = {}
    for tag, node in facts.get("facts", {}).get("us-gaap", {}).items():
        if NEW_BOOKS.match(tag):
            for p in (p for ps in node.get("units", {}).values() for p in ps):
                first[p["end"]] = min(p["filed"], first.get(p["end"], "9999"))
    return [(pd.Timestamp(d), pd.Timestamp(first[d])) for d in sorted(first)]


def new_books_known(books: list[tuple[pd.Timestamp, pd.Timestamp]], t: pd.Timestamp) -> pd.Timestamp:
    """When it became public that the accounts started afresh in the year after t. NaT if they did not."""
    return next((filed for d, filed in books if t < d <= t + pd.DateOffset(months=12)), pd.NaT)


def cancelled_on(events: pd.DataFrame, t: pd.Timestamp, books_known: pd.Timestamp = pd.NaT) -> pd.Timestamp | None:
    """The day it was public that the old shares had been cancelled in the year after t, or None if they were not.

    events: one company's reports. books_known: new_books_known() of the same company and year."""
    end = t + pd.DateOffset(months=12)
    court = events[events["items"].map(lambda i: "1.03" in i) & (events["filed"] > t - COURT) & (events["filed"] <= end)]
    if court.empty:
        return None
    new = events[events["items"].map(lambda i: i >= LOST) & (events["filed"] > t) & (events["filed"] <= end)
                 & (events["filed"] >= court["filed"].min())]
    days = [*new["filed"], *([books_known] if pd.notna(books_known) else [])]
    return min(days) if days else None


def put_right(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """The panel with a total loss wherever the old shares were cancelled in the year. Only outcomes change, and only for
    companies that did not leave the market; nothing a strategy picks on does. Same kind as any other failure."""
    by = dict(tuple(events.groupby("cik")))
    out = panel.copy()
    for i, r in panel[panel["cik"].isin(by) & panel["kind"].isin(["float", "missing"])].iterrows():
        day = cancelled_on(by[r["cik"]], r["as_of"], r.get("new_books_known", pd.NaT))
        if day is not None:
            out.loc[i, ["ret", "known_on", "kind"]] = [-1.0, day, "distress"]
    return out
