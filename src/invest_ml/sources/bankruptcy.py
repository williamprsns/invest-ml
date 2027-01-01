"""Companies whose old shares were cancelled in a bankruptcy while the company itself carried on, for the lab only.

No risk model, label or feature uses this. A company that leaves the market in a bankruptcy is already a total loss in
the lab. One that comes back under the same SEC number is not: its new shares are compared with the old ones, and that
can read as a gain of 300% (Chesapeake and Noble, June 2020). Only dates and item numbers of 8-K reports are used:

  1.03  bankruptcy or receivership
  3.03  the rights of shareholders were changed
  3.02 or 5.01  new shares were handed out outside a public sale, or control of the company changed hands
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterable

import pandas as pd

COURT = pd.DateOffset(months=15)  # how long before the decision the bankruptcy may have been reported
COLUMNS = ["cik", "filed", "items"]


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


def cancelled_on(events: pd.DataFrame, t: pd.Timestamp) -> pd.Timestamp | None:
    """The day a company reported that its old shares were cancelled, if that was in the year after t. Else None.

    events: one company's reports. Needs both a bankruptcy reported from 15 months before t, and, on or after that day,
    a report that shareholders' rights were changed together with new shares or a change of control."""
    end = t + pd.DateOffset(months=12)
    court = events[events["items"].map(lambda i: "1.03" in i) & (events["filed"] > t - COURT) & (events["filed"] <= end)]
    if court.empty:
        return None
    new = events[events["items"].map(lambda i: "3.03" in i and bool(i & {"3.02", "5.01"})) & (events["filed"] > t)
                 & (events["filed"] <= end) & (events["filed"] >= court["filed"].min())]
    return None if new.empty else new["filed"].min()


def put_right(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """The panel with a total loss wherever the old shares were cancelled in the year. Only outcomes change, and only for
    companies that did not leave the market; nothing a strategy picks on does. Same kind as any other failure."""
    by = dict(tuple(events.groupby("cik")))
    out = panel.copy()
    for i, r in panel[panel["cik"].isin(by) & panel["kind"].isin(["float", "missing"])].iterrows():
        day = cancelled_on(by[r["cik"]], r["as_of"])
        if day is not None:
            out.loc[i, ["ret", "known_on", "kind"]] = [-1.0, day, "distress"]
    return out
