"""Why each company left the market, from SEC filings alone (free).

Uses the SEC's bulk submissions file, which lists every filing by every registrant, including
companies that no longer exist. For each annual reporter that stopped filing after a delisting
or deregistration notice, the reason is read from its 8-K items around that date:

  1.03 bankruptcy or receivership                 -> bankruptcy      (distress)
  5.01 change in control, or merger/tender forms   -> acquired        (not distress)
  3.01 notice of delisting / failure of a listing  -> exchange_removal (distress)
       rule, with no change in control
  Form 15 deregistration only                      -> voluntary       (unclear, excluded)
  anything else                                    -> unknown         (unclear, excluded)

Bankruptcy outranks a takeover, because distressed firms are often sold in bankruptcy. Two slips are undone
(30 Dec 2026), both read from the items and forms alone:
  1.03 typed on the day a deal closed (ClubCorp 2017, Vista Outdoor 2024): see slip_not_bankruptcy
  3.01 filed because the shares were swapped or bought out, not thrown off (Tessera 2016): see swapped_not_removed
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable, Iterator
from datetime import date, timedelta

DELIST_FORMS = {"25-NSE", "25", "15-12B", "15-12G", "15-15D"}
EXCHANGE_FORMS = {"25-NSE", "25"}
PERIODIC_FORMS = {"10-K", "10-Q", "10-K405", "10-KSB", "10-QSB", "20-F", "40-F"}
MERGER_FORMS = {"DEFM14A", "DEFM14C", "SC TO-T", "SC 14D9", "SC TO-T/A", "SC 14D9/A", "S-4"}
BULK_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"

LOOKBACK = timedelta(days=365)
AFTER = timedelta(days=45)
STILL_REPORTING = timedelta(days=120)
TARGET_FORMS = {"DEFM14A", "DEFM14C", "SC TO-T", "SC 14D9", "SC TO-T/A", "SC 14D9/A"}  # filed by or about the company sold
DEAL_DAYS = timedelta(days=7)
DEREG_FORMS = {"15-12B", "15-12G", "15-15D"}
DEREG_DAYS = timedelta(days=30)


def _d(s: str) -> date:
    return date.fromisoformat(s[:10])


def _filings(sub: dict) -> list[dict]:
    r = sub.get("filings", {}).get("recent", {})
    forms = r.get("form", [])
    out = []
    for i, form in enumerate(forms):
        out.append({
            "form": form,
            "filed": _d(r["filingDate"][i]),
            "items": r.get("items", [""] * len(forms))[i] or "",
            "accession": r.get("accessionNumber", [""] * len(forms))[i],
        })
    return out


def _items(f: dict) -> set[str]:
    return {s.strip() for s in f["items"].split(",") if s.strip()}


def slip_not_bankruptcy(fl: list[dict], ev_bk: list[dict], delisted_on: date) -> bool:
    """The company never reported a bankruptcy until the week its shares left, and a buyer is on file.

    A real one is reported when the company goes to court, weeks or more before its shares leave, and usually again.
    Needs all three: one bankruptcy notice in the company's whole filing list, within a week of the delisting; no
    earlier one; and either a change in control in that same notice or a merger or tender document in the year before,
    from a deal still alive (see deal_alive; Majestic Capital 2011 had merger papers, but the deal was called off)."""
    if len([f for f in fl if f["form"].startswith("8-K") and "1.03" in _items(f)]) != 1:
        return False
    f = ev_bk[0]
    return abs(f["filed"] - delisted_on) <= DEAL_DAYS and ("5.01" in _items(f) or deal_alive(fl, f, delisted_on))


def deal_alive(fl: list[dict], notice: dict, delisted_on: date) -> bool:
    """Merger papers are on file in the year before the notice, and the deal went through: the company gave up its
    registration within 30 days of its shares leaving, and no 8-K filed after the first merger paper and before the
    notice says an agreement ended (1.02) without a new one signed (1.01)."""
    papers = [x["filed"] for x in fl if x["form"] in TARGET_FORMS and delisted_on - LOOKBACK <= x["filed"] <= notice["filed"]]
    if not papers:
        return False
    closed = any(x["form"] in DEREG_FORMS and abs(x["filed"] - delisted_on) <= DEREG_DAYS for x in fl)
    ended = any(x["form"].startswith("8-K") and min(papers) <= x["filed"] < notice["filed"]
                and "1.02" in _items(x) and "1.01" not in _items(x) for x in fl)
    return closed and not ended


def swapped_not_removed(ev_rule: list[dict], delisted_on: date) -> bool:
    """The exchange notice belongs to a finished deal: within a week of the delisting, the same notice says that
    holders' rights changed (3.03, shares turned into cash or another company's shares), or, on or after the day the
    shares left, that a deal was completed (2.01). A 2.01 before that day can be a failing company selling its assets."""
    return any(abs(f["filed"] - delisted_on) <= DEAL_DAYS and
               ("3.03" in _items(f) or ("2.01" in _items(f) and f["filed"] >= delisted_on)) for f in ev_rule)


def classify(sub: dict, active_ciks: set[int] | None = None) -> dict | None:
    """Return a delisting row for a company that left the market, else None."""
    cik = int(sub["cik"])
    if active_ciks and cik in active_ciks:
        return None  # still listed today (e.g. moved exchange, which also files a Form 25)
    fl = _filings(sub)
    if not any(f["form"] in PERIODIC_FORMS for f in fl):
        return None  # not an operating company that reported to shareholders
    exits = [f for f in fl if f["form"] in DELIST_FORMS]
    if not exits:
        return None
    last_exit = max(exits, key=lambda f: f["filed"])
    exit_date = last_exit["filed"]
    later_periodic = [f for f in fl if f["form"] in PERIODIC_FORMS and f["filed"] > exit_date + STILL_REPORTING]
    if later_periodic:
        return None  # kept reporting long afterwards, so it did not disappear
    # delisting date: the first exchange-delisting notice in this final episode, else the deregistration
    episode = [f for f in exits if f["filed"] >= exit_date - LOOKBACK]
    exch = [f for f in episode if f["form"] in EXCHANGE_FORMS]
    delisted_on = min(f["filed"] for f in (exch or episode))

    lo, hi = delisted_on - LOOKBACK, delisted_on + AFTER
    window = [f for f in fl if lo <= f["filed"] <= hi]
    eights = [f for f in window if f["form"].startswith("8-K")]

    ev_bk = [f for f in eights if "1.03" in _items(f)]
    ev_ctrl = [f for f in eights if "5.01" in _items(f)] + [f for f in window if f["form"] in MERGER_FORMS]
    ev_rule = [f for f in eights if "3.01" in _items(f)]

    if ev_bk and slip_not_bankruptcy(fl, ev_bk, delisted_on):
        reason, distress, ev = "acquired", False, ev_bk
    elif ev_bk:
        reason, distress, ev = "bankruptcy", True, ev_bk
    elif ev_ctrl:
        reason, distress, ev = "acquired", False, ev_ctrl
    elif ev_rule and exch and swapped_not_removed(ev_rule, delisted_on):
        reason, distress, ev = "acquired", False, ev_rule
    elif ev_rule and exch:
        reason, distress, ev = "exchange_removal", True, ev_rule
    elif not exch:
        reason, distress, ev = "voluntary", None, episode
    else:
        reason, distress, ev = "unknown", None, exch

    return {
        "cik": cik,
        "delisted_on": delisted_on,
        "reason": reason,
        "distress": distress,
        "evidence": [
            {"form": f["form"], "filed": f["filed"].isoformat(), "items": f["items"], "accession": f["accession"]}
            for f in sorted(ev, key=lambda f: f["filed"])[:6]
        ],
        "_name": sub.get("name") or "",
        "_former_names": [n.get("name") for n in sub.get("formerNames", []) if n.get("name")],
        "_tickers": sub.get("tickers") or [],
        "_exchanges": sub.get("exchanges") or [],
        "_sic": sub.get("sic") or None,
    }


def iter_bulk(zip_bytes_or_path, active_ciks: set[int]) -> Iterator[dict]:
    """Stream the bulk submissions zip and yield delisting rows."""
    zf = zipfile.ZipFile(zip_bytes_or_path if not isinstance(zip_bytes_or_path, bytes)
                         else io.BytesIO(zip_bytes_or_path))
    for name in zf.namelist():
        if "-submissions-" in name or not name.startswith("CIK"):
            continue  # older-filing pages: the recent block covers the years around a delisting
        raw = zf.read(name)
        if b'"25' not in raw and b'"15-1' not in raw:
            continue  # cheap pre-filter: no delisting or deregistration forms at all
        try:
            sub = json.loads(raw)
        except json.JSONDecodeError:
            continue
        row = classify(sub, active_ciks)
        if row:
            yield row


def company_rows(rows: Iterable[dict]) -> list[dict]:
    """Rows for invest_ml.companies so delisted firms join the universe."""
    out = []
    for r in rows:
        out.append({
            "cik": r["cik"],
            "ticker": (r["_tickers"] or [None])[0],
            "name": r["_name"],
            "exchange": (r["_exchanges"] or [None])[0],
            "sic": r["_sic"],
            "is_active": False,
            "delisted_on": r["delisted_on"],
            "aliases": [n for n in r["_former_names"] if n and n != r["_name"]] or None,
        })
    return out


def delisting_rows(rows: Iterable[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def takeovers_counted_as_failures(zip_path, recorded: dict[int, date]) -> list[dict]:
    """Companies recorded as distress that the rules above call takeovers. recorded: cik -> recorded delisting date.

    Only the reason may change: if the SEC file now gives another date, the company is left as recorded."""
    zf, out = zipfile.ZipFile(zip_path), []
    names = set(zf.namelist())
    for cik in sorted(recorded):
        name = f"CIK{cik:010d}.json"
        if name in names and (row := classify(json.loads(zf.read(name)))):
            if row["reason"] == "acquired" and row["delisted_on"] == recorded[cik]:
                out.append(row)
    return out
