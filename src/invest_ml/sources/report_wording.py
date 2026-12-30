"""How much a company's yearly report changed in wording from the year before. For the strategy lab only.

Cohen, Malloy and Nguyen, "Lazy Prices" (Journal of Finance, 2020). Never use invest_ml.filings_text for this: for years
before 2024 it holds almost only companies that later left the market, so having a figure there gives away who survived.
Here every company the lab can hold is read the same way, listed or not, from the SEC's own list of filings.
No model, label or feature uses it, and nothing filed after the last decision date is ever downloaded.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import re
import time
import zipfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from ..features import text
from . import sec

COLS = ["cik", "as_of", "accession", "accession_before", "filed_on", "wording_same", "report_words", "note"]
MIN_WORDS = 5_000  # a shorter main document points to an exhibit for the accounts, so it is not the report's wording
MAX_AGE = pd.DateOffset(months=15)
WORKERS = 8


def reports(pages: Iterable[dict]) -> pd.DataFrame:
    """Every yearly report (10-K, amendments left out) in a company's filing lists, oldest first."""
    rows = []
    for p in pages:
        for form, filed, end, acc, doc in zip(p["form"], p["filingDate"], p["reportDate"], p["accessionNumber"],
                                              p["primaryDocument"], strict=True):
            if form == "10-K" and end and doc:
                rows.append({"filed_on": pd.Timestamp(filed), "period_end": pd.Timestamp(end), "accession": acc, "doc": doc})
    d = pd.DataFrame(rows, columns=["filed_on", "period_end", "accession", "doc"])
    return d.sort_values(["filed_on", "accession"]).drop_duplicates("period_end").reset_index(drop=True)


def pair(reps: pd.DataFrame, t: pd.Timestamp) -> tuple[dict, dict] | None:
    """The newest report public at t and the one for the year before it. None if either is missing, or it is old."""
    known = reps[(reps["filed_on"] <= t) & (reps["filed_on"] > t - MAX_AGE)]
    if known.empty:
        return None
    now = known.sort_values("period_end").iloc[-1]
    gap = (now["period_end"] - reps["period_end"]).dt.days
    old = reps[(reps["filed_on"] < now["filed_on"]) & gap.between(350, 380)]
    return None if old.empty else (now.to_dict(), old.iloc[-1].to_dict())


def compare(new: str, old: str) -> dict:
    """wording_same: 1 means the same words as often. Blank when either document is too short to be the report."""
    n, o = len(text.tokens(new)), len(text.tokens(old))
    if min(n, o) < MIN_WORDS:
        return {"wording_same": np.nan, "report_words": n, "note": "short"}
    return {"wording_same": text.cosine(new, old), "report_words": n, "note": "ok"}


def plan(path, wanted: pd.DataFrame) -> list[tuple[int, list[tuple]]]:
    """What to download for each company: (decision date, newest report, the one before)."""
    out = []
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for cik, g in wanted.groupby("cik"):
            nm = f"CIK{int(cik):010d}.json"
            if nm not in names:
                continue
            filings = json.loads(zf.read(nm)).get("filings", {})
            older = [json.loads(zf.read(f["name"])) for f in filings.get("files", []) if f["name"] in names]
            reps = reports([filings.get("recent") or {k: [] for k in
                           ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")}, *older])
            found = [(t, p) for t in sorted(g["as_of"]) if (p := pair(reps, t))]
            if found:
                out.append((int(cik), found))
    return out


def visible_text(page: str) -> str:
    """The words a reader sees. Since June 2019 the largest companies file reports with a hidden block of data labels at
    the top (inline XBRL); counting its words would read a new file format as a change in what the company wrote."""
    return sec.plain_text(re.sub(r"(?is)<ix:header\b.*?</ix:header\s*>", " ", page))


def fetch_visible(url: str) -> str:
    return visible_text(sec.fetch_document(url))


def _url(cik: int, r: dict) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{r['accession'].replace('-', '')}/{r['doc']}"


def read_company(cik: int, found: list[tuple], fetch=None) -> list[dict]:
    """One row per decision date. A report the SEC no longer serves leaves a blank with its reason, never a guess."""
    fetch, texts, rows = fetch or fetch_visible, {}, []
    for t, (now, old) in found:
        got = {"wording_same": np.nan, "report_words": 0, "note": "ok"}
        for r in (old, now):
            if r["accession"] not in texts:
                try:
                    texts[r["accession"]] = fetch(_url(cik, r))
                except (sec.DocumentGone, sec.DocumentUnavailable) as exc:
                    texts[r["accession"]] = None
                    print(f"no document {cik} {r['accession']}: {type(exc).__name__}", flush=True)
        a, b = texts[now["accession"]], texts[old["accession"]]
        got = compare(a, b) if a is not None and b is not None else {**got, "note": "gone"}
        rows.append({"cik": cik, "as_of": t, "accession": now["accession"], "accession_before": old["accession"],
                     "filed_on": now["filed_on"], **got})
        texts = {k: v for k, v in texts.items() if k in (now["accession"], old["accession"])}
    return rows


def _slow_down() -> None:
    sec._MIN_INTERVAL = WORKERS / 8  # eight requests a second between all workers; the SEC allows ten


def read_all(todo: list[tuple[int, list[tuple]]], out: str, minutes: float) -> pd.DataFrame:
    """Read every company, in an order that has nothing to do with how it did, and stop cleanly when time is up."""
    todo = sorted(todo, key=lambda x: (x[0] * 2654435761) % 2**32)
    stop, rows, failed = time.monotonic() + 60 * minutes, [], 0
    with ProcessPoolExecutor(WORKERS, initializer=_slow_down) as ex:
        jobs = {ex.submit(read_company, *x): x[0] for x in todo}
        for i, j in enumerate(as_completed(jobs)):
            if j.cancelled():
                continue
            try:
                rows += j.result()
            except Exception as exc:  # one odd company must not lose the rest; it is counted and stays unread
                failed += 1
                print(f"failed {jobs[j]}: {type(exc).__name__}", flush=True)
            if i % 200 == 0:
                pd.DataFrame(rows, columns=COLS).to_csv(out, index=False)
                print(f"read {i + 1} of {len(todo)} companies", flush=True)
            if time.monotonic() > stop:
                ex.shutdown(wait=False, cancel_futures=True)
                break
    d = pd.DataFrame(rows, columns=COLS).sort_values(["cik", "as_of"])
    d.to_csv(out, index=False)
    print("WORDING_READ " + json.dumps({"companies": int(d["cik"].nunique()), "of": len(todo), "failed": failed}))
    return d


def add_fields(panel: pd.DataFrame, words: pd.DataFrame) -> pd.DataFrame:
    """Adds wording_same and report_words. A report filed after the decision is an error, not something to skip."""
    w = words.assign(as_of=pd.to_datetime(words["as_of"]), filed_on=pd.to_datetime(words["filed_on"]))
    if (w["filed_on"] > w["as_of"]).any():
        raise AssertionError("look-ahead: a report filed after the decision date")
    return panel.merge(w[["cik", "as_of", "wording_same", "report_words"]], on=["cik", "as_of"], how="left",
                       validate="one_to_one")


def packed(words: pd.DataFrame, size: int = 20_000) -> list[str]:
    """The table as short lines of text, because a run's log is the only thing a later session can read."""
    raw = base64.b64encode(gzip.compress(words.round({"wording_same": 6}).to_csv(index=False).encode(), mtime=0)).decode()
    return [raw[i:i + size] for i in range(0, len(raw), size)]


def unpacked(parts: Iterable[str]) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode("".join(parts)))), parse_dates=["as_of", "filed_on"])
