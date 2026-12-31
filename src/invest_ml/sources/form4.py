"""What a company's own directors and officers buy and sell (SEC Form 4), for the strategy lab only.

Source: the SEC's free quarterly bulk sets, https://www.sec.gov/dera/data/form-345 . Based on the reader in
exp/2026-12-19-insider-form4, whose risk-model experiment failed and is not re-tried here: no model, label or
feature uses this file. Original Form 4 filings only, so later corrections (4/A) never change what was known.
"""

from __future__ import annotations

import csv
import io
import time
import zipfile
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .. import config

URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
WINDOW_DAYS = 365
FIELDS = ("insider_buyers", "insider_sellers", "insider_bought")
# The first decision (June 2013) looks back to July 2012 and the last one is June 2020. The locked years are not fetched.
QUARTERS = [(y, q) for y in range(2012, 2021) for q in (1, 2, 3, 4) if (2012, 3) <= (y, q) <= (2020, 2)]


def _tsv(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    member = next(n for n in z.namelist() if n.upper().endswith(name))
    with z.open(member) as fh:
        df = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), sep="\t", dtype=str,
                         quoting=csv.QUOTE_NONE, on_bad_lines="skip")
    df.columns = [c.strip().upper() for c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing}")
    return df[cols]


def parse_quarter(raw: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(filings, trades). filings: every original Form 4 by a director or officer, whatever it reports.
    trades: their open-market purchases (P) and sales (S), one row a reporting person."""
    z = zipfile.ZipFile(io.BytesIO(raw))
    sub = _tsv(z, "SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
    sub = sub[sub["DOCUMENT_TYPE"].str.strip() == "4"]
    own = _tsv(z, "REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
    # Funds that only hold over 10% report on the same form. They are not the people who run the company.
    own = own[own["RPTOWNER_RELATIONSHIP"].str.contains("director|officer", case=False, na=False)]
    f = sub.merge(own, on="ACCESSION_NUMBER")
    f = pd.DataFrame({"accession": f["ACCESSION_NUMBER"], "cik": pd.to_numeric(f["ISSUERCIK"], errors="coerce"),
                      "filed_on": pd.to_datetime(f["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
                      "owner": pd.to_numeric(f["RPTOWNERCIK"], errors="coerce")}).dropna()
    f["cik"] = f["cik"].astype("int64")
    tr = _tsv(z, "NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_CODE", "TRANS_SHARES",
                                         "TRANS_PRICEPERSHARE"])
    tr = tr[tr["TRANS_CODE"].str.strip().isin(["P", "S"])]
    tr = pd.DataFrame({"accession": tr["ACCESSION_NUMBER"], "trade": tr["NONDERIV_TRANS_SK"],
                       "code": tr["TRANS_CODE"].str.strip(),
                       "value": pd.to_numeric(tr["TRANS_SHARES"], errors="coerce")
                       * pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")})
    return f, f.merge(tr, on="accession")


def fetch(quarters: Iterable[tuple[int, int]] = QUARTERS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every quarter asked for, or an error: a missing quarter would look like directors who did nothing."""
    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    filings, trades = [], []
    for y, q in quarters:
        for attempt in range(5):
            time.sleep(0.2 if attempt == 0 else 2 ** attempt)
            r = requests.get(URL.format(y=y, q=q), headers={"User-Agent": ua}, timeout=300)
            if r.status_code != 429 and r.status_code < 500:
                break
        r.raise_for_status()
        f, t = parse_quarter(r.content)
        filings.append(f)
        trades.append(t)
    return pd.concat(filings, ignore_index=True), pd.concat(trades, ignore_index=True)


def add_fields(panel: pd.DataFrame, filings: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Three lab-only figures from Form 4s filed in the 365 days up to and including each decision date.

    insider_buyers and insider_sellers count different directors and officers who bought or sold in the open market.
    insider_bought is what they spent buying, over the company's public value known that day. A company with no Form 4
    at all in the window gets NaN, not zero: foreign companies need not file, so silence is not a decision."""
    out = []
    for t, c in panel.groupby("as_of", sort=False):
        lo = t - pd.Timedelta(days=WINDOW_DAYS)
        f = filings[(filings["filed_on"] > lo) & (filings["filed_on"] <= t)]
        d = trades[(trades["filed_on"] > lo) & (trades["filed_on"] <= t)]
        who = d.groupby(["code", "cik"])["owner"].nunique()
        once = d[d["code"] == "P"].drop_duplicates(["accession", "trade"])  # two people can report the same purchase
        spent = once.groupby("cik")["value"].sum(min_count=1)
        files = c["cik"].isin(f["cik"])
        cols = {}
        for name, code in (("insider_buyers", "P"), ("insider_sellers", "S")):
            n = who.loc[code] if code in who.index.get_level_values(0) else pd.Series(dtype=float)
            cols[name] = c["cik"].map(n).fillna(0.0).where(files).astype(float)
        share = c["cik"].map(spent) / 10 ** c["log_float"]
        share = share.where(cols["insider_buyers"] > 0, 0.0)  # bought, but no price given: stays NaN
        cols["insider_bought"] = share.where(files & ~(share > 1)).astype(float)  # over the whole company: a filing slip
        out.append(c.assign(**cols))
    return pd.concat(out).loc[panel.index] if out else panel.assign(**dict.fromkeys(FIELDS, np.nan))


def coverage(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """How many companies the figures cover, each decision year, split by whether the company has left the market since.
    A gap between the two would give away survivors. Never looks at a return."""
    gone, rows = panel["cik"].isin(delisted), []
    for t, c in panel.groupby("as_of"):
        has, g = c["insider_buyers"].notna(), gone.loc[c.index]
        rows.append({"year": int(t.year), "companies": len(c), "covered": round(float(has.mean()), 3),
                     "covered_left_market": round(float(has[g].mean()), 3),
                     "covered_still_listed": round(float(has[~g].mean()), 3),
                     **{f"buyers_{k}_or_more": int((c["insider_buyers"] >= k).sum()) for k in (1, 2, 3, 5)},
                     "sellers_1_or_more": int((c["insider_sellers"] >= 1).sum()),
                     "bought_unknown": int((has & c["insider_bought"].isna()).sum())})
    return rows
