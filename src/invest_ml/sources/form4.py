"""SEC insider transactions (Forms 3, 4 and 5) from the free quarterly bulk data sets.

https://www.sec.gov/dera/data/form-345 : one zip a quarter since 2006, each with SUBMISSION.tsv,
REPORTINGOWNER.tsv and NONDERIV_TRANS.tsv. Only what the features need is kept: original Form 4
filings (no amendments, so values are first-reported), open-market purchases (P) and sales (S).
"""

from __future__ import annotations

import csv
import io
import sys
import time
import zipfile

import pandas as pd
import requests

from .. import config

URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
_MIN_INTERVAL = 0.2
COLUMNS = ["accession", "issuer_cik", "filed_on", "owner_cik", "trans_sk", "code", "shares", "price"]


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


def _dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    rest = d.isna() & s.notna()
    if rest.any():
        d[rest] = pd.to_datetime(s[rest], format="mixed", errors="coerce")
    return d


def parse_quarter(raw: bytes) -> pd.DataFrame:
    """One quarter's zip -> open-market P/S trades from original Form 4 filings."""
    z = zipfile.ZipFile(io.BytesIO(raw))
    sub = _tsv(z, "SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
    sub = sub[sub["DOCUMENT_TYPE"].str.strip() == "4"]
    own = _tsv(z, "REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK"])
    tr = _tsv(z, "NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_CODE",
                                         "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    tr = tr[tr["TRANS_CODE"].str.strip().isin(["P", "S"])]
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER")
    out = pd.DataFrame({
        "accession": df["ACCESSION_NUMBER"],
        "issuer_cik": pd.to_numeric(df["ISSUERCIK"], errors="coerce"),
        "filed_on": _dates(df["FILING_DATE"]),
        "owner_cik": pd.to_numeric(df["RPTOWNERCIK"], errors="coerce"),
        "trans_sk": df["NONDERIV_TRANS_SK"],
        "code": df["TRANS_CODE"].str.strip(),
        "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
    })
    return out.dropna(subset=["issuer_cik", "filed_on", "owner_cik"])


def fetch_trades(first_year: int = 2009, min_quarters: int = 40) -> pd.DataFrame:
    """Every quarter from first_year to now. Quarters not yet published are skipped; too few
    quarters raises, so a run never silently trains without the features."""
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    today = pd.Timestamp.today()
    frames, got = [], 0
    for y in range(first_year, today.year + 1):
        for q in range(1, 5):
            if pd.Timestamp(year=y, month=3 * q, day=1) > today:
                break
            raw = None
            for attempt in range(4):
                time.sleep(_MIN_INTERVAL)
                r = requests.get(URL.format(y=y, q=q), headers={"User-Agent": ua}, timeout=300)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                if r.status_code == 200:
                    raw = r.content
                break
            if raw is None:
                print(f"form4: no data set for {y}q{q}", file=sys.stderr)
                continue
            frames.append(parse_quarter(raw))
            got += 1
    if got < min_quarters:
        raise RuntimeError(f"form4: only {got} quarterly data sets downloaded")
    trades = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    print(f"form4: {got} quarters, {len(trades)} open-market trade rows", file=sys.stderr)
    return trades
