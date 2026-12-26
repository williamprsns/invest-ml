"""Free month-end prices.

1. Quandl WIKI (Nasdaq Data Link, free key): ~3,000 US companies 2009-2018, frozen in April 2018,
   so it keeps both the companies that delisted before then and those still trading.
2. Tiingo (free key, 500 unique symbols a month): extends those companies to today and covers
   later delistings, a few hundred symbols a month, unclear exits first.
(Stooq refused automated downloads in December 2026 and is not used.)

Price tickers are matched to SEC companies. A ticker that is still listed maps by the SEC's own
ticker list. A ticker whose series ended maps only to a delisted company whose delisting date is
within 60 days of the series' last price and whose name matches, because tickers get reused.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from datetime import date, timedelta

import pandas as pd
import requests

STOOQ_URL = "https://stooq.com/q/d/l/"
WIKI_EXPORT = "https://data.nasdaq.com/api/v3/datatables/WIKI/PRICES.json"
WIKI_NAME_URLS = (  # Nasdaq has moved these over the years; try each
    "https://data.nasdaq.com/api/v3/databases/WIKI/codes",
    "https://data.nasdaq.com/api/v3/databases/WIKI/metadata",
)
TIINGO_TICKERS = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
TIINGO_PRICES = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
TIINGO_META = "https://api.tiingo.com/tiingo/daily/{ticker}"

MATCH_DAYS = 60
MIN_NAME_SCORE = 0.5
_STOP = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "the",
         "holdings", "holding", "group", "llc", "lp", "sa", "nv", "ag", "de", "class", "common", "stock",
         "prices", "dividends", "splits", "and", "trading", "volume", "new"}


class SourceRefused(RuntimeError):
    """A free source said no (daily limit, bad key). Stop and resume next run."""


# ---------- name matching ----------

def name_tokens(name: str | None) -> set[str]:
    """Words of a company name. A missing name (None, NaN from pandas) has none, so it never matches."""
    if not isinstance(name, str):
        return set()
    name = re.sub(r"\([^)]*\)", " ", name.lower())
    return {t for t in re.findall(r"[a-z0-9]+", name) if t not in _STOP and len(t) > 1}


def name_score(a: str | None, b: str | None) -> float:
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def match_ended_series(ticker: str, series_name: str, last_date: date, delisted: pd.DataFrame) -> dict | None:
    """delisted: columns cik, name, aliases (list), delisted_on (date). Best match or None."""
    lo, hi = last_date - timedelta(days=MATCH_DAYS), last_date + timedelta(days=MATCH_DAYS)
    cand = delisted[(delisted["delisted_on"] >= lo) & (delisted["delisted_on"] <= hi)]
    best = None
    for _, c in cand.iterrows():
        names = [c["name"], *(c.get("aliases") or [])]
        score = max((name_score(series_name, n) for n in names if isinstance(n, str) and n), default=0.0)
        if c.get("ticker") and str(c["ticker"]).upper() == ticker.upper():
            score = max(score, 0.9)
        if score >= MIN_NAME_SCORE and (best is None or score > best["confidence"]):
            best = {"cik": int(c["cik"]), "confidence": round(score, 3)}
    return best


# ---------- month-end resampling ----------

def month_end(df: pd.DataFrame, date_col: str, close_col: str) -> pd.DataFrame:
    d = df[[date_col, close_col]].dropna().copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values(date_col).set_index(date_col)[close_col].astype(float)
    m = d.resample("ME").last().dropna()
    return pd.DataFrame({"month_end": m.index.date, "close_adj": m.values})


# ---------- Stooq ----------

def stooq_monthly(ticker: str, session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests
    sym = ticker.lower().replace(".", "-") + ".us"
    r = s.get(STOOQ_URL, params={"s": sym, "i": "m"}, timeout=60)
    text = r.text.strip()
    if "Exceeded the daily hits limit" in text or text == "Access denied":
        raise SourceRefused("Stooq daily limit reached")
    if r.status_code != 200 or not text.lower().startswith("date"):
        return pd.DataFrame(columns=["month_end", "close_adj"])
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Close" not in df:
        return pd.DataFrame(columns=["month_end", "close_adj"])
    return month_end(df, "Date", "Close")


# ---------- Quandl WIKI ----------

def wiki_download(api_key: str, wait_seconds: int = 600) -> bytes:
    """Bulk export of the frozen WIKI/PRICES table (zip of one CSV)."""
    deadline = time.monotonic() + wait_seconds
    while True:
        r = requests.get(WIKI_EXPORT, params={"qopts.export": "true", "api_key": api_key}, timeout=60)
        if r.status_code in (401, 403):
            raise SourceRefused(f"Nasdaq Data Link refused the key (HTTP {r.status_code})")
        r.raise_for_status()
        f = r.json()["datatable_bulk_download"]["file"]
        if f.get("status", "").lower() == "fresh" and f.get("link"):
            z = requests.get(f["link"], timeout=900)
            z.raise_for_status()
            return z.content
        if time.monotonic() > deadline:
            raise RuntimeError("WIKI export not ready in time; rerun later")
        time.sleep(20)


def wiki_names(api_key: str) -> dict[str, str]:
    """ticker -> company name for WIKI series. Empty if Nasdaq no longer serves the list."""
    for url in WIKI_NAME_URLS:
        try:
            r = requests.get(url, params={"api_key": api_key}, timeout=120)
        except requests.RequestException:
            continue
        if r.status_code != 200 or not r.content.startswith(b"PK"):
            continue
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        with zf.open(zf.namelist()[0]) as fh:
            df = pd.read_csv(fh, header=None)
        # codes file: "WIKI/AAPL","Apple Inc (AAPL) Prices, Dividends, Splits and Trading Volume"
        codes = df.iloc[:, 0].astype(str).str.replace("WIKI/", "", regex=False)
        return dict(zip(codes, df.iloc[:, 1].astype(str), strict=False))
    return {}


def wiki_monthly(zip_bytes: bytes) -> dict[str, pd.DataFrame]:
    """ticker -> month-end adjusted closes, reading the big CSV in chunks."""
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    out: dict[str, list[pd.DataFrame]] = {}
    with zf.open(zf.namelist()[0]) as fh:
        for chunk in pd.read_csv(fh, usecols=["ticker", "date", "adj_close"], chunksize=1_000_000):
            chunk["date"] = pd.to_datetime(chunk["date"])
            chunk["m"] = chunk["date"] + pd.offsets.MonthEnd(0)
            last = chunk.sort_values("date").groupby(["ticker", "m"], as_index=False).last()
            for t, g in last.groupby("ticker"):
                out.setdefault(t, []).append(g[["m", "date", "adj_close"]])
    result = {}
    for t, parts in out.items():
        g = pd.concat(parts).sort_values("date").groupby("m", as_index=False).last()
        result[t] = pd.DataFrame({"month_end": g["m"].dt.date, "close_adj": g["adj_close"].astype(float)})
    return result


# ---------- Tiingo ----------

def tiingo_supported() -> pd.DataFrame:
    r = requests.get(TIINGO_TICKERS, timeout=120)
    r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(zf.open(zf.namelist()[0]))
    df = df[(df["assetType"] == "Stock") & (df["priceCurrency"] == "USD")]
    for c in ("startDate", "endDate"):
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    return df


def _name_key(name: object) -> str:
    """Upper-case letters and digits of a company name, without a leading 'THE'."""
    if not isinstance(name, str):
        return ""
    s = name.upper().strip()
    if s.startswith("THE "):
        s = s[4:]
    return "".join(ch for ch in s if ch.isalnum())


def ticker_fits_name(ticker: str, names: list) -> bool:
    """True if the ticker could be this company's: its letters appear in order in the name, starting
    with the name's first letter (MDSO in Medidata Solutions, INAPQ in Internap with the bankruptcy Q).

    Fix (16 Dec 2026): delisted companies have no ticker in SEC data, so the two tries each got were
    spent on whichever symbols ended nearest the same date, mostly other companies'; 252 symbols this
    month stored no price. Share-class suffixes after '-' or '.' and a trailing Q are ignored.
    """
    base = ticker.upper().replace(".", "-").split("-")[0]
    if len(base) >= 4 and base.endswith("Q"):
        base = base[:-1]
    if not base or not base[0].isalpha():
        return False
    for n in names:
        key = _name_key(n)
        if not key or key[0] != base[0]:
            continue
        it = iter(key)
        if all(ch in it for ch in base):
            return True
    return False


def tiingo_candidates(supported: pd.DataFrame, delisted_on: date, ticker: object = None,
                      window_days: int = 60, names: list | None = None) -> list[str]:
    """Tiingo tickers whose series ended within window_days of delisted_on, the company's own ticker first.

    Rows with a missing ticker or end date are skipped: pandas 3 keeps NaN through astype(str),
    so a blank ticker in Tiingo's list used to crash the whole job.

    Order (fix, 15 Dec 2026): hundreds of tickers end within the window, and the job tries only two
    per company, so the old alphabetical order spent the whole free budget on unrelated symbols
    (foreign listings such as 1125:HK, OTC foreign ordinaries, warrants) and never stored a price.
    Now non-US formats are dropped, and the rest go nearest end date first, with five-letter
    foreign, warrant, unit and rights suffixes last (Q, the bankruptcy suffix, is kept in front).
    The name check before storing is unchanged.
    """
    ends = supported["endDate"]
    near = supported[ends.notna() & supported["ticker"].notna()]
    near = near[(near["endDate"] >= delisted_on - timedelta(days=window_days)) &
                (near["endDate"] <= delisted_on + timedelta(days=window_days))]
    ranked = []
    for t, end in zip(near["ticker"], near["endDate"], strict=True):
        if not isinstance(t, str) or not t.strip():
            continue
        t = t.strip()
        if ":" in t or t.isdigit():  # exchange-qualified or numeric codes are not US listings
            continue
        suffix_last = (len(t) == 5 and t[-1].upper() in "FYWURZ") or "-" in t or "." in t
        ranked.append((suffix_last, abs((end - delisted_on).days), t.upper(), t))
    cands = [r[3] for r in sorted(ranked)]
    own = ticker.lower() if isinstance(ticker, str) and ticker.strip() else None
    if names:  # only symbols that could belong to this company (16 Dec 2026); its own ticker always stays
        cands = [t for t in cands if t.lower() == own or ticker_fits_name(t, names)]
    if own and own in [t.lower() for t in cands]:
        cands = [own] + [t for t in cands if t.lower() != own]
    return cands


def tiingo_meta(ticker: str, token: str) -> dict:
    r = requests.get(TIINGO_META.format(ticker=ticker), params={"token": token}, timeout=60)
    if r.status_code == 429:
        raise SourceRefused("Tiingo limit reached")
    if r.status_code != 200:
        return {}
    return r.json()


def tiingo_monthly(ticker: str, token: str, start: str = "2005-01-01") -> pd.DataFrame:
    r = requests.get(TIINGO_PRICES.format(ticker=ticker),
                     params={"token": token, "startDate": start, "resampleFreq": "monthly"}, timeout=60)
    if r.status_code == 429:
        raise SourceRefused("Tiingo limit reached")
    if r.status_code != 200:
        return pd.DataFrame(columns=["month_end", "close_adj"])
    data = r.json()
    if not data:
        return pd.DataFrame(columns=["month_end", "close_adj"])
    return month_end(pd.DataFrame(data), "date", "adjClose")


# ---------- Market series for the replay (docs/REPLAY.md) ----------

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def parse_fred_monthly(csv_text: str, series_id: str) -> pd.DataFrame:
    """FRED's free graph CSV (daily, '.' for missing days) -> last observation in each month."""
    df = pd.read_csv(io.StringIO(csv_text))
    date_col = df.columns[0]
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    m = month_end(df, date_col, series_id)
    return m.rename(columns={"month_end": "value_date", "close_adj": "value"})


def fred_monthly(series_id: str = "DTB3") -> pd.DataFrame:
    r = requests.get(FRED_CSV, params={"id": series_id}, timeout=60)
    r.raise_for_status()
    return parse_fred_monthly(r.text, series_id)
