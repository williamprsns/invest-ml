"""Real June closes from the SEC's fails-to-deliver lists, to check strategy outcomes only.

Source: https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data . Twice a month the SEC lists every share
that was not delivered on time, with its CUSIP, symbol, issuer name and the previous day's closing price. Listed and
since-delisted companies alike appear, so June prices can be read for free. Nothing after June 2021 is fetched.

Used only by the lab's audit lines: no label, feature, model or strategy result reads it. Prices are not adjusted for
dividends or splits. A June-to-June change is taken only when the same CUSIP (the same security) is listed in both
Junes, and a split that keeps the CUSIP shows up as a large gap, which the check counts.
"""

from __future__ import annotations

import io
import time
import zipfile

import numpy as np
import pandas as pd

from .. import config
from .prices import name_score, name_tokens

URLS = ("https://www.sec.gov/files/data/fails-deliver-data/cnsfails{y}06b.zip",
        "https://www.sec.gov/files/data/frequently-requested-foia-document-fails-deliver-data/cnsfails{y}06b.zip")
YEARS = range(2013, 2022)  # June 2013 to June 2021, never later
MIN_NAME = 0.5  # with the same ticker
MIN_NAME_ALONE = 0.8  # without it, and only if no other company scores as high


def parse(raw: bytes) -> pd.DataFrame:
    """One file's lines: cusip, symbol, name, price, date. The last line of each security in June wins."""
    text = raw.decode("latin-1")
    rows = []
    for line in text.splitlines()[1:]:
        p = line.split("|")
        if len(p) < 6 or not p[0].strip().isdigit():
            continue  # the trailer and blank lines
        try:
            price = float(p[5])
        except ValueError:
            continue
        d = pd.to_datetime(p[0].strip(), format="%Y%m%d", errors="coerce")
        if pd.isna(d) or d.month != 6 or price <= 0:
            continue
        rows.append({"date": d, "cusip": p[1].strip(), "symbol": p[2].strip().upper(), "name": p[4].strip(), "price": price})
    df = pd.DataFrame(rows, columns=["date", "cusip", "symbol", "name", "price"])
    return df.sort_values("date").drop_duplicates("cusip", keep="last").reset_index(drop=True)


def fetch(years=YEARS) -> pd.DataFrame:
    import requests

    years = list(years)
    if max(years, default=0) > 2021:
        raise ValueError("nothing after June 2021 is fetched")
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    out = []
    for y in years:
        got = None
        for url in URLS:
            time.sleep(0.2)
            r = requests.get(url.format(y=y), headers={"User-Agent": ua}, timeout=120)
            if r.status_code == 200:
                got = r.content
                break
        if got is None:
            print(f"FAILS_MISSING {y}", flush=True)
            continue
        z = zipfile.ZipFile(io.BytesIO(got))
        out.append(parse(z.read(z.namelist()[0])).assign(year=y))
    cols = ["date", "cusip", "symbol", "name", "price", "year"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def match(fails: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """fails rows to SEC companies. comp: cik, name, ticker, aliases. Same ticker and a fair name match, or a close name
    match that no other company shares. Unmatched rows are dropped."""
    names = [(int(c.cik), [n for n in [c.name, *(c.aliases if isinstance(c.aliases, list | tuple | np.ndarray) else [])]
                           if isinstance(n, str) and n], str(c.ticker or "").upper()) for c in comp.itertuples()]
    by_ticker: dict[str, list] = {}
    for cik, ns, t in names:
        if t:
            by_ticker.setdefault(t, []).append((cik, ns))
    by_token: dict[str, list] = {}
    for i, (_, ns, _) in enumerate(names):
        for t in {t for n in ns for t in name_tokens(n)}:
            by_token.setdefault(t, []).append(i)
    cache: dict[str, int | None] = {}
    out = []
    for r in fails.itertuples():
        key = f"{r.symbol}|{r.name}"
        if key not in cache:
            near = {i for t in name_tokens(r.name) for i in by_token.get(t, [])}
            cache[key] = _one(r.symbol, r.name, by_ticker, [names[i] for i in near])
        if cache[key] is not None:
            out.append({"cik": cache[key], "year": int(r.year), "cusip": r.cusip, "price": float(r.price)})
    m = pd.DataFrame(out, columns=["cik", "year", "cusip", "price"])
    return m.drop_duplicates(["cik", "year"], keep=False)  # two securities for one company in one June: too unsure


def _one(symbol: str, name: str, by_ticker: dict, names: list) -> int | None:
    for cik, ns in by_ticker.get(symbol, []):
        if max(name_score(name, n) for n in ns) >= MIN_NAME:
            return cik
    scores = sorted(((max(name_score(name, n) for n in ns), cik) for cik, ns, _ in names if ns), reverse=True)[:2]
    if scores and scores[0][0] >= MIN_NAME_ALONE and (len(scores) == 1 or scores[1][0] < scores[0][0]):
        return scores[0][1]
    return None


def returns(m: pd.DataFrame) -> pd.DataFrame:
    """June-to-June change of the same security: cik, year (the decision June), fails_ret."""
    nxt = m.assign(year=m["year"] - 1)
    j = m.merge(nxt, on=["cik", "year", "cusip"], suffixes=("", "_next"))
    return j.assign(fails_ret=j["price_next"] / j["price"] - 1)[["cik", "year", "fails_ret"]]


def check(fails_ret: pd.DataFrame, px_ret: pd.DataFrame, unchecked: pd.DataFrame) -> dict:
    """The reading set on 31 Dec 2026: against the June prices we hold, the middle gap is 3 points or less, at least 90%
    are within 10 points, at most 1% are over 50 points off, and it covers at least half of the holdings no real price
    has checked. unchecked: year, cik of holdings any strategy held with no real price."""
    both = fails_ret.merge(px_ret, on=["cik", "year"])
    gap = (both["fails_ret"] - both["px_ret"]).abs()
    cover = unchecked.merge(fails_ret, on=["cik", "year"], how="left")["fails_ret"].notna()
    out = {"compared": len(both), "median_gap": round(float(gap.median()), 4) if len(gap) else None,
           "within_10pts": round(float((gap <= 0.10).mean()), 4) if len(gap) else None,
           "over_50pts": round(float((gap > 0.50).mean()), 4) if len(gap) else None,
           "unchecked_holdings": len(unchecked), "covered": int(cover.sum()),
           "coverage": round(float(cover.mean()), 4) if len(cover) else None,
           "by_year": [{"year": int(y), "compared": len(g),
                        "median_gap": round(float((g["fails_ret"] - g["px_ret"]).abs().median()), 4)}
                       for y, g in both.groupby("year")]}
    out["fit"] = bool(len(gap) and out["median_gap"] <= 0.03 and out["within_10pts"] >= 0.90 and out["over_50pts"] <= 0.01
                      and out["coverage"] is not None and out["coverage"] >= 0.5)
    return out
