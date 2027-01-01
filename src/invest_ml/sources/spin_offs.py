"""When a company was split off from a bigger one, for the strategy lab only.

Source: the SEC's free quarterly lists of every filing, https://www.sec.gov/Archives/edgar/full-index/ . A company that
is handed to its parent's shareholders, without selling new shares, registers them on a Form 10 (10-12B if they will
trade on an exchange). A company that sells shares to list uses other forms. The lists name every filer there ever was,
so companies that later left the market are in them like any other. No model, label or feature uses this file.
"""

from __future__ import annotations

import gzip
import re
import time
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .. import config

URL = "https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.gz"
REGISTERS, REPORTS = ("10-12B",), ("10-K", "10-K405", "10-KSB", "10-KT", "10-Q", "10-QSB", "20-F", "40-F")
FIELDS = ("years_since_spin_off",)
MAX_YEARS = 4  # the form is filed some months before the shares trade, so about three and a half years as a listed company
# From 2005, to see who was already reporting before it registered. The last decision is June 2020; nothing later is read.
QUARTERS = [(y, q) for y in range(2005, 2021) for q in (1, 2, 3, 4) if (y, q) <= (2020, 2)]
LINE = re.compile(r"^(\S+)\s+.*\s(\d+)\s+(\d{4}-\d\d-\d\d)\s+edgar/\S+\s*$")
COLUMNS = ["cik", "form", "filed_on"]


def parse_index(text: str) -> pd.DataFrame:
    """The first registrations and the regular reports in one quarterly list. Amendments (10-12B/A) are left out."""
    want, rows = {*REGISTERS, *REPORTS}, []
    for line in text.splitlines():
        if line.startswith(("10-", "20-F", "40-F")) and line.split(None, 1)[0] in want and (m := LINE.match(line)):
            rows.append((int(m[2]), m[1], pd.Timestamp(m[3])))
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch(quarters: Iterable[tuple[int, int]] = QUARTERS) -> pd.DataFrame:
    """Every quarter asked for, or an error: a missing quarter would look like a company that was never split off."""
    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    out = []
    for y, q in quarters:
        for attempt in range(5):
            time.sleep(0.2 if attempt == 0 else 2 ** attempt)
            r = requests.get(URL.format(y=y, q=q), headers={"User-Agent": ua}, timeout=300)
            if r.status_code != 429 and r.status_code < 500:
                break
        r.raise_for_status()
        raw = gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content
        d = parse_index(raw.decode("latin-1"))
        if not d["form"].isin(REPORTS).any():
            raise ValueError(f"no yearly or quarterly report in the list for {y} quarter {q}: its layout has changed")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def add_fields(panel: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Adds years_since_spin_off: years from a company's Form 10 to the decision date, if it is MAX_YEARS or less.

    Only a company that had filed no regular report before its Form 10 counts. One that had was already public in some
    way: it moved to an exchange, or came back from bankruptcy. If it registered twice, because the first was withdrawn,
    the last one before its first regular report counts. Uses only what had been filed by the decision date. Blank for
    everyone else, so a filter on it keeps spin-offs only."""
    f = filings[filings["cik"].isin(set(panel["cik"]))]
    by = {c: g.sort_values("filed_on") for c, g in f.groupby("cik") if g["form"].isin(REGISTERS).any()}
    out = []
    for cik, t in zip(panel["cik"], panel["as_of"], strict=True):
        years, g = np.nan, by.get(cik)
        if g is not None:
            g = g[g["filed_on"] <= t]
            reg, rep = (g.loc[g["form"].isin(k), "filed_on"] for k in (REGISTERS, REPORTS))
            reg = reg[reg <= rep.min()] if len(rep) else reg
            if len(reg):
                age = (t - reg.max()).days / 365.25
                years = age if age <= MAX_YEARS else np.nan
        out.append(years)
    return panel.assign(years_since_spin_off=np.array(out, dtype=float))


# Split-offs of 2011 to 2019 with a December year end, written down from general knowledge before the lists were read.
KNOWN = {1551152: "AbbVie", 1673985: "AdvanSix", 1675149: "Alcoa", 1579241: "Allegion", 1739445: "Arcosa",
         1606498: "Halyard Health", 1630805: "Babcock & Wilcox Enterprises", 1620546: "Baxalta", 1685040: "Brighthouse",
         1632127: "Cable One", 1609253: "California Resources", 1723089: "Apergy", 1627223: "Chemours", 1590584: "Civeo",
         1677703: "Conduent", 1755672: "Corteva", 1562039: "CST Brands", 1707092: "Delphi Technologies", 1599617: "NOW",
         1669811: "Donnelley Financial", 1751788: "Dow", 1524471: "Exelis", 1659166: "Fortive", 1519751: "Fortune Brands",
         1727263: "Frontdoor", 1635718: "Gannett", 1735707: "Garrett", 1674168: "Hilton Grand Vacations",
         1501585: "Huntington Ingalls", 1653477: "Ingevity", 1587523: "Knowles", 1545158: "Kraft Foods Group",
         1669812: "LSC", 1510295: "Marathon Petroleum", 1573516: "Murphy USA", 1593538: "Navient", 1594590: "Paragon Offshore",
         1617406: "Park Hotels", 1633917: "PayPal", 1534701: "Phillips 66", 1597672: "Rayonier Advanced Materials",
         1740332: "Resideo", 1591517: "Time", 1601548: "Vectrus", 1518832: "WPX", 1722684: "Wyndham Hotels", 1524472: "Xylem"}


def check(panel: pd.DataFrame, delisted: set[int], names: dict, no_result: pd.Series) -> dict:
    """For the audit only: is the figure fit for a strategy? Names and counts only, no returns.

    panel: decision years only, funds left out. no_result: True where the lab found no outcome, never what it was."""
    d = panel.assign(year=panel["as_of"].dt.year, left=panel["cik"].isin(delisted), none=no_result.to_numpy(dtype=bool))
    rows = []
    for y, g in d.groupby("year"):
        s = g[g["years_since_spin_off"].notna()]
        cash = s[s["fcf"] > 0].sort_values(["years_since_spin_off", "cik"])
        top = cash.head(30)
        rows.append({"year": int(y), "companies": len(g), "spin_offs": len(s), "with_spare_cash": len(cash),
                     "left_later": {"spin_offs": round(float(s["left"].mean()), 3) if len(s) else None,
                                    "everyone": round(float(g["left"].mean()), 3)},
                     "top30_no_result": int(top["none"].sum()), "top30_oldest": round(float(top["years_since_spin_off"].max()), 1)
                     if len(top) else None, "top30_industries": top["industry"].value_counts().to_dict()})
    first = d[d["cik"].isin(KNOWN)].sort_values("as_of").groupby("cik").first()
    found = d[d["years_since_spin_off"].notna()]
    return {"years": rows, "known_in_lab": len(first),
            "known_missed": [[KNOWN[c], int(r["year"])] for c, r in first.iterrows() if np.isnan(r["years_since_spin_off"])],
            "names": [[int(c), str(names.get(c, "")), int(g["year"].min()), int(g["year"].max())]
                      for c, g in found.groupby("cik")]}
