"""When a professional investor last took a large active stake in a company, for the strategy lab only.

Source: the SEC's free quarterly lists of every filing, and the first lines of each filing used. Anyone who buys over 5%
of a listed company and may try to influence it files a Schedule 13D within ten days (a passive holder files a 13G).
Founders, parents and merger partners file it too, so only filers who do this again and again count. The lists name every
company there ever was, so those that later left the market are in them too. No model, label or feature uses this file.
"""

from __future__ import annotations

import gzip
import re
import time
from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .. import config

INDEX_URL = "https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.gz"
FILING_URL = "https://www.sec.gov/Archives/{path}"
FIELDS = ("days_since_outside_stake",)
WINDOW_DAYS, HABIT_DAYS, HABIT = 365, 3 * 365, 4  # a habit: at least 4 other 13Ds in the 3 years before this one
# The first decision, June 2013, looks back a year, and that year's filers three years more. Nothing after June 2020.
QUARTERS = [(y, q) for y in range(2009, 2021) for q in (1, 2, 3, 4) if (2009, 3) <= (y, q) <= (2020, 2)]
LINE = re.compile(r"^SC 13D\s.*\s(\d+)\s+(\d{4}-\d\d-\d\d)\s+(edgar/data/\S+)\s*$")
COLUMNS = ["cik", "filed_on", "path", "accession"]


def parse_index(text: str) -> pd.DataFrame:
    """Every original Schedule 13D in one quarterly list, once for each company or person it is listed under."""
    rows = [(int(m[1]), pd.Timestamp(m[2]), m[3], m[3].rsplit("/", 1)[1].removesuffix(".txt"))
            for line in text.splitlines() if line.startswith("SC 13D ") and (m := LINE.match(line))]
    return pd.DataFrame(rows, columns=COLUMNS)


def parse_header(text: str) -> tuple[int | None, list[tuple[int, str]]]:
    """(the company the stake is in, who filed) from a filing's first lines."""
    subject, filers = None, []
    for block in re.split(r"(?=SUBJECT COMPANY:|FILED BY:)", text):
        cik = re.search(r"CENTRAL INDEX KEY:\s*(\d+)", block)
        name = re.search(r"COMPANY CONFORMED NAME:\s*(.+)", block)
        if cik and block.startswith("SUBJECT COMPANY:"):
            subject = int(cik[1])
        elif cik and block.startswith("FILED BY:"):
            filers.append((int(cik[1]), name[1].strip() if name else ""))
    return subject, filers


def _get(url: str, ua: str, first_bytes: int | None = None) -> bytes:
    import requests

    for attempt in range(5):
        time.sleep(0.12 if attempt == 0 else 2 ** attempt)
        with requests.get(url, headers={"User-Agent": ua}, timeout=120, stream=first_bytes is not None) as r:
            if r.status_code == 429 or r.status_code >= 500:
                continue
            r.raise_for_status()
            return r.content if first_bytes is None else next(r.iter_content(first_bytes), b"")
    raise RuntimeError(f"the SEC did not answer for {url}")


def fetch_index(quarters: Iterable[tuple[int, int]] = QUARTERS) -> pd.DataFrame:
    """Every quarter asked for, or an error: a missing quarter would look like investors who did nothing."""
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    out = []
    for y, q in quarters:
        raw = _get(INDEX_URL.format(y=y, q=q), ua)
        d = parse_index((gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("latin-1"))
        if d.empty:
            raise ValueError(f"no Schedule 13D in the list for {y} quarter {q}: its layout has changed")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def fetch_stakes(index: pd.DataFrame, ciks: set[int], first: pd.Timestamp) -> pd.DataFrame:
    """Reads who filed each 13D listed under one of these companies since first. Raises if any can't be read."""
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    want = index[index["cik"].isin(ciks) & (index["filed_on"] >= first)].drop_duplicates("accession")
    rows = []
    for r in want.itertuples():
        subject, filers = parse_header(_get(FILING_URL.format(path=r.path), ua, 16_384).decode("latin-1"))
        rows += [(subject, r.filed_on, r.accession, f, name) for f, name in filers if subject is not None and f != subject]
    return pd.DataFrame(rows, columns=["cik", "filed_on", "accession", "filer", "filer_name"])


def by_habit(stakes: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Only stakes whose filer had filed at least HABIT other 13Ds in the HABIT_DAYS before, counting nothing later."""
    past = defaultdict(list)
    for r in index[index["cik"].isin(set(stakes["filer"]))].drop_duplicates(["cik", "accession"]).itertuples():
        past[r.cik].append((r.filed_on, r.accession))
    back = pd.Timedelta(days=HABIT_DAYS)
    n = [sum(t - back <= d < t for d, _ in past[f]) for f, t in zip(stakes["filer"], stakes["filed_on"], strict=True)]
    return stakes[np.array(n, dtype=int) >= HABIT].reset_index(drop=True)


def add_fields(panel: pd.DataFrame, habitual: pd.DataFrame) -> pd.DataFrame:
    """Adds days_since_outside_stake: days from the newest such stake to the decision date, blank past WINDOW_DAYS."""
    by = {c: np.sort(g["filed_on"].to_numpy()) for c, g in habitual.groupby("cik")}
    out = []
    for cik, t in zip(panel["cik"], panel["as_of"], strict=True):
        d = by.get(cik)
        d = d[d <= np.datetime64(t)] if d is not None else []
        days = (t - pd.Timestamp(d[-1])).days if len(d) else np.nan
        out.append(days if days <= WINDOW_DAYS else np.nan)
    return panel.assign(days_since_outside_stake=np.array(out, dtype=float))


# Stakes of 2012 to 2018 widely reported at the time: company and the June that should show it. Written down from
# general knowledge before any list was read, matched by the start of the company's name.
KNOWN = {"NETFLIX": 2013, "HERBALIFE": 2013, "TRANSOCEAN": 2013, "HERTZ": 2015, "ZOETIS": 2015, "XEROX": 2016,
         "FREEPORT": 2016, "CHENIERE ENERGY, INC": 2016, "PENTAIR": 2016, "MONDELEZ": 2016, "ADVANCE AUTO": 2016,
         "CHIPOTLE": 2017, "AKAMAI": 2018, "MELLANOX": 2018}


def check(panel: pd.DataFrame, habitual: pd.DataFrame, delisted: set[int], names: dict, no_result: pd.Series) -> dict:
    """For the audit only: is the figure fit for a strategy? Names and counts only, no returns."""
    f = "days_since_outside_stake"
    d = panel.assign(year=panel["as_of"].dt.year, left=panel["cik"].isin(delisted), none=no_result.to_numpy(dtype=bool),
                     name=panel["cik"].map(lambda c: str(names.get(c, "")).upper()))
    rows, held = [], []
    for y, g in d.groupby("year"):
        s = g[g[f].notna()]
        cash = s[s["fcf"] > 0].sort_values([f, "cik"])
        top = cash.head(30)
        held += [(y, c, t) for c, t in zip(top["cik"], top["as_of"], strict=True)]
        rows.append({"year": int(y), "companies": len(g), "with_stake": len(s), "with_spare_cash": len(cash),
                     "left_later": [round(float(x["left"].mean()), 3) if len(x) else None for x in (s, g)],
                     "top30_no_result": int(top["none"].sum()), "top30_industries": top["industry"].value_counts().to_dict(),
                     "like": {k: round(float(cash[f].corr(cash[k], method="spearman")), 2) for k in ("log_float", "roic")}})
    known = {k: d[d["name"].str.startswith(k) & (d["year"] == y)] for k, y in KNOWN.items()}
    who = []
    for y, c, t in held:
        h = habitual[(habitual["cik"] == c) & (habitual["filed_on"] <= t)].sort_values("filed_on")
        who.append([int(y), str(names.get(c, "")), h.iloc[-1]["filer_name"]])
    pick = np.random.default_rng(0).permutation(len(who))[:80]
    return {"years": rows, "known_in_lab": [k for k, g in known.items() if len(g)],
            "known_missed": [k for k, g in known.items() if len(g) and g[f].isna().all()],
            "sample": [who[i] for i in sorted(pick)]}
