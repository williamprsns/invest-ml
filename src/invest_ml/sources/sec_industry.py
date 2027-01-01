"""Industry of each company, for the strategy lab only: no risk model, feature or label uses it.

Source: the SEC's bulk submissions file, which gives a code (SIC) for listed and delisted companies alike. Never use
invest_ml.companies.sic for this: it is filled only when a company delists, so a blank there means "survived".
The SEC gives each company's code as it stands today, not as it stood on the decision date. Codes rarely change, but a
company that changed business is placed in its later industry: a small piece of hindsight to state with any result.
"""

from __future__ import annotations

import contextlib
import json
import re
import tempfile
import zipfile
from collections.abc import Iterable

from .. import config
from .sec_delistings import BULK_URL

UNKNOWN = "Unknown"
FUNDS = "6221"  # commodity contracts: in the lab's list these are commodity and currency funds, not businesses
# The published Fama-French 12 industries, used as they are so that no grouping is chosen to suit a result.
RANGES = {
    "Everyday goods": [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
    "Durable goods": [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716), (3750, 3751),
                      (3792, 3792), (3900, 3939), (3990, 3999)],
    "Manufacturing": [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629), (3700, 3709),
                      (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799), (3830, 3839), (3860, 3899)],
    "Energy": [(1200, 1399), (2900, 2999)],
    "Chemicals": [(2800, 2829), (2840, 2899)],
    "Technology": [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
    "Telecoms": [(4800, 4899)],
    "Utilities": [(4900, 4949)],
    "Shops": [(5000, 5999), (7200, 7299), (7600, 7699)],
    "Health": [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],
    "Finance": [(6000, 6999)],
}


def group(sic) -> str:
    """Industry of a four-digit code; UNKNOWN when there is none, Other when no range holds it."""
    if not re.fullmatch(r"\d{3,4}", str(sic or "").strip()) or int(sic) == 0:
        return UNKNOWN
    return next((k for k, rs in RANGES.items() if any(a <= int(sic) <= b for a, b in rs)), "Other")


def read_bulk(path, ciks: Iterable[int], codes: bool = False) -> dict[int, str]:
    """Each company's industry, or its bare SIC code with codes=True (for audits only, never a strategy)."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for cik in {int(c) for c in ciks}:
            nm = f"CIK{cik:010d}.json"
            sic = json.loads(zf.read(nm)).get("sic") if nm in names else None
            out[cik] = str(sic or "") if codes else group(sic)
    return out


@contextlib.contextmanager
def bulk():
    """The SEC's bulk submissions file, downloaded for as long as it is needed."""
    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(BULK_URL, headers={"User-Agent": ua}, stream=True, timeout=1800) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        yield tmp.name


def load(ciks: Iterable[int], codes: bool = False) -> dict[int, str]:
    with bulk() as path:
        return read_bulk(path, ciks, codes)
