"""GDELT DOC 2.0 API: weekly news attention and tone for each theme.

GDELT's DOC API covers worldwide online news from January 2017, so attention features
start in 2017. Earlier training years run with attention features missing.
"""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta

import requests

DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _fetch(query: str, mode: str, start: datetime, end: datetime) -> dict:
    params = {
        "query": query,
        "mode": mode,
        "format": "json",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    for attempt in range(4):
        r = requests.get(DOC_API, params=params, timeout=90)
        if r.status_code == 429 or r.status_code >= 500 or not r.text.strip().startswith("{"):
            time.sleep(5 * (attempt + 1))  # GDELT asks for at most one request every 5 seconds
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"GDELT failed for {query!r} ({mode})")


def _series(payload: dict) -> list[dict]:
    tl = payload.get("timeline") or []
    return tl[0].get("data", []) if tl else []


def parse_timeline(raw: dict, tone: dict | None = None) -> list[dict]:
    """Combine a timelinevolraw payload (and optional timelinetone) into weekly rows."""
    counts: dict[date, int] = defaultdict(int)
    totals: dict[date, int] = defaultdict(int)
    for p in _series(raw):
        d = datetime.strptime(p["date"][:8], "%Y%m%d").date()
        wk = _week_start(d)
        counts[wk] += int(p.get("value", 0))
        totals[wk] += int(p.get("norm", 0))
    tones: dict[date, list[float]] = defaultdict(list)
    for p in _series(tone or {}):
        d = datetime.strptime(p["date"][:8], "%Y%m%d").date()
        tones[_week_start(d)].append(float(p.get("value", 0.0)))
    rows = []
    for wk in sorted(counts):
        rows.append({
            "week_start": wk,
            "article_count": counts[wk],
            "share_of_news": (counts[wk] / totals[wk]) if totals[wk] else None,
            "tone": (sum(tones[wk]) / len(tones[wk])) if tones.get(wk) else None,
        })
    return rows


def fetch_theme_weeks(query: str, start: date, end: date) -> list[dict]:
    """Weekly attention rows for a theme between two dates, fetched in yearly chunks."""
    rows: list[dict] = []
    cur = datetime(start.year, start.month, start.day, tzinfo=UTC)
    stop = datetime(end.year, end.month, end.day, tzinfo=UTC)
    while cur < stop:
        nxt = min(cur + timedelta(days=365), stop)
        raw = _fetch(query, "timelinevolraw", cur, nxt)
        time.sleep(5)
        tone = _fetch(query, "timelinetone", cur, nxt)
        time.sleep(5)
        rows.extend(parse_timeline(raw, tone))
        cur = nxt
    # chunk edges can split a week; merge duplicates by summing counts
    merged: dict[date, dict] = {}
    for r in rows:
        m = merged.get(r["week_start"])
        if m is None:
            merged[r["week_start"]] = dict(r)
        else:
            m["article_count"] += r["article_count"]
    return [merged[k] for k in sorted(merged)]
