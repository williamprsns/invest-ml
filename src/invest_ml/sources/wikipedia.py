"""Wikipedia page views per theme: free, reliable daily attention data from July 2015.

A complement to GDELT news counts, which throttle hard. Views are summed weekly across each
theme's articles. Articles that did not exist yet simply contribute nothing for those weeks.
"""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from urllib.parse import quote

import requests

API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
       "{article}/daily/{start}/{end}")
FIRST_DAY = date(2015, 7, 1)


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def parse_items(items: list[dict]) -> dict[date, int]:
    out: dict[date, int] = defaultdict(int)
    for it in items:
        d = datetime.strptime(it["timestamp"][:8], "%Y%m%d").date()  # noqa: DTZ007
        out[_week_start(d)] += int(it.get("views", 0))
    return out


def fetch_theme_weeks(articles: list[str], start: date, end: date, user_agent: str) -> list[dict]:
    start = max(start, FIRST_DAY)
    totals: dict[date, int] = defaultdict(int)
    for art in articles:
        url = API.format(article=quote(art, safe=""), start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d"))
        for attempt in range(3):
            r = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
            if r.status_code == 404:
                break  # article missing or no views in range
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            for wk, v in parse_items(r.json().get("items", [])).items():
                totals[wk] += v
            break
        time.sleep(0.5)
    last_full_week = _week_start(end) - timedelta(days=7)
    return [{"week_start": wk, "article_count": v, "share_of_news": None, "tone": None}
            for wk, v in sorted(totals.items()) if wk <= last_full_week]
