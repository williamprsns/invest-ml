"""Theme attention: is a theme heating up compared with its own past?"""

from __future__ import annotations

import numpy as np
import pandas as pd


def heat(weekly: pd.DataFrame, t: pd.Timestamp, recent_weeks: int = 8, base_weeks: int = 52) -> dict:
    """weekly: one theme's rows (week_start, share_of_news or article_count, tone).

    Returns the z-score of the recent average against the preceding baseline, plus recent tone.
    Uses only weeks that had finished before t.
    """
    w = weekly.copy()
    w["week_start"] = pd.to_datetime(w["week_start"])
    w = w[w["week_start"] + pd.Timedelta(days=7) <= t].sort_values("week_start")
    col = "share_of_news" if w.get("share_of_news") is not None and w["share_of_news"].notna().any() \
        else "article_count"
    if len(w) < recent_weeks + 12:
        return {"heat_z": np.nan, "tone_recent": np.nan}
    recent = w.tail(recent_weeks)
    base = w.iloc[:-recent_weeks].tail(base_weeks)
    sd = base[col].std()
    z = (recent[col].mean() - base[col].mean()) / sd if sd and sd > 0 else np.nan
    tone = recent["tone"].mean() if "tone" in recent else np.nan
    return {"heat_z": float(z), "tone_recent": float(tone) if pd.notna(tone) else np.nan}


def exposure_pressure(mention_rates: dict[str, float], heats: dict[str, dict]) -> dict[str, float]:
    """Per theme: how much the company talks about it x how hot it is now. Feature name per theme."""
    out = {}
    for slug, rate in mention_rates.items():
        z = heats.get(slug, {}).get("heat_z", np.nan)
        out[f"press_{slug}"] = float(rate) * float(z) if pd.notna(z) and rate is not None else np.nan
    return out
