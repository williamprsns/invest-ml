"""Assemble the point-in-time training panel from the invest_ml tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import attention, fundamentals

S = config.SCHEMA


def _read(conn, sql: str, params=None) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params or [])
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def quarter_ends(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="QE"))


def build_panel(conn, start: str = "2010-01-01", end: str | None = None) -> pd.DataFrame:
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    dates = quarter_ends(start, end)

    fund = _read(conn, f"select * from {S}.fundamentals")
    labels = _read(conn, f"select cik, as_of, severe_fall, max_drawdown_12m, label_source from {S}.labels")
    themes = _read(conn, f"select id, slug from {S}.themes where active")
    att = _read(conn, f"select theme_id, source, week_start, article_count, share_of_news, tone "
                      f"from {S}.theme_attention")
    texts = _read(conn, f"select cik, filed_on, sim_prev_full, sim_prev_risk, theme_mentions from {S}.filings_text")

    for df, cols in ((fund, ["filed_on"]), (labels, ["as_of"]), (texts, ["filed_on"])):
        for c in cols:
            if not df.empty:
                df[c] = pd.to_datetime(df[c])

    # theme heat at each date (shared across companies), one set per attention source
    heat_by_date: dict[pd.Timestamp, dict] = {}
    wiki_by_date: dict[pd.Timestamp, dict] = {}
    slug_by_id = dict(zip(themes["id"], themes["slug"], strict=True)) if not themes.empty else {}
    g_att = att[att["source"] == "gdelt"] if not att.empty else att
    w_att = att[att["source"] == "wikipedia"] if not att.empty else att
    for t in dates:
        heat_by_date[t] = {slug: attention.heat(g_att[g_att["theme_id"] == tid], t)
                           for tid, slug in slug_by_id.items()} if not g_att.empty else {}
        wiki_by_date[t] = {slug: attention.heat(w_att[w_att["theme_id"] == tid], t)
                           for tid, slug in slug_by_id.items()} if not w_att.empty else {}

    rows = []
    for cik, f in fund.groupby("cik"):
        feats = fundamentals.annual_features(f)
        tx = texts[texts["cik"] == cik].sort_values("filed_on") if not texts.empty else texts
        for t in dates:
            r = fundamentals.as_of(feats, t)
            if r is None:
                continue
            rec = {"cik": cik, "as_of": t, **r.to_dict()}
            known_tx = tx[tx["filed_on"] <= t] if not tx.empty else tx
            if not known_tx.empty:
                last = known_tx.iloc[-1]
                rec["sim_prev_full"] = last["sim_prev_full"]
                rec["sim_prev_risk"] = last["sim_prev_risk"]
                rec.update(attention.exposure_pressure(last["theme_mentions"] or {}, heat_by_date.get(t, {})))
            for slug, h in heat_by_date.get(t, {}).items():
                rec[f"heat_{slug}"] = h["heat_z"]
            for slug, h in wiki_by_date.get(t, {}).items():
                rec[f"wheat_{slug}"] = h["heat_z"]
            if not known_tx.empty:
                rec.update({f"wpress_{k[6:]}": v for k, v in attention.exposure_pressure(
                    known_tx.iloc[-1]["theme_mentions"] or {}, wiki_by_date.get(t, {})).items()})
            rows.append(rec)
    panel = pd.DataFrame(rows)
    if panel.empty:
        return panel
    if not labels.empty:
        panel = panel.merge(labels, on=["cik", "as_of"], how="left")
    return panel


def feature_columns(panel: pd.DataFrame, before: pd.Timestamp | None = None) -> list[str]:
    """Numeric feature columns. Which ones are kept is decided only from rows before `before`
    (the first test year), so the test years never influence feature choice."""
    skip = {"cik", "as_of", "fiscal_year", "severe_fall", "max_drawdown_12m", "revenue_decel", "fwd_return_12m"}
    ref = panel if before is None else panel[pd.to_datetime(panel["as_of"]) < before]
    cols = [c for c in panel.columns if c not in skip and panel[c].dtype.kind in "fcib"]
    return [c for c in cols if ref[c].notna().mean() > 0.05 and np.isfinite(ref[c].dropna()).all()]


# Feature groups that start after the first test year (Wikipedia page views begin July 2015), so
# feature_columns would always drop them. They are forced in by name, chosen in advance from the
# backlog (docs/NIGHTLY.md item 9), never from test results; missing before the data exist.
FORCED_PREFIXES = ("wheat_", "wpress_")


def forced_feature_columns(panel: pd.DataFrame, chosen: list[str]) -> list[str]:
    """Columns with a FORCED_PREFIXES prefix, numeric, not already chosen. Infinite values become NaN."""
    cols = [c for c in panel.columns if c.startswith(FORCED_PREFIXES) and c not in chosen
            and panel[c].dtype.kind in "fcib" and panel[c].notna().any()]
    for c in cols:
        panel[c] = panel[c].replace([np.inf, -np.inf], np.nan)
    return cols
