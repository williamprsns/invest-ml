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


def relabel(labels: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """labels with every row of the companies in fresh replaced by fresh. Nobody else's row is touched."""
    keep = labels[~labels["cik"].isin(fresh["cik"].unique())]
    return pd.concat([keep, fresh[labels.columns]], ignore_index=True)


def build_panel(conn, start: str = "2010-01-01", end: str | None = None, fresh: pd.DataFrame | None = None) -> pd.DataFrame:
    """fresh: labels to use in place of the stored ones for the companies it names (an experiment never writes them)."""
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    dates = quarter_ends(start, end)

    fund = _read(conn, f"select * from {S}.fundamentals")
    labels = _read(conn, f"select cik, as_of, severe_fall, max_drawdown_12m, label_source from {S}.labels")
    if fresh is not None and not fresh.empty:
        labels = relabel(labels.assign(as_of=pd.to_datetime(labels["as_of"])), fresh)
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


def add_float_labels(panel: pd.DataFrame, float_lab: pd.DataFrame) -> pd.DataFrame:
    """Fill company-quarters that have no label with sec_float labels. Never overwrites a label.

    float_lab: cik, as_of, severe_fall, outcome_known_on (labels.float_labels per company).
    """
    if panel.empty or float_lab.empty:
        return panel
    fl = float_lab[["cik", "as_of", "severe_fall", "outcome_known_on"]].rename(
        columns={"severe_fall": "_fl_severe"})
    fl = fl.assign(as_of=pd.to_datetime(fl["as_of"]), cik=fl["cik"].astype(panel["cik"].dtype))
    out = panel.merge(fl, on=["cik", "as_of"], how="left")
    if "severe_fall" not in out:
        out["severe_fall"] = np.nan
    if "label_source" not in out:
        out["label_source"] = None
    fill = out["severe_fall"].isna() & out["_fl_severe"].notna()
    out["severe_fall"] = out["severe_fall"].astype(object)
    out.loc[fill, "severe_fall"] = out.loc[fill, "_fl_severe"].astype(bool)
    out.loc[fill, "label_source"] = "sec_float"
    out.loc[~fill, "outcome_known_on"] = pd.NaT
    return out.drop(columns=["_fl_severe"])


def float_label_check(labels: pd.DataFrame, float_lab: pd.DataFrame) -> dict:
    """How well sec_float agrees with price labels where both exist (success test 1)."""
    pr = labels[labels["label_source"] == "price"][["cik", "as_of", "severe_fall"]]
    fl = float_lab[["cik", "as_of", "severe_fall"]].rename(columns={"severe_fall": "fl"})
    both = pr.assign(as_of=pd.to_datetime(pr["as_of"])).merge(
        fl.assign(as_of=pd.to_datetime(fl["as_of"])), on=["cik", "as_of"])
    if both.empty:
        return {"n_overlap": 0}
    y, f = both["severe_fall"].astype(bool), both["fl"].astype(bool)
    rate_sev = float(f[y].mean()) if y.any() else None
    rate_not = float(f[~y].mean()) if (~y).any() else None
    return {"n_overlap": len(both), "n_price_severe": int(y.sum()), "n_float_severe": int(f.sum()),
            "precision": float(y[f].mean()) if f.any() else None,
            "recall": float(f[y].mean()) if y.any() else None,
            "float_severe_rate_if_price_severe": rate_sev, "float_severe_rate_if_not": rate_not,
            "rate_ratio": (rate_sev / rate_not) if rate_sev is not None and rate_not else None}
