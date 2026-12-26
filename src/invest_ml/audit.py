"""Automatic audit after every training run (docs/NIGHTLY.md backlog 4, 17 Dec 2026).

Fixed checks, each ok / warn / fail, written to model_runs.metrics.auto_audit. It records; it never
blocks a run or changes the acceptance rule. The full backtest-audit by a nightly session still decides.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

AUC_CEILING = 0.85
SINGLE_FEATURE_AUC_FAIL = 0.80
MIN_YEARS_WON_SHARE = 2 / 3
MAX_ONE_YEAR_GAIN_SHARE = 0.5
OUTCOME_NAME_PARTS = ("severe_fall", "fwd_return", "max_drawdown", "delisted", "is_active", "label")
RANK = {"ok": 0, "warn": 1, "fail": 2}


def _check(status: str, detail: str) -> dict:
    return {"status": status, "detail": detail}


def embargo(by_year: list[dict]) -> dict:
    bad = []
    for y in by_year:
        last = y.get("train_last_as_of")
        if last is None:
            return _check("warn", "training dates not recorded")
        if pd.Timestamp(last) + pd.DateOffset(months=config.HORIZON_MONTHS) > pd.Timestamp(year=y["year"], month=1, day=1):
            bad.append(y["year"])
    return _check("fail", f"training outcomes overlap test years {bad}") if bad else _check(
        "ok", "every training outcome ends before its test year")


def holdout_isolation(importance_year: int | None, feature_choice_before: pd.Timestamp | None) -> dict:
    problems = []
    if importance_year is not None and importance_year >= config.HOLDOUT_FIRST_YEAR:
        problems.append(f"feature importance from {importance_year}")
    if feature_choice_before is None or feature_choice_before.year > config.HOLDOUT_FIRST_YEAR:
        problems.append("feature choice not limited to pre-holdout rows")
    return _check("fail", "; ".join(problems)) if problems else _check(
        "ok", f"importance from {importance_year}, feature choice before {feature_choice_before.date()}")


def leak_names(features: list[str]) -> dict:
    hits = [f for f in features if any(part in f.lower() for part in OUTCOME_NAME_PARTS)]
    return _check("fail", f"outcome-like feature names: {hits}") if hits else _check("ok", "no outcome-like names")


def leak_strength(panel: pd.DataFrame, features: list[str], target: str = "severe_fall") -> dict:
    df = panel.dropna(subset=[target])
    df = df[pd.to_datetime(df["as_of"]).dt.year <= config.DEV_LAST_TEST_YEAR]
    y = df[target].astype(int).values
    if len(np.unique(y)) < 2:
        return _check("warn", "not enough development labels to check")
    best, best_f = 0.5, None
    for f in features:
        x = df[f].astype(float)
        if x.notna().sum() < 50 or x.nunique() < 2:
            continue
        a = roc_auc_score(y, x.fillna(x.median()).values)
        a = max(a, 1 - a)
        if a > best:
            best, best_f = a, f
    status = "fail" if best >= SINGLE_FEATURE_AUC_FAIL else "ok"
    return _check(status, f"strongest single feature {best_f} AUC {best:.3f} on development years")


def auc_ceiling(pooled: dict) -> dict:
    auc = pooled.get("auc_model")
    if auc is None:
        return _check("warn", "no pooled AUC")
    return _check("fail" if auc > AUC_CEILING else "ok", f"pooled model AUC {auc:.3f} (ceiling {AUC_CEILING})")


def steadiness(by_year: list[dict]) -> dict:
    gains = [(y["year"], y["model"]["auc"] - y["baseline"]["auc"]) for y in by_year
             if y["model"].get("auc") is not None and y["baseline"].get("auc") is not None]
    if not gains:
        return _check("warn", "no scored years")
    won = sum(g > 0 for _, g in gains) / len(gains)
    pos = sum(g for _, g in gains if g > 0)
    top_year, top = max(gains, key=lambda t: t[1])
    share = top / pos if pos > 0 else 1.0
    status = "ok" if won >= MIN_YEARS_WON_SHARE and share <= MAX_ONE_YEAR_GAIN_SHARE else "warn"
    return _check(status, f"beat baseline in {won:.0%} of {len(gains)} years; largest one-year share of gain "
                          f"{share:.0%} ({top_year})")


def label_sources(panel: pd.DataFrame, pooled: dict, years: list[int], target: str = "severe_fall") -> dict:
    by_src = pooled.get("by_label_source") or {}
    if not by_src:
        return _check("warn", "no label-source split recorded")
    notes = []
    one_class = sorted(s for s, v in by_src.items() if v.get("auc") is None)
    if one_class:
        notes.append(f"one-class sources (AUC undefined): {one_class}")
    if "label_source" in panel:
        lab = panel.dropna(subset=[target])
        yr = pd.to_datetime(lab["as_of"]).dt.year
        no_price = [y for y in years if not ((yr == y) & (lab["label_source"] == "price")).any()]
        if no_price:
            notes.append(f"test years with no price labels: {no_price}")
    return _check("warn", "; ".join(notes)) if notes else _check("ok", "every source has both outcomes")


def run(panel: pd.DataFrame, features: list[str], res, feature_choice_before: pd.Timestamp | None) -> dict:
    checks = {
        "embargo": embargo(res.by_year),
        "holdout_isolation": holdout_isolation(res.importance_year, feature_choice_before),
        "leak_names": leak_names(features),
        "leak_strength": leak_strength(panel, features),
        "auc_ceiling": auc_ceiling(res.pooled),
        "steadiness": steadiness(res.by_year),
        "label_sources": label_sources(panel, res.pooled, [y["year"] for y in res.by_year]),
    }
    verdict = max((c["status"] for c in checks.values()), key=RANK.__getitem__)
    return {"verdict": verdict, "checks": checks}
