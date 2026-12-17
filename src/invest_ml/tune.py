"""Automatic tuning on the development years only (docs/NIGHTLY.md backlog 2, 17 Dec 2026).

Rules:
1. Every panel row dated in or after config.HOLDOUT_FIRST_YEAR is dropped before anything else, so the
   locked holdout can never influence a tuning score.
2. Each setting in the fixed GRID gets the same embargoed walk-forward as main, on development test years
   only, and is scored by its pooled development AUC gain over the baseline.
3. The best setting is a candidate only if its gain beats main's current setting by MIN_IMPROVEMENT.
   A candidate is never merged or used here: a nightly session judges it as a one-change experiment.
4. The grid is fixed in code and written up in docs/EXPERIMENTS.md before any result was seen.
"""

from __future__ import annotations

import itertools

import pandas as pd

from . import config, model

MIN_IMPROVEMENT = 0.005
FIRST_TEST_YEAR = 2012


def grid() -> list[dict]:
    out = [dict(model.DEFAULT_PARAMS)]
    for depth, lr, leaf in itertools.product([3, 6], [0.03, 0.1], [50, 200]):
        out.append({"max_depth": depth, "learning_rate": lr, "max_iter": 300, "min_samples_leaf": leaf,
                    "l2_regularization": 1.0})
    return out


def development_only(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows dated before the locked holdout. Outcomes of 2021 rows end in 2022, as in main's development block."""
    as_of = pd.to_datetime(panel["as_of"])
    return panel[as_of < pd.Timestamp(year=config.HOLDOUT_FIRST_YEAR, month=1, day=1)].copy()


def score_setting(dev_panel: pd.DataFrame, features: list[str], params: dict) -> dict:
    res = model.walk_forward(dev_panel, features, first_test_year=FIRST_TEST_YEAR,
                             last_test_year=config.DEV_LAST_TEST_YEAR, params=params)
    dev = res.development
    return {"params": params, "auc_gain": dev.get("auc_gain"), "gain_ci95": dev.get("gain_ci95"),
            "auc_model": dev.get("auc_model"), "n": dev.get("n"), "years": dev.get("years", []),
            "by_year": res.by_year, "development": dev}


def tune(panel: pd.DataFrame, features: list[str], on_result=None) -> dict:
    """Score every setting; on_result(result) is called after each one (for logging)."""
    dev_panel = development_only(panel)
    results = []
    for params in grid():
        r = score_setting(dev_panel, features, params)
        results.append(r)
        if on_result is not None:
            on_result(r)
    current = results[0]
    scored = [r for r in results if r["auc_gain"] is not None]
    best = max(scored, key=lambda r: r["auc_gain"]) if scored else None
    is_candidate = (best is not None and current["auc_gain"] is not None and best is not current
                    and best["auc_gain"] >= current["auc_gain"] + MIN_IMPROVEMENT)
    return {"results": results, "current": current, "best": best, "candidate": best if is_candidate else None}
