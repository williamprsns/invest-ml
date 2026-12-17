"""Automatic audit (backlog 4): each check fires on a planted fault and stays quiet on a clean panel."""

import numpy as np
import pandas as pd
import pytest

from invest_ml import audit, model


def _panel(seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 6000
    as_of = pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2024-12-31", freq="QE"), n))
    signal = rng.normal(size=n)
    df = pd.DataFrame({"cik": rng.integers(1, 700, n), "as_of": as_of,
                       **{f: rng.normal(size=n) for f in model.BASELINE_FEATURES},
                       "press_ai_substitution": signal,
                       "label_source": rng.choice(["price", "sec_distress"], n, p=[0.8, 0.2])})
    df["severe_fall"] = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * np.abs(signal) - 2.5)))).astype(int)
    return df


FEATS = [*model.BASELINE_FEATURES, "press_ai_substitution"]


@pytest.fixture(scope="module")
def clean():
    df = _panel()
    res = model.walk_forward(df, FEATS, first_test_year=2012, last_test_year=2024)
    return df, res


def test_clean_panel_passes_the_hard_checks(clean):
    df, res = clean
    out = audit.run(df, FEATS, res, pd.Timestamp("2012-01-01"))
    for name in ("embargo", "holdout_isolation", "leak_names", "leak_strength", "auc_ceiling"):
        assert out["checks"][name]["status"] == "ok", (name, out["checks"][name])
    assert out["verdict"] in ("ok", "warn")


def test_embargo_fires_on_a_training_row_inside_the_window(clean):
    _, res = clean
    rows = [dict(y) for y in res.by_year]
    rows[3]["train_last_as_of"] = f"{rows[3]['year'] - 1}-06-30"
    assert audit.embargo(rows)["status"] == "fail"
    assert audit.embargo(res.by_year)["status"] == "ok"


def test_holdout_isolation_fires():
    assert audit.holdout_isolation(2023, pd.Timestamp("2012-01-01"))["status"] == "fail"
    assert audit.holdout_isolation(2021, pd.Timestamp("2025-01-01"))["status"] == "fail"
    assert audit.holdout_isolation(2021, pd.Timestamp("2012-01-01"))["status"] == "ok"


def test_leak_by_name_fires():
    assert audit.leak_names([*FEATS, "delisted_flag"])["status"] == "fail"
    assert audit.leak_names(FEATS)["status"] == "ok"


def test_leak_by_strength_fires_on_the_outcome_itself():
    df = _panel(22)
    df["copy"] = df["severe_fall"] + np.random.default_rng(0).normal(scale=0.1, size=len(df))
    assert audit.leak_strength(df, [*FEATS, "copy"])["status"] == "fail"
    assert audit.leak_strength(df, FEATS)["status"] == "ok"


def test_auc_ceiling_fires():
    assert audit.auc_ceiling({"auc_model": 0.91})["status"] == "fail"
    assert audit.auc_ceiling({"auc_model": 0.66})["status"] == "ok"


def test_steadiness_warns_when_one_year_carries_the_gain():
    def yr(y, g):
        return {"year": y, "model": {"auc": 0.6 + g}, "baseline": {"auc": 0.6}}
    lucky = [yr(2012, 0.3), *[yr(y, 0.001) for y in range(2013, 2020)]]
    steady = [yr(y, 0.05) for y in range(2012, 2020)]
    assert audit.steadiness(lucky)["status"] == "warn"
    assert audit.steadiness(steady)["status"] == "ok"


def test_label_sources_warns_on_one_class_source_and_years_without_prices():
    df = _panel(23)
    df.loc[df["as_of"].dt.year == 2019, "label_source"] = "sec_distress"
    pooled = {"by_label_source": {"price": {"auc": 0.6}, "sec_distress": {"auc": None}}}
    out = audit.label_sources(df, pooled, [2018, 2019])
    assert out["status"] == "warn" and "2019" in out["detail"] and "sec_distress" in out["detail"]
