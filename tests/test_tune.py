"""Automatic tuning (backlog 2): development years only, fixed grid, main's setting untouched."""

import numpy as np
import pandas as pd

from invest_ml import config, model, tune


def _panel(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 6000
    as_of = pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2024-12-31", freq="QE"), n))
    signal = rng.normal(size=n)
    df = pd.DataFrame({"cik": rng.integers(1, 700, n), "as_of": as_of,
                       **{f: rng.normal(size=n) for f in model.BASELINE_FEATURES},
                       "press_ai_substitution": signal})
    df["severe_fall"] = (rng.random(n) < 1 / (1 + np.exp(-(2.5 * np.abs(signal) - 3)))).astype(int)
    return df


FEATS = [*model.BASELINE_FEATURES, "press_ai_substitution"]


def _small_grid(monkeypatch):
    full = tune.grid()
    monkeypatch.setattr(tune, "grid", lambda: [full[0], full[1], full[-1]])


def test_make_model_default_is_mains_setting():
    p = model.make_model().get_params()
    assert {k: p[k] for k in model.DEFAULT_PARAMS} == {"max_depth": 4, "learning_rate": 0.05, "max_iter": 300,
                                                       "min_samples_leaf": 50, "l2_regularization": 1.0}
    assert p["class_weight"] == "balanced" and p["random_state"] == 0
    assert model.make_model({"max_depth": 6}).get_params()["max_depth"] == 6


def test_grid_is_the_fixed_written_up_grid():
    g = tune.grid()
    assert len(g) == 9 and g[0] == model.DEFAULT_PARAMS
    assert {(s["max_depth"], s["learning_rate"], s["min_samples_leaf"]) for s in g[1:]} == {
        (d, lr, leaf) for d in (3, 6) for lr in (0.03, 0.1) for leaf in (50, 200)}
    assert all(s["max_iter"] == 300 and s["l2_regularization"] == 1.0 for s in g)


def test_holdout_rows_never_change_a_tuning_score(monkeypatch):
    _small_grid(monkeypatch)
    df = _panel(11)
    a = tune.tune(df, FEATS)
    # scramble everything dated in the holdout: outcomes flipped, features replaced, extra rows planted
    hold = pd.to_datetime(df["as_of"]).dt.year >= config.HOLDOUT_FIRST_YEAR
    df2 = df.copy()
    df2.loc[hold, "severe_fall"] = 1 - df2.loc[hold, "severe_fall"]
    df2.loc[hold, "press_ai_substitution"] = 0.0
    extra = df[hold].head(500).assign(cik=99999)
    b = tune.tune(pd.concat([df2, extra], ignore_index=True), FEATS)
    c = tune.tune(df[~hold], FEATS)
    for x, y, z in zip(a["results"], b["results"], c["results"], strict=True):
        assert x["auc_gain"] == y["auc_gain"] == z["auc_gain"]
        assert x["years"] and max(x["years"]) <= config.DEV_LAST_TEST_YEAR
        assert "holdout" not in x


def test_candidate_needs_a_clear_gain_over_current(monkeypatch):
    _small_grid(monkeypatch)
    out = tune.tune(_panel(12), FEATS)
    cur = out["current"]["auc_gain"]
    if out["candidate"] is not None:
        assert out["candidate"]["auc_gain"] >= cur + tune.MIN_IMPROVEMENT
        assert out["candidate"]["params"] != model.DEFAULT_PARAMS
    else:
        assert out["best"]["auc_gain"] < cur + tune.MIN_IMPROVEMENT or out["best"] is out["current"]
