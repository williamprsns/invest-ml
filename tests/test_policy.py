import numpy as np
import pandas as pd
import pytest

from invest_ml import policy

T = pd.Timestamp("2015-06-30")


def pts(rows):
    return pd.DataFrame([{"float_date": pd.Timestamp(d), "filed_on": pd.Timestamp(f), "float_usd": u, "shares": s,
                          "value_per_share": u / s} for d, f, u, s in rows])


def test_universe_ignores_covers_filed_later():
    p = pts([("2014-06-30", "2015-02-20", 1e8, 1e7), ("2015-06-30", "2016-02-20", 9e9, 1e7)])
    assert policy.eligible(p, T, None) is None
    assert policy.eligible(p, pd.Timestamp("2016-06-30"), None) is not None


def test_split_is_not_a_loss_and_dead_companies_lose_everything():
    p = pts([("2015-06-30", "2016-02-20", 4e8, 1e7), ("2016-06-30", "2017-02-20", 4.4e8, 4e7)])
    ret, known, kind = policy.outcome(p, T, None, None)
    assert ret == pytest.approx(0.10) and known == pd.Timestamp("2017-02-20") and kind == "float"
    assert policy.outcome(p, T, pd.Timestamp("2016-01-05"), True)[0] == -1.0


def test_pick_refuses_unpublished_outcomes():
    rng = np.random.default_rng(0)
    def frame(n, t, known):
        d = pd.DataFrame(rng.normal(size=(n, len(policy.FEATS))), columns=policy.FEATS)
        return d.assign(cik=range(n), as_of=t, known_on=known, ret=rng.normal(size=n), fcf=2.0, div=1.0)
    cohort = frame(200, T, pd.Timestamp("2017-02-01"))
    ok = frame(600, pd.Timestamp("2013-06-30"), pd.Timestamp("2015-02-01"))
    a = policy.pick(cohort, ok, gate=True)
    b = policy.pick(cohort.assign(ret=99.0), ok, gate=True)
    assert list(a["cik"]) == list(b["cik"]) and len(a) > 10
    kept = cohort[cohort["cik"].isin(a["cik"])]
    assert (kept["roic"] > cohort["roic"].median()).all()
    with pytest.raises(AssertionError):
        policy.pick(cohort, ok.assign(known_on=pd.Timestamp("2015-07-01")))


def test_diagnosis_refuses_holdout_decisions():
    from invest_ml import policy_diagnose

    d = pd.DataFrame({"as_of": [pd.Timestamp("2021-06-30")], "cik": [1], "ret": [0.1], "score": [0.5]})
    with pytest.raises(AssertionError):
        policy_diagnose.study(d, d)


def test_float_filed_in_thousands_is_rescaled_both_ways():
    down = pts([("2015-06-30", "2016-02-20", 4e9, 1e7), ("2016-06-30", "2017-02-20", 4.4e6, 1e7)])
    up = pts([("2015-06-30", "2016-02-20", 4e6, 1e7), ("2016-06-30", "2017-02-20", 4.4e9, 1e7)])
    assert policy.outcome(down, T, None, None)[0] == pytest.approx(0.10)
    assert policy.outcome(up, T, None, None)[0] == pytest.approx(0.10)


def test_share_count_filed_in_thousands_is_not_a_loss():
    p = pts([("2015-06-30", "2016-02-20", 4e9, 5e4), ("2016-06-30", "2017-02-20", 4.4e9, 5e7)])
    assert policy.outcome(p, T, None, None)[0] == pytest.approx(0.10)


def test_size_weights_are_capped_and_ignore_outcomes():
    h = pd.DataFrame({"cik": range(40), "log_float": [12.5, 12.0] + [9.0] * 38, "ret": 0.1, "div_ret": 0.0})
    w = policy.size_weights(h)
    assert w.sum() == pytest.approx(1) and w.max() <= 0.10 + 1e-9
    assert (w == policy.size_weights(h.assign(ret=-1.0))).all()
    s = policy.summarise_weighted(h, w, {})
    assert s["price"] == pytest.approx(0.1 - policy.COST)
