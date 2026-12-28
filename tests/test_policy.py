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


def test_a_size_filed_in_thousands_is_undone_and_real_giants_are_left_alone():
    def r(rev, eq, n):
        return pd.Series({"revenue": rev, "equity": eq, "shares_diluted": n})
    assert policy.true_float(5.6e12, 1.89e8, r(3.3e9, 4.2e9, 1.9e8)) == pytest.approx(5.6e9)  # like Garmin
    assert policy.true_float(3.1e19, 7e8, r(1.1e10, 2.9e9, 8e8)) == pytest.approx(3.1e10)  # filed in billions
    assert policy.true_float(8e11, 4.9e8, r(1.8e11, 2.8e10, 5e8)) == 8e11  # a $1,600 share with sales to match
    assert policy.true_float(4e10, 2e8, r(1e8, 2e8, 2e8)) == 4e10  # very dear, but an ordinary share price
    assert policy.true_float(5.6e12, 1.89e8, r(np.nan, np.nan, np.nan)) == 5.6e12  # nothing to check it against


def yearly(rows):
    cols = ["fiscal_year", "period_end", "filed_on", "revenue", "gross_profit", "operating_income", "net_income", "cfo",
            "capex", "sbc", "total_debt", "cash", "equity", "shares_diluted"]
    return pd.DataFrame([[y, f"{y}-12-31", f"{y + 1}-02-20", 100.0, gp, 20.0, 10.0, 15.0, 5.0, 1.0, debt, 5.0, eq, 10.0]
                         for y, gp, debt, eq in rows], columns=cols)


def test_capital_fields_use_only_reports_filed_by_the_decision_date():
    t = pd.Timestamp("2015-06-30")
    p = pts([("2014-06-30", "2015-02-20", 1e9, 1e7), ("2015-06-30", "2016-02-20", 1.1e9, 1e7)])
    none = pd.DataFrame(columns=["period_end", "filed_on", "div", "tag"]).astype(
        {"period_end": "datetime64[ns]", "filed_on": "datetime64[ns]"})
    past = [(2013, 40.0, 20.0, 80.0), (2014, 60.0, 30.0, 90.0)]
    rows = [policy.cohort_rows(1, p, none, yearly(past + later), [t], None, None)[0]
            for later in ([], [(2015, 999.0, 1.0, 1.0)])]  # the 2015 report was filed after t
    for r in rows:
        assert r["capital_growth"] == pytest.approx(0.2) and r["gross_to_capital"] == pytest.approx(0.5)


def test_capital_fields_are_blank_rather_than_guessed():
    gap = policy.capital_fields(yearly([(2012, 40.0, 20.0, 80.0), (2014, 60.0, 30.0, 90.0)]))
    assert np.isnan(gap["capital_growth"]) and gap["gross_to_capital"] == pytest.approx(0.5)
    negative = policy.capital_fields(yearly([(2013, 40.0, 0.0, -80.0), (2014, 60.0, 0.0, -90.0)]))
    assert np.isnan(negative["capital_growth"]) and np.isnan(negative["gross_to_capital"])
    assert not {"capital_growth", "gross_to_capital"} & set(policy.FEATS)
