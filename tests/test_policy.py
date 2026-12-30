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


HISTORY = [("2011-06-30", "2012-02-20", 1.0e9, 1e7), ("2012-06-30", "2013-02-20", 0.8e9, 1e7),
           ("2013-06-30", "2014-02-20", 1.2e9, 1e7), ("2014-06-30", "2015-02-20", 1.5e9, 1e7)]


def test_past_returns_use_only_covers_already_filed():
    now = policy.past_returns(pts(HISTORY), T)
    assert now["past_return"] == pytest.approx(0.25) and now["past_worst"] == pytest.approx(-0.20)
    later = pts([*HISTORY, ("2015-06-30", "2016-02-20", 0.1e9, 1e7)])  # filed after T, so it must change nothing
    assert policy.past_returns(later, T) == now
    assert policy.past_returns(later, pd.Timestamp("2016-06-30"))["past_worst"] == pytest.approx(0.1 / 1.5 - 1)
    # the value for June 2014 was not public before February 2015
    assert policy.past_returns(pts(HISTORY), pd.Timestamp("2014-06-30"))["past_return"] == pytest.approx(0.50)


def test_past_returns_are_missing_when_history_is_short_old_or_has_gaps():
    one = policy.past_returns(pts(HISTORY[2:]), T)
    assert one["past_return"] == pytest.approx(0.25) and np.isnan(one["past_worst"])
    assert all(np.isnan(v) for v in policy.past_returns(pts(HISTORY[3:]), T).values())
    assert all(np.isnan(v) for v in policy.past_returns(pts(HISTORY[:3]), T).values())  # newest value too old
    assert np.isnan(policy.past_returns(pts([HISTORY[1], HISTORY[3]]), T)["past_return"])  # two years apart


def test_no_model_sees_past_returns():
    assert not {"past_return", "past_worst"} & set(policy.FEATS)


def covers(rows):
    """rows: accession, date the cover states, filed, public value, the year end the report covers."""
    usd, sh, assets = [], [], []
    for a, end, filed, val, ye in rows:
        usd.append({"accn": a, "end": end, "filed": filed, "val": val, "form": "10-K"})
        sh.append({"accn": a, "end": filed, "val": 100.0})
        assets += [{"accn": a, "end": e, "filed": filed, "val": 1.0, "form": "10-K"} for e in (f"{int(ye[:4]) - 1}{ye[4:]}", ye)]
    return {"cik": 1, "facts": {"dei": {"EntityPublicFloat": {"units": {"USD": usd}},
                                        "EntityCommonStockSharesOutstanding": {"units": {"shares": sh}}},
                                "us-gaap": {"Assets": {"units": {"USD": assets}}}}}


GOOD = [("a", "2012-06-30", "2013-02-10", 900.0, "2012-12-31"), ("b", "2013-06-30", "2014-02-10", 1000.0, "2013-12-31")]


def when(rows):
    return [(str(r["float_date"]), r["float_usd"], r["moved"]) for r in policy.parse_covers(covers(rows))]


def test_covers_with_the_year_end_or_last_years_date_go_back_to_june():
    right = [("2012-06-30", 900.0, False), ("2013-06-30", 1000.0, False)]
    assert when(GOOD) == right  # nothing to put right
    year_end = [*GOOD, ("c", "2014-12-31", "2015-02-12", 1100.0, "2014-12-31")]  # like Boeing
    left_in = [*GOOD, ("c", "2013-06-30", "2015-02-25", 1100.0, "2014-12-31")]  # like Truist
    assert when(year_end) == when(left_in) == [*right, ("2014-06-30", 1100.0, True)]
    same = [*GOOD, ("c", "2013-06-30", "2015-02-25", 1000.0, "2014-12-31")]  # last year's value too: nothing new to use
    assert when(same) == right
    first = [("a", "2012-12-31", "2013-02-10", 900.0, "2012-12-31")]  # just listed: the year end may be right
    assert when(first) == [("2012-12-31", 900.0, False)]
    odd = [*GOOD, ("c", "2014-09-30", "2015-02-12", 1100.0, "2014-12-31")]  # neither slip: left as stated
    assert when(odd)[-1] == ("2014-09-30", 1100.0, False)


def test_put_right_covers_use_only_what_their_own_report_says():
    slip = [*GOOD, ("c", "2014-12-31", "2015-02-12", 1100.0, "2014-12-31")]
    later = [*slip, ("d", "2014-06-30", "2015-09-01", 5000.0, "2014-12-31"), ("e", "2015-06-30", "2016-02-12", 1.0, "2015-12-31")]
    known = pd.Timestamp("2015-06-30").date()
    a, b = ([r for r in policy.parse_covers(covers(x)) if r["filed_on"] <= known] for x in (slip, later))
    assert a == b and a[-1]["float_usd"] == 1100.0


def test_a_shop_whose_quarter_ends_in_august_keeps_its_outcome():
    p = pts([("2013-08-03", "2014-03-14", 4e8, 1e7), ("2014-08-02", "2015-03-13", 5e8, 1e7)])
    t = pd.Timestamp("2013-06-30")
    assert policy.outcome(p, t, None, None)[::2] == (pytest.approx(0.25), "float")
    assert policy.outcome(p, t, None, None, policy.OLD_WINDOW)[2] == "missing"
    two = pts([("2013-05-20", "2013-09-01", 1e8, 1e7),
               ("2013-07-05", "2014-03-14", 4e8, 1e7), ("2014-07-01", "2015-03-13", 5e8, 1e7)])
    assert policy.outcome(two, t, None, None)[0] == pytest.approx(0.25)  # the closest one, not the first
    early = pts([("2013-06-10", "2013-09-01", 1e8, 1e7), *[(str(r.float_date.date()), "2014-03-14", r.float_usd, r.shares)
                                                          for r in two.iloc[1:].itertuples()]])
    assert policy.outcome(early, t, None, None, policy.OLD_WINDOW)[0] == pytest.approx(3.0)  # the first, as it was recorded
    assert policy.outcome(early, t, None, None)[0] == pytest.approx(0.25)


def test_june_value_is_divided_by_junes_shares_when_a_report_says_them():
    def count(accn, form, at, filed, n):
        return {"accn": accn, "form": form, "end": at, "filed": filed, "val": n}
    facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        count("q1", "10-Q", "2020-07-22", "2020-08-05", 380.0), count("k", "10-K", "2021-02-03", "2021-02-17", 670.0),
        count("late", "10-Q/A", "2020-07-01", "2021-05-01", 1.0)]}}}}}  # the amendment came after the yearly report
    cover = {"cik": 1, "float_date": pd.Timestamp("2020-06-30").date(), "float_usd": 3800.0, "shares": 670.0,
             "value_per_share": 3800 / 670, "filed_on": pd.Timestamp("2021-02-17").date()}
    assert policy.june_shares(facts, [cover])[0]["value_per_share"] == pytest.approx(10.0)
    alone = {**cover, "float_date": pd.Timestamp("2019-06-28").date()}
    assert policy.june_shares(facts, [alone])[0]["shares"] == 670.0  # no count near that June: the report's own stays


def test_a_reverse_split_of_any_size_is_not_a_gain():
    a = {"float_usd": 300.0, "shares": 168.0, "value_per_share": 300 / 168}
    b = {"float_usd": 105.0, "shares": 14.0, "value_per_share": 7.5}
    assert policy.per_share_return(a, {**b, "june": True}) == pytest.approx(-0.65)
    assert policy.per_share_return(a, b) == pytest.approx(3.2)  # as recorded up to strategy 43
