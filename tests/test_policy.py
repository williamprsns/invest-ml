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


def reports(rows):
    return pd.DataFrame([{"period_end": pd.Timestamp(e), "filed_on": pd.Timestamp(f)} for e, f in rows])


def test_filing_speed_counts_days_and_compares_with_the_companys_own_year_before():
    now = policy.filing_speed(reports([("2013-12-31", "2014-02-19"), ("2014-12-31", "2015-03-01")]), T)
    assert now == {"days_to_file": 60.0, "days_to_file_change": 10.0}
    one = policy.filing_speed(reports([("2014-12-31", "2015-03-01")]), T)
    assert one["days_to_file"] == 60.0 and np.isnan(one["days_to_file_change"])
    gap = policy.filing_speed(reports([("2012-12-31", "2013-02-19"), ("2014-12-31", "2015-03-01")]), T)
    assert np.isnan(gap["days_to_file_change"])  # two years apart
    late = policy.filing_speed(reports([("2012-12-31", "2013-02-19"), ("2013-12-31", "2014-02-19")]), T)
    assert all(np.isnan(v) for v in late.values())  # last year's accounts are not out yet


def test_filing_speed_uses_only_reports_already_filed():
    p = pts([("2014-06-30", "2015-02-20", 9e8, 1e7), ("2015-06-30", "2016-02-20", 9e8, 1e7)])
    none = pd.DataFrame(columns=["period_end", "filed_on", "div", "tag"]).astype(
        {"period_end": "datetime64[ns]", "filed_on": "datetime64[ns]"})
    past = [(2013, 40.0, 20.0, 80.0), (2014, 60.0, 30.0, 90.0)]
    a, b = (policy.cohort_rows(1, p, none, yearly(past + later), [T], None, None)[0]
            for later in ([], [(2015, 999.0, 1.0, 1.0)]))  # the 2015 report was filed after T
    assert a["days_to_file"] == b["days_to_file"] > 0 and a["days_to_file_change"] == b["days_to_file_change"]
    assert not {"days_to_file", "days_to_file_change", "why_missing"} & set(policy.FEATS)


def test_why_missing_agrees_with_outcome_and_reads_dates_only():
    p = pts([("2015-08-01", "2016-03-20", 9e8, 1e7), ("2016-07-30", "2017-03-20", 9e8, 1e7)])
    assert policy.outcome(p, T, None, None, 31)[2] == "missing" and policy.why_missing(p, T, 31) == ("start", 32)
    q = pts([("2015-06-30", "2016-02-20", 9e8, 1e7), ("2016-08-02", "2017-03-20", 9e8, 1e7)])
    assert policy.outcome(q, T, None, None, 31)[2] == "missing" and policy.why_missing(q, T, 31) == ("end", 33)
    assert policy.why_missing(q.assign(value_per_share=np.nan, float_usd=np.nan), T, 31) == ("end", 33)
    far = pts([("2020-06-30", "2021-02-20", 9e8, 1e7), ("2022-06-30", "2023-02-20", 9e8, 1e7)])
    assert policy.why_missing(far, pd.Timestamp("2020-06-30")) == ("end", -365)  # a later cover is never looked at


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


def spending(rows):
    """rows: tag, year end, filed, dollars."""
    out = {}
    for tag, end, filed, val in rows:
        start = (pd.Timestamp(end) - pd.Timedelta(days=364)).date().isoformat()
        point = {"start": start, "end": end, "filed": filed, "val": val, "form": "10-K"}
        out.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(point)
    d = pd.DataFrame(policy.parse_research({"facts": {"us-gaap": out}}), columns=["period_end", "filed_on", "research"])
    return d.assign(period_end=pd.to_datetime(d["period_end"]), filed_on=pd.to_datetime(d["filed_on"]))


def test_research_keeps_the_figure_its_own_report_gave():
    main, other, _ = policy.RESEARCH_TAGS
    d = spending([(other, "2014-12-31", "2015-02-20", 30.0), (other, "2014-12-31", "2016-02-20", 99.0),
                  (main, "2014-12-31", "2016-02-20", 40.0)])  # restated and re-tagged a year later
    assert d["research"].tolist() == [30.0] and str(d["filed_on"].iloc[0].date()) == "2015-02-20"
    same_day = spending([(other, "2014-12-31", "2015-02-20", 30.0), (main, "2014-12-31", "2015-02-20", 40.0)])
    assert same_day["research"].tolist() == [40.0]


def test_research_figures_use_only_what_was_filed_by_the_decision_date():
    main = policy.RESEARCH_TAGS[0]
    p = pts([("2014-06-30", "2015-02-20", 1e9, 1e7), ("2015-06-30", "2016-02-20", 1.1e9, 1e7)])
    none = pd.DataFrame(columns=["period_end", "filed_on", "div", "tag"]).astype(
        {"period_end": "datetime64[ns]", "filed_on": "datetime64[ns]"})
    past, own = [(2013, 40.0, 20.0, 80.0), (2014, 60.0, 30.0, 90.0)], (main, "2014-12-31", "2015-02-20", 25.0)

    def row(accounts, spent):
        return policy.cohort_rows(1, p, none, yearly(accounts), [T], None, None, research=spending(spent))[0]

    for r in (row(past, [own]), row(past + [(2015, 1.0, 1.0, 1.0)], [own, (main, "2015-12-31", "2016-02-20", 999.0)])):
        assert r["research_to_value"] == pytest.approx(25.0 / 1e9) and r["research_to_rev"] == pytest.approx(0.25)
    for spent in ([(main, "2014-12-31", "2016-02-20", 25.0)], [(main, "2013-12-31", "2014-02-20", 25.0)], []):
        assert np.isnan(row(past, spent)["research_to_value"])  # filed too late, an older year, or never stated
    assert not {"research_to_value", "research_to_rev"} & set(policy.FEATS)


def taxes(rows):
    """rows: (tag, year end, filed, value) -> what load() hands to cohort_rows"""
    out: dict = {}
    for tag, end, filed, val in rows:
        start = str(pd.Timestamp(end) - pd.DateOffset(years=1) + pd.Timedelta(days=1))[:10]
        out.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(
            {"start": start, "end": end, "filed": filed, "val": val, "form": "10-K", "accn": filed})
    d = pd.DataFrame(policy.parse_tax_paid({"facts": {"us-gaap": out}}), columns=["period_end", "filed_on", "tax_paid", "pretax"])
    return d.assign(period_end=pd.to_datetime(d["period_end"]), filed_on=pd.to_datetime(d["filed_on"]))


def test_tax_paid_uses_only_what_was_filed_by_the_decision_date():
    paid, pretax = policy.TAX_PAID_TAGS[0], policy.PRETAX_TAGS[0]
    last, t = pd.Series({"period_end": "2014-12-31"}), pd.Timestamp("2015-06-30")
    own = [(paid, "2014-12-31", "2015-02-20", 30.0), (pretax, "2014-12-31", "2015-02-20", 100.0)]
    def figure(rows, last=last):
        return policy.tax_paid_field(taxes(rows), last, t)["tax_paid_to_profit"]
    assert figure(own) == pytest.approx(0.3)
    later = [(paid, "2014-12-31", "2016-02-20", 99.0), (paid, "2015-12-31", "2016-02-20", 50.0),
             (pretax, "2015-12-31", "2016-02-20", 60.0), (policy.TAX_PAID_TAGS[1], "2014-12-31", "2016-02-20", 77.0)]
    assert figure(own + later) == pytest.approx(0.3)  # next year's report changes nothing
    assert np.isnan(figure([own[0], (pretax, "2014-12-31", "2015-08-01", 100.0)]))  # one side filed after the decision
    assert np.isnan(figure([own[0]])) and np.isnan(figure([]))  # never a guess
    assert np.isnan(figure([own[0], (pretax, "2014-12-31", "2015-02-20", -5.0)]))  # no profit to compare with
    assert np.isnan(figure(own, pd.Series({"period_end": "2013-12-31"})))
    assert figure([(paid, "2014-12-31", "2015-02-20", -10.0), own[1]]) == pytest.approx(-0.1)  # a refund
    assert "tax_paid_to_profit" not in policy.FEATS


def advances(rows):
    """rows: tag, report, year end, filed, dollars."""
    out = {}
    for tag, accn, end, filed, val in rows:
        point = {"accn": accn, "end": end, "filed": filed, "val": val, "form": "10-K"}
        out.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(point)
    found = policy.parse_paid_ahead({"facts": {"us-gaap": out}})
    d = pd.DataFrame(found, columns=["period_end", "filed_on", "paid_ahead", "before"])
    return d.assign(period_end=pd.to_datetime(d["period_end"]), filed_on=pd.to_datetime(d["filed_on"]))


def test_paid_ahead_compares_years_inside_one_report_so_a_new_tag_is_not_growth():
    new, old, *_ = policy.PAID_AHEAD_TAGS
    d = advances([(old, "a", "2017-12-31", "2018-02-20", 10.0), (old, "a", "2016-12-31", "2018-02-20", 8.0),
                  (new, "b", "2018-12-31", "2019-02-20", 30.0), (new, "b", "2017-12-31", "2019-02-20", 28.0)])
    d = d.set_index("period_end")
    assert d.loc["2017-12-31", ["paid_ahead", "before"]].tolist() == [10.0, 8.0]  # not the 28 a later report gives
    assert d.loc["2018-12-31", ["paid_ahead", "before"]].tolist() == [30.0, 28.0]  # not 30 against 10
    alone = advances([(old, "a", "2014-12-31", "2015-02-20", 10.0)])
    assert np.isnan(alone["before"].iloc[0])


def test_paid_ahead_figures_use_only_what_was_filed_by_the_decision_date():
    tag = policy.PAID_AHEAD_TAGS[1]
    p = pts([("2014-06-30", "2015-02-20", 1e9, 1e7), ("2015-06-30", "2016-02-20", 1.1e9, 1e7)])
    none = pd.DataFrame(columns=["period_end", "filed_on", "div", "tag"]).astype(
        {"period_end": "datetime64[ns]", "filed_on": "datetime64[ns]"})
    past = [(2013, 40.0, 20.0, 80.0), (2014, 60.0, 30.0, 90.0)]
    own = [(tag, "a", "2014-12-31", "2015-02-20", 25.0), (tag, "a", "2013-12-31", "2015-02-20", 20.0)]
    later = [(tag, "b", "2015-12-31", "2016-02-20", 999.0), (tag, "b", "2014-12-31", "2016-02-20", 500.0)]

    def row(accounts, paid):
        return policy.cohort_rows(1, p, none, yearly(accounts), [T], None, None, advance=advances(paid))[0]

    for r in (row(past, own), row(past + [(2015, 1.0, 1.0, 1.0)], own + later)):
        assert r["paid_ahead_to_rev"] == pytest.approx(0.25) and r["paid_ahead_rise"] == pytest.approx(0.05)
    for paid in (later, own[1:], []):  # filed too late, an older year, or never stated
        assert np.isnan(row(past, paid)["paid_ahead_to_rev"]) and np.isnan(row(past, paid)["paid_ahead_rise"])
    assert not {"paid_ahead_to_rev", "paid_ahead_rise"} & set(policy.FEATS)


def test_paid_ahead_reads_the_whole_amount_only_when_it_must():
    def pt(end, val):
        return {"end": end, "val": val, "filed": "2019-02-20", "accn": "a", "form": "10-K"}
    def read(tags):
        got = policy.parse_paid_ahead({"facts": {"us-gaap": {t: {"units": {"USD": ps}} for t, ps in tags.items()}}})
        return next((r["paid_ahead"], r["before"]) for r in got if r["period_end"] == pd.Timestamp("2018-12-31"))
    whole = [pt("2018-12-31", 50.0), pt("2017-12-31", 40.0)]
    assert read({"ContractWithCustomerLiability": whole}) == (50.0, 40.0)
    both = {"ContractWithCustomerLiability": whole, "DeferredRevenueCurrent": [pt("2018-12-31", 30.0), pt("2017-12-31", 28.0)]}
    assert read(both) == (30.0, 28.0)  # the part due within a year comes first
    alone = {**both, "DeferredRevenueCurrent": [pt("2018-12-31", 30.0)]}
    assert read(alone) == (50.0, 40.0)  # but a figure with its year before beats one without, never mixing the two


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


RSU, OPTION = policy.SECOND_PRICE_TAGS[:2]


def _granted(rows):
    """rows: tag, year, price, filed, accession."""
    g: dict = {}
    for tag, y, val, filed, accn in rows:
        g.setdefault(tag, {"units": {"USD/shares": []}})["units"]["USD/shares"].append(
            {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": val, "filed": filed, "accn": accn, "form": "10-K"})
    return {"cik": 1, "facts": {"us-gaap": g}}


def test_second_price_compares_two_years_of_one_tag_in_one_report():
    facts = _granted([(RSU, 2014, 40.0, "2015-02-20", "a"), (RSU, 2015, 22.0, "2016-02-20", "b"),
                      (RSU, 2014, 20.0, "2016-02-20", "b"), (OPTION, 2014, 5.0, "2016-02-20", "b"),
                      (OPTION, 2015, 9.0, "2016-02-20", "b"), (RSU, 2015, 50.0, "2017-02-20", "c"),
                      (RSU, 2014, 10.0, "2017-02-20", "c")])
    d = policy.parse_second_price(facts)
    assert [(r["period_end"].year, round(r["second_ret"], 4)) for r in d] == [(2015, 0.1)]  # a split between reports is no fall


def test_second_price_is_never_known_later_than_the_outcome_and_never_a_feature():
    t = pd.Timestamp("2014-06-30")
    s = pd.DataFrame({"period_end": pd.to_datetime(["2014-12-31", "2015-12-31", "2016-12-31"]), "second_ret": [0.5, 0.1, 0.9],
                      "filed_on": pd.to_datetime(["2015-02-20", "2016-02-20", "2017-02-20"])})
    assert policy.second_return(s, t, pd.Timestamp("2016-02-20"), "float") == 0.1
    assert np.isnan(policy.second_return(s, t, pd.Timestamp("2016-02-19"), "float"))
    assert np.isnan(policy.second_return(s, t, pd.Timestamp("2016-02-20"), "distress"))
    from invest_ml import strategy_lab
    assert "second_ret" not in {*policy.FEATS, *strategy_lab.FIELDS}


def test_second_price_replaces_only_outcomes_twice_or_half_as_high():
    p = pd.DataFrame({"kind": ["float"] * 5 + ["distress"], "ret": [1.65, 1.0, -0.6, 3.0, 2.0, -1.0],
                      "second_ret": [0.2, 0.5, 0.1, 9.0, np.nan, 0.5]})
    assert policy.believe_second_price(p)["ret"].tolist() == [0.2, 1.0, 0.1, 3.0, 2.0, -1.0]
