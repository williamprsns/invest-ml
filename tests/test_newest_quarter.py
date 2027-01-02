import json

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab

LAST, T = pd.Series({"period_end": "2014-12-31"}), pd.Timestamp("2015-06-30")


def point(start, end, filed, val, form="10-Q"):
    return {"start": start, "end": end, "filed": filed, "val": val, "form": form, "accn": filed}


def quarter(filed, now, was, year=2015):
    return [point(f"{year}-01-01", f"{year}-03-31", filed, now), point(f"{year - 1}-01-01", f"{year - 1}-03-31", filed, was)]


def figure(points, last=LAST, t=T, value=1000.0):
    got = policy.parse_quarters({"facts": {"us-gaap": {policy.QUARTER_TAG: {"units": {"USD": points}}}}})
    return policy.quarter_field(pd.DataFrame(got, columns=["period_end", "filed_on", "profit", "before"]), last, t,
                                value)["quarter_profit_rise"]


def test_the_rise_is_measured_inside_one_report_and_over_the_public_value():
    assert figure(quarter("2015-05-08", 30.0, 10.0)) == pytest.approx(0.02)
    assert figure(quarter("2015-05-08", -30.0, 10.0)) == pytest.approx(-0.04)
    # last year's own report said 25, this year's says 10 after a change of rules: only this year's pair counts
    assert figure(quarter("2014-05-08", 25.0, 5.0, 2014) + quarter("2015-05-08", 30.0, 10.0)) == pytest.approx(0.02)


def test_point_in_time_nothing_filed_later_changes_the_figure():
    own = quarter("2015-05-08", 30.0, 10.0)
    assert np.isnan(figure(quarter("2015-07-01", 30.0, 10.0)))  # filed the day after the decision
    later = quarter("2015-08-08", 99.0, 1.0) + quarter("2016-05-08", 500.0, 1.0, 2016)
    later += [point("2015-04-01", "2015-06-30", "2015-08-08", 700.0), point("2014-04-01", "2014-06-30", "2015-08-08", 1.0)]
    assert figure(own + later) == figure(own)
    assert "quarter_profit_rise" in lab.FIELDS and "quarter_profit_rise" not in policy.FEATS


def test_only_a_fresh_quarter_after_the_yearly_accounts_counts():
    own = quarter("2015-05-08", 30.0, 10.0)
    assert np.isnan(figure(own, last=pd.Series({"period_end": "2015-03-31"})))  # already inside the yearly accounts
    assert np.isnan(figure(own, t=pd.Timestamp("2016-06-30")))  # a year old: not news
    assert np.isnan(figure([]))


def test_a_quarter_that_follows_a_loss_is_a_recovery_not_a_rise():
    assert np.isnan(figure(quarter("2015-05-08", 30.0, -500.0)))
    assert np.isnan(figure(quarter("2015-05-08", 30.0, 0.0)))


def test_half_years_yearly_reports_and_missing_or_unequal_quarters_are_blank():
    half = [point("2014-12-28", "2015-06-27", "2015-06-29", 60.0), point("2013-12-29", "2014-06-28", "2015-06-29", 10.0)]
    assert np.isnan(figure(half))
    assert np.isnan(figure(quarter("2015-05-08", 30.0, 10.0)[:1]))  # no year before in the report
    assert np.isnan(figure([{**p, "form": "10-K"} for p in quarter("2015-05-08", 30.0, 10.0)]))
    odd = [point("2014-12-01", "2015-03-31", "2015-05-08", 30.0), point("2014-01-08", "2014-03-31", "2015-05-08", 10.0)]
    assert np.isnan(figure(odd))  # 120 days against 82


def test_the_check_counts_companies_with_spare_cash_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "industry": "Tech", "sic3": "737", "fcf": 1.0 if c < 40 else -1.0,
             **{k: float(c) for k in lab.QUARTER_LIKE}, "earnings_yield": 1.0 if c % 2 else -1.0,
             "quarter_profit_rise": np.nan if c == 0 and y == 2014 else c / 100} for y in (2013, 2014) for c in range(50)]
    a, b = lab.figure_check(pd.DataFrame(rows), {1, 25}, "quarter_profit_rise", lab.QUARTER_LIKE)  # no ret column at all
    assert a["companies"] == a["with_figure"] == 40 and a["kept"] is None and b["kept"] == 0.975
    assert a["top30_least"] == 0.1 and a["top30_codes"] == {"737": 30} and a["top30_loss_making"] == 15
    assert a["like"]["roic"] == 1 and json.dumps([a, b])
