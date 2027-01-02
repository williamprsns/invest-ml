import json

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab

DOUBT, WHOLE, NET = policy.DOUBT_TAG, policy.CREDITS_TAG, policy.CREDITS_NET_TAG
LAST, T = pd.Series({"period_end": "2014-12-31"}), pd.Timestamp("2015-06-30")


def doubts(rows):
    """rows: (tag, year end, filed, value) -> what load() hands to cohort_rows; one report a filing date"""
    out: dict = {}
    for tag, end, filed, val in rows:
        out.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(
            {"end": end, "filed": filed, "val": val, "form": "10-K", "accn": filed})
    got = policy.parse_tax_doubt({"facts": {"us-gaap": out}})
    return pd.DataFrame(got, columns=["period_end", "filed_on", "doubt", "before"])


def figure(rows, last=LAST, t=T):
    return policy.tax_doubt_field(doubts(rows), last, t)["tax_doubt_eased"]


def report(filed, now, was, credits=100.0, tag=WHOLE, end="2014-12-31", before="2013-12-31"):
    return [(DOUBT, end, filed, now), (DOUBT, before, filed, was), (tag, end, filed, credits), (tag, before, filed, credits)]


def test_doubt_that_eased_is_above_nought_and_both_ways_of_stating_the_credits_agree():
    assert figure(report("2015-02-20", 20.0, 80.0)) == pytest.approx(0.6)
    assert figure(report("2015-02-20", 80.0, 20.0)) == pytest.approx(-0.6)
    net = [(DOUBT, "2014-12-31", "2015-02-20", 20.0), (DOUBT, "2013-12-31", "2015-02-20", 80.0),
           (NET, "2014-12-31", "2015-02-20", 80.0), (NET, "2013-12-31", "2015-02-20", 20.0)]
    assert figure(net) == pytest.approx(0.6)


def test_point_in_time_nothing_filed_later_changes_the_figure():
    own = report("2015-02-20", 20.0, 80.0)
    later = report("2016-02-20", 5.0, 99.0) + report("2016-02-20", 0.0, 99.0, end="2015-12-31", before="2014-12-31")
    assert figure(own + later) == figure(own)
    assert np.isnan(figure(report("2015-08-01", 20.0, 80.0)))  # filed after the decision
    assert np.isnan(figure(own, pd.Series({"period_end": "2013-12-31"})))  # no year before in its own report
    assert "tax_doubt_eased" in lab.FIELDS and "tax_doubt_eased" not in policy.FEATS


def test_blank_never_a_guess():
    assert np.isnan(figure([]))
    assert np.isnan(figure(report("2015-02-20", 0.0, 0.0)))  # no doubt a year earlier, so nothing to ease
    assert np.isnan(figure(report("2015-02-20", 20.0, 180.0)))  # more doubt than credits is a slip
    assert np.isnan(figure(report("2015-02-20", 20.0, 80.0)[:2]))  # credits not stated
    assert np.isnan(figure(report("2015-02-20", 20.0, 80.0)[::2]))  # no year before in the report
    mixed = [(DOUBT, "2014-12-31", "2015-02-20", 20.0), (DOUBT, "2013-12-31", "2015-02-20", 80.0),
             (WHOLE, "2014-12-31", "2015-02-20", 100.0), (NET, "2013-12-31", "2015-02-20", 20.0)]
    assert np.isnan(figure(mixed))  # one way for one year and the other for the next is not a change


def test_the_check_counts_companies_with_spare_cash_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "industry": "Tech", "sic3": "737", "fcf": 1.0 if c < 40 else -1.0,
             "tax_doubt_eased": np.nan if c == 0 and y == 2014 else c / 100, "earnings_yield": 1.0 if c % 2 else -1.0,
             **{k: float(c) for k in ("loss_years_5", "roic", "op_margin_change", "rev_growth", "log_float", "sbc_to_rev",
                                      "gross_to_capital")}} for y in (2013, 2014) for c in range(50)]
    a, b = lab.tax_doubt_check(pd.DataFrame(rows), {1, 25})  # no ret column at all
    assert a["companies"] == a["with_figure"] == 40 and a["kept"] is None and b["kept"] == 0.975
    assert a["eased_5"] == 35 and a["top30_least"] == 0.1 and a["top30_codes"] == {"737": 30} and a["top30_loss_making"] == 15
    assert a["like"]["roic"] == 1 and json.dumps([a, b])
