import json

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab

WORN, COST, LEFT = policy.WORN_TAG, policy.COST_TAG, policy.LEFT_TAG
LAST, T = pd.Series({"period_end": "2014-12-31"}), pd.Timestamp("2015-06-30")


def figure(rows, last=LAST, t=T):
    """rows: (tag, year end, filed, value); one report a filing date"""
    out: dict = {}
    for tag, end, filed, val in rows:
        out.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(
            {"end": end, "filed": filed, "val": val, "form": "10-K", "accn": filed})
    got = policy.parse_worn({"facts": {"us-gaap": out}})
    return policy.worn_field(pd.DataFrame(got, columns=["period_end", "filed_on", "worn"]), last, t)["equipment_worn"]


def test_share_written_off_either_way_the_cost_is_stated():
    assert figure([(WORN, "2014-12-31", "2015-02-20", 60.0), (COST, "2014-12-31", "2015-02-20", 80.0)]) == pytest.approx(0.75)
    assert figure([(WORN, "2014-12-31", "2015-02-20", 60.0), (LEFT, "2014-12-31", "2015-02-20", 20.0)]) == pytest.approx(0.75)


def test_property_companies_state_the_same_thing_under_other_names():
    worn, cost, left = policy.WORN_WAYS[1]
    property_ = [(worn, "2014-12-31", "2015-02-20", 20.0), (cost, "2014-12-31", "2015-02-20", 80.0)]
    assert figure(property_) == pytest.approx(0.25)
    assert figure([property_[0], (left, "2014-12-31", "2015-02-20", 60.0)]) == pytest.approx(0.25)
    worn, cost, _ = policy.WORN_WAYS[2]
    assert figure([(worn, "2014-12-31", "2015-02-20", 20.0), (cost, "2014-12-31", "2015-02-20", 100.0)]) == pytest.approx(0.2)
    own = [(WORN, "2014-12-31", "2015-02-20", 60.0), (COST, "2014-12-31", "2015-02-20", 80.0)]
    assert figure(property_ + own) == pytest.approx(0.75)  # its own equipment comes first when a report has both
    assert np.isnan(figure([property_[0], own[1]]))  # never one name's share of another's cost


def test_point_in_time_nothing_filed_later_changes_the_figure():
    own = [(WORN, "2014-12-31", "2015-02-20", 60.0), (COST, "2014-12-31", "2015-02-20", 80.0)]
    later = [(WORN, "2014-12-31", "2016-02-20", 10.0), (COST, "2014-12-31", "2016-02-20", 80.0),
             (WORN, "2015-12-31", "2016-02-20", 20.0), (COST, "2015-12-31", "2016-02-20", 80.0)]
    assert figure(own + later) == figure(own)
    assert np.isnan(figure([(a, b, "2015-08-01", v) for a, b, _, v in own]))  # filed after the decision
    assert "equipment_worn" in lab.FIELDS and "equipment_worn" not in policy.FEATS


def test_blank_never_a_guess():
    assert np.isnan(figure([]))
    assert np.isnan(figure([(WORN, "2014-12-31", "2015-02-20", 60.0)]))  # cost not stated
    assert np.isnan(figure([(WORN, "2014-12-31", "2015-02-20", 90.0), (COST, "2014-12-31", "2015-02-20", 80.0)]))
    assert np.isnan(figure([(WORN, "2014-12-31", "2015-02-20", 60.0), (COST, "2014-12-31", "2015-03-20", 80.0)]))  # two reports


def test_the_check_ranks_each_company_against_its_own_industry_and_reads_no_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(2013, 6, 30), "industry": "Old" if c < 50 else "New", "sic3": "737", "fcf": 1.0,
             **{k: float(c) for k in lab.WORN_LIKE}, "equipment_worn": 0.9 - c / 1000 if c < 50 else c / 1000}
            for c in range(100)]
    plain, within = (lab.figure_check(pd.DataFrame(rows), {1}, "equipment_worn", lab.WORN_LIKE, w)[0] for w in (False, True))
    assert plain["top30_industries"] == {"Old": 30} and within["top30_industries"] == {"Old": 15, "New": 15}
    assert json.dumps(within)


def test_why_a_figure_is_blank_reads_tags_filed_by_the_decision_only():
    def facts(*tags, filed="2015-02-20"):
        return {"facts": {"us-gaap": {t: {"units": {"USD": [{"end": "2014-12-31", "filed": filed, "val": 1.0, "form": "10-K"}]}}
                                      for t in tags}}}
    end, other = pd.Timestamp("2014-12-31"), "RealEstateInvestmentPropertyAccumulatedDepreciation"
    assert lab.why_not_worn(facts(COST, LEFT), end, T) == ("one_side", [])
    assert lab.why_not_worn(facts(COST, other), end, T) == ("other_tag", [other])
    assert lab.why_not_worn(facts(WORN), end, T) == ("slip_or_no_cost", [])
    assert lab.why_not_worn(facts(COST, other, filed="2015-08-01"), end, T) == ("nothing", [])
