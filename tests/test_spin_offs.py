import json

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab
from invest_ml.sources import spin_offs

T = pd.Timestamp("2015-06-30")
INDEX = """Description:           Master Index of EDGAR Dissemination Feed by Form Type
Form Type   Company Name                                                  CIK         Date Filed  File Name
---------------------------------------------------------------------------------------------------------------
10-12B           SPLIT CO 2 INC                                         10          2013-09-30  edgar/data/10/0001-13-1.txt
10-12B/A         SPLIT CO 2 INC                                         10          2013-11-30  edgar/data/10/0001-13-2.txt
10-12G           SHELL CO                                               11          2013-11-30  edgar/data/11/0001-13-2.txt
10-K             OLD CO                                                 12          2013-02-28  edgar/data/12/0001-13-3.txt
8-K              OLD CO                                                 12          2013-02-28  edgar/data/12/0001-13-4.txt
"""


def filings(items):
    return pd.DataFrame([(c, f, pd.Timestamp(d)) for c, f, d in items], columns=spin_offs.COLUMNS)


def years(items, t=T, cik=10):
    p = pd.DataFrame({"cik": [cik], "as_of": [t]}, index=[7])
    out = spin_offs.add_fields(p, filings(items))
    assert list(out.index) == [7]
    return out["years_since_spin_off"].iloc[0]


def test_only_first_registrations_and_regular_reports_are_read_from_the_list():
    d = spin_offs.parse_index(INDEX)
    assert d[["cik", "form"]].to_numpy().tolist() == [[10, "10-12B"], [12, "10-K"]]
    assert d["filed_on"].tolist() == [pd.Timestamp("2013-09-30"), pd.Timestamp("2013-02-28")]


def test_a_company_that_reported_before_it_registered_was_not_split_off():
    assert years([(10, "10-12B", "2013-06-30"), (10, "10-Q", "2013-11-01")]) == pytest.approx(2, abs=0.01)
    assert np.isnan(years([(10, "10-K", "2012-03-01"), (10, "10-12B", "2013-06-30")]))
    assert np.isnan(years([(10, "10-K", "2014-03-01")]))
    assert np.isnan(years([(99, "10-12B", "2014-03-01")]))


def test_a_withdrawn_registration_gives_way_to_the_one_that_led_to_a_listing_and_old_ones_drop_out():
    twice = [(10, "10-12B", "2011-06-30"), (10, "10-12B", "2014-06-30"), (10, "10-Q", "2014-11-01"), (10, "10-12B", "2015-01-31")]
    assert years(twice) == pytest.approx(1, abs=0.01)
    assert np.isnan(years([(10, "10-12B", "2011-06-01"), (10, "10-Q", "2011-11-01")]))


def test_point_in_time_nothing_filed_after_the_decision_date_is_used():
    before = [(10, "10-12B", "2013-06-30"), (10, "10-Q", "2013-11-01")]
    assert years([*before, (10, "10-12B", "2015-07-01")]) == years(before)
    assert np.isnan(years([(10, "10-12B", "2015-07-01")]))
    assert years([(10, "10-12B", "2015-07-01")], pd.Timestamp("2016-06-30")) == pytest.approx(1, abs=0.01)
    assert spin_offs.QUARTERS[-1] == (2020, 2) and lab.LAST_DECISION == pd.Timestamp("2020-06-30")
    assert "years_since_spin_off" in lab.FIELDS and "years_since_spin_off" not in policy.FEATS


def test_the_check_gives_names_and_counts_and_no_return():
    p = pd.DataFrame({"cik": [1551152, 5, 6], "as_of": T, "fcf": [1.0, 1.0, -1.0], "industry": "Health",
                      "years_since_spin_off": [1.0, 2.0, np.nan]})
    got = json.loads(json.dumps(spin_offs.check(p, {5}, {5: "Five"}, pd.Series([False, True, False]))))
    y = got["years"][0]
    assert y["spin_offs"] == y["with_spare_cash"] == 2 and y["top30_no_result"] == 1 and "ret" not in y
    assert got["known_in_lab"] == 1 and got["known_missed"] == [] and [5, "Five", 2015, 2015] in got["names"]
    missed = spin_offs.check(p.assign(years_since_spin_off=np.nan), set(), {}, pd.Series([False] * 3))
    assert missed["known_missed"] == [["AbbVie", 2015]]
