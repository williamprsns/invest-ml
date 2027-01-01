import json

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab
from invest_ml.sources import outside_investors as oi

T = pd.Timestamp("2015-06-30")
INDEX = """Form Type   Company Name                                                  CIK         Date Filed  File Name
SC 13D           TARGET 5 INC                                           10          2015-03-02  edgar/data/10/0001-15-1.txt
SC 13D           FUND LP                                                90          2015-03-02  edgar/data/90/0001-15-1.txt
SC 13D/A         TARGET 5 INC                                           10          2015-04-02  edgar/data/10/0001-15-2.txt
SC 13G           TARGET 5 INC                                           10          2015-04-02  edgar/data/10/0001-15-3.txt
"""
HEADER = """<SEC-HEADER>
SUBJECT COMPANY:
	COMPANY DATA:
		COMPANY CONFORMED NAME:			TARGET 5 INC
		CENTRAL INDEX KEY:			0000000010
FILED BY:
	COMPANY DATA:
		COMPANY CONFORMED NAME:			FUND LP
		CENTRAL INDEX KEY:			0000000090
"""


def listed(items):
    return pd.DataFrame([(c, pd.Timestamp(d), "p", a) for c, d, a in items], columns=oi.COLUMNS)


def stake(cik, d, a="s", filer=90):
    return pd.DataFrame([(cik, pd.Timestamp(d), a, filer, "FUND LP")],
                        columns=["cik", "filed_on", "accession", "filer", "filer_name"])


def days(stakes, t=T):
    p = pd.DataFrame({"cik": [10], "as_of": [t]}, index=[7])
    out = oi.add_fields(p, stakes)
    assert list(out.index) == [7]
    return out["days_since_outside_stake"].iloc[0]


def test_only_original_active_stakes_are_read_and_the_two_sides_are_told_apart():
    d = oi.parse_index(INDEX)
    assert d["cik"].tolist() == [10, 90] and set(d["accession"]) == {"0001-15-1"}
    assert oi.parse_header(HEADER) == (10, [(90, "FUND LP")])
    assert oi.parse_header("nothing here") == (None, [])


def test_a_filer_counts_only_with_a_habit_and_later_filings_never_make_one():
    before = [(90, f"2014-0{m}-01", f"a{m}") for m in range(1, 5)]
    s = stake(10, "2015-03-02")
    assert len(oi.by_habit(s, listed(before))) == 1
    assert oi.by_habit(s, listed(before[:3])).empty
    late = [(90, "2015-03-02", "s"), (90, "2015-03-03", "b1"), (90, "2016-01-01", "b2"), (90, "2011-01-01", "old")]
    assert oi.by_habit(s, listed(before[:3] + late)).empty
    assert oi.by_habit(s, listed([before[0]] * 5)).empty  # one filing listed five times is one filing


def test_point_in_time_nothing_filed_after_the_decision_date_is_used():
    s = stake(10, "2015-03-02")
    assert days(s) == 120
    assert days(pd.concat([s, stake(10, "2015-07-01")])) == 120
    for other in (stake(10, "2015-07-01"), stake(10, "2014-06-01"), stake(11, "2015-03-02")):
        assert np.isnan(days(other))
    assert oi.QUARTERS[0] == (2009, 3) and oi.QUARTERS[-1] == (2020, 2) and lab.LAST_DECISION == pd.Timestamp("2020-06-30")
    assert "days_since_outside_stake" in lab.FIELDS and "days_since_outside_stake" not in policy.FEATS


def test_the_check_gives_names_and_counts_and_no_return():
    p = pd.DataFrame({"cik": [10, 5, 6], "as_of": T, "fcf": [1.0, 1.0, -1.0], "industry": "Health", "log_float": [1.0, 2, 3],
                      "roic": [1.0, 2, 3], "days_since_outside_stake": [120.0, 30.0, np.nan]})
    names = {10: "Zoetis Inc", 5: "Five"}
    s = pd.concat([stake(10, "2015-03-02"), stake(5, "2015-05-31")])
    got = json.loads(json.dumps(oi.check(p, s, {5}, names, pd.Series([False, True, False]))))
    y = got["years"][0]
    assert y["with_stake"] == y["with_spare_cash"] == 2 and y["top30_no_result"] == 1 and "ret" not in y
    assert got["known_in_lab"] == ["ZOETIS"] and got["known_missed"] == [] and [2015, "Five", "FUND LP"] in got["sample"]
    with pytest.raises(KeyError):
        oi.check(p.drop(columns="fcf"), s, set(), names, pd.Series([False] * 3))
