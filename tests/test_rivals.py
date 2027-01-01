import json

import numpy as np
import pandas as pd
import pytest
from test_strategy_lab import panel

from invest_ml import policy
from invest_ml import strategy_lab as lab

A, B = pd.Timestamp("2015-06-30"), pd.Timestamp("2016-06-30")


def rows(growth, as_of=A, sic="7372", first=0):
    return pd.DataFrame({"cik": range(first, first + len(growth)), "as_of": as_of, "sic": sic, "capital_growth": growth})


def test_a_company_is_measured_by_its_rivals_never_by_itself():
    d = lab.add_rivals(rows([9.0, 0.1, 0.2, 0.3, 0.4, 0.5]))
    assert d["rivals_capital_growth"].iloc[0] == pytest.approx(0.3)
    again = lab.add_rivals(rows([-9.0, 0.1, 0.2, 0.3, 0.4, 0.5]))
    assert again["rivals_capital_growth"].iloc[0] == d["rivals_capital_growth"].iloc[0]


def test_too_few_rivals_or_no_code_is_blank_and_codes_are_read_to_three_digits():
    assert lab.add_rivals(rows([0.1] * 5))["rivals_capital_growth"].isna().all()  # four rivals each
    assert lab.add_rivals(rows([0.1] * 5 + [np.nan]))["rivals_capital_growth"].notna().tolist() == [False] * 5 + [True]
    d = lab.add_rivals(pd.concat([rows([0.1] * 3, sic="7371"), rows([0.5] * 3, sic="7372", first=3)], ignore_index=True))
    assert d["rivals_capital_growth"].notna().all()
    for blank in ("", None):
        assert lab.add_rivals(rows([0.1] * 8, sic=blank))["rivals_capital_growth"].isna().all()
    d = lab.add_rivals(rows([0.1] * 8, sic="100"))  # a code with its leading zero dropped
    assert d["rivals_capital_growth"].notna().all()


def test_point_in_time_later_years_and_outcomes_change_nothing():
    now, later = rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), rows([5.0] * 6, as_of=B)
    alone = lab.add_rivals(now)["rivals_capital_growth"]
    both = lab.add_rivals(pd.concat([now, later], ignore_index=True))["rivals_capital_growth"]
    assert both.iloc[:6].tolist() == alone.tolist()
    with_ret = lab.add_rivals(now.assign(ret=9.0))["rivals_capital_growth"]
    assert with_ret.tolist() == alone.tolist()
    assert "rivals_capital_growth" in lab.FIELDS and "rivals_capital_growth" not in policy.FEATS


def test_the_check_reads_no_return():
    p = panel().drop(columns=["ret", "div_ret", "kind"])
    p = p.assign(sic="7372", sic3="737", industry="Technology", capital_growth=p["cik"] / 100)
    for c in ("rev_growth", "earnings_yield", "sbc_to_rev", "gross_to_capital", "log_float", "roic"):
        p[c] = p.get(c, p["cik"] % 7)
    got = lab.rivals_check(lab.add_rivals(p), {1})
    assert len(got) == 8 and got[0]["kept"] is None and got[1]["kept"] == 1.0 and "ret" not in json.loads(json.dumps(got[0]))
