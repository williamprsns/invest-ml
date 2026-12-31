import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab
from invest_ml.sources import form4

T = pd.Timestamp("2015-06-30")
PANEL = pd.DataFrame({"cik": [10, 20, 30, 40], "as_of": T, "log_float": 9.0}, index=[7, 3, 5, 9])


def rows(items):
    return pd.DataFrame([{"accession": a, "cik": c, "filed_on": pd.Timestamp(d), "owner": o, "trade": k, "code": s, "value": v}
                         for a, c, d, o, k, s, v in items])


TRADES = rows([("a1", 10, "2015-03-01", 1, "t1", "P", 1e6), ("a1", 10, "2015-03-01", 2, "t1", "P", 1e6),
               ("a2", 10, "2015-06-30", 3, "t2", "S", 5e5), ("a3", 20, "2015-01-05", 4, "t3", "P", np.nan),
               ("a4", 40, "2015-01-05", 5, "t4", "P", 9e12)])
FILINGS = pd.concat([TRADES, rows([("a5", 30, "2014-06-30", 6, "-", "-", 0)])])[["accession", "cik", "filed_on", "owner"]]


def test_figures_count_people_and_money_once_and_keep_silence_apart_from_zero():
    p = form4.add_fields(PANEL, FILINGS, TRADES)
    assert list(p.index) == [7, 3, 5, 9]
    p = p.set_index("cik")
    assert p.loc[10, "insider_buyers"] == 2 and p.loc[10, "insider_sellers"] == 1
    assert p.loc[10, "insider_bought"] == pytest.approx(1e6 / 1e9)  # one purchase that two people reported
    assert p.loc[20, "insider_buyers"] == 1 and np.isnan(p.loc[20, "insider_bought"])  # no price given
    assert p.loc[30, list(form4.FIELDS)].isna().all()  # last form filed 365 days before: silence, not zero
    assert np.isnan(p.loc[40, "insider_bought"])  # more than the whole company is a filing slip


def test_nothing_filed_after_the_decision_date_is_used():
    late = rows([("b1", 10, "2015-07-01", 8, "t8", "P", 5e6), ("b2", 30, "2015-07-01", 9, "t9", "P", 5e6)])
    f = pd.concat([FILINGS, late[FILINGS.columns]])
    a, b = form4.add_fields(PANEL, FILINGS, TRADES), form4.add_fields(PANEL, f, pd.concat([TRADES, late]))
    pd.testing.assert_frame_equal(a, b)
    after = form4.add_fields(PANEL.assign(as_of=pd.Timestamp("2015-07-01")), f, pd.concat([TRADES, late]))
    assert after.set_index("cik").loc[10, "insider_buyers"] == 3


def test_the_locked_years_are_never_fetched():
    assert form4.QUARTERS[0] == (2012, 3) and form4.QUARTERS[-1] == (2020, 2) and len(form4.QUARTERS) == 32
    assert lab.LAST_DECISION == pd.Timestamp("2020-06-30")


def test_parse_keeps_directors_original_forms_and_open_market_trades():
    files = {
        "SUBMISSION.tsv": "ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERCIK\nx1\t02-JAN-2015\t4\t0000000010\n"
                          "x2\t03-JAN-2015\t4/A\t0000000010\nx3\t05-JAN-2015\t4\t0000000011\nx4\t05-JAN-2015\t4\t0000000012\n",
        "REPORTINGOWNER.tsv": "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\nx1\t1\tDirector,Officer\n"
                              "x2\t2\tOfficer\nx3\t3\tTenPercentOwner\nx4\t4\tOfficer\n",
        "NONDERIV_TRANS.tsv": "ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n"
                              "x1\t1\tP\t100\t2.5\nx1\t2\tA\t50\t0\nx2\t3\tP\t10\t1\nx3\t4\tP\t10\t1\nx4\t5\tM\t10\t1\n"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    f, t = form4.parse_quarter(buf.getvalue())
    assert sorted(f["cik"]) == [10, 12]  # 12 filed a form but made no open-market trade: covered, with zero buyers
    assert t[["cik", "code", "value"]].values.tolist() == [[10, "P", 250.0]]


def test_coverage_counts_never_need_a_return():
    p = form4.add_fields(PANEL, FILINGS, TRADES)
    r = form4.coverage(p, {30})[0]
    assert r["covered"] == 0.75 and r["covered_left_market"] == 0 and r["covered_still_listed"] == 1
    assert r["buyers_1_or_more"] == 3 and r["buyers_2_or_more"] == 1 and r["bought_unknown"] == 2


def test_models_never_see_the_figures_and_old_strategies_dont_load_them():
    assert not set(form4.FIELDS) & set(policy.FEATS)
    old = {"formula": {"roic": 1}, "sleeves": [{"names": 30, "filters": [["fcf", ">", 0]]}]}
    assert not lab.uses(old, form4.FIELDS)
    assert lab.uses({"sleeves": [{"names": 30, "filters": [["insider_buyers", ">=", 2]]}]}, form4.FIELDS)
    assert lab.uses({**old, "formula": {"insider_bought": 1}}, form4.FIELDS)
