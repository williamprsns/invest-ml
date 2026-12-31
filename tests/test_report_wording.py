import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab
from invest_ml.sources import report_wording as rw
from invest_ml.sources import sec

T = pd.Timestamp("2015-06-30")


def page(rows):
    keys = ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


ROWS = [("10-K", "2016-02-20", "2015-12-31", "c", "c.htm"), ("10-K/A", "2015-05-01", "2014-12-31", "x", "x.htm"),
        ("10-K", "2015-02-20", "2014-12-31", "b", "b.htm"), ("10-Q", "2014-08-01", "2014-06-30", "q", "q.htm")]
OLDER = [("10-K", "2014-02-20", "2013-12-31", "a", "a.htm")]


def test_only_reports_public_at_the_decision_date_are_compared():
    reps = rw.reports([page(ROWS), page(OLDER)])
    now, old = rw.pair(reps, T)
    assert (now["accession"], old["accession"]) == ("b", "a")  # not the 2016 report, nor the amendment
    assert rw.pair(reps, pd.Timestamp("2015-02-19")) is None  # the 2014 report is not out, and 2013 has none before it
    assert rw.pair(rw.reports([page(ROWS)]), T) is None  # no year before: never a guess
    assert rw.pair(reps, pd.Timestamp("2018-06-30")) is None  # an old report says nothing about this year
    with pytest.raises(AssertionError, match="look-ahead"):
        late = pd.DataFrame([{"cik": 1, "as_of": T, "filed_on": "2015-07-01", "wording_same": 1.0, "report_words": 9}])
        rw.add_fields(pd.DataFrame([{"cik": 1, "as_of": T}]), late)
    assert "wording_same" not in policy.FEATS and "wording_same" in lab.FIELDS


def test_the_plan_reads_older_filing_pages_too_and_never_a_later_report(tmp_path):
    path = tmp_path / "s.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("CIK0000000007.json", json.dumps({"filings": {"recent": page(ROWS), "files": [{"name": "p1.json"}]}}))
        z.writestr("p1.json", json.dumps(page(OLDER)))
    want = pd.DataFrame({"cik": [7, 7, 8], "as_of": [T, pd.Timestamp("2014-06-30"), T]})
    [(cik, found)] = rw.plan(path, want)
    assert cik == 7 and [(t, a["accession"], b["accession"]) for t, (a, b) in found] == [(T, "b", "a")]


def test_wording_is_compared_and_a_missing_or_short_document_is_left_blank():
    base = " ".join(["we make boats and sell them"] * 1000)
    docs = {"a": base, "b": base, "c": base + " lawsuit regulator default" * 1500, "d": "see exhibit thirteen"}
    reps = {k: {"accession": k, "doc": f"{k}.htm", "filed_on": T} for k in "abcde"}
    seen = []

    def fetch(url):
        k = url.split("/")[-1][0]
        seen.append(k)
        if k not in docs:
            raise sec.DocumentGone(k)
        return docs[k]

    ts = [T + pd.DateOffset(years=i) for i in range(4)]
    out = rw.read_company(7, [(t, (reps[n], reps[o])) for t, n, o in zip(ts, "bcde", "abcd", strict=True)], fetch)
    assert seen == list("abcde")  # each document once
    assert out[0]["wording_same"] == pytest.approx(1) and out[1]["wording_same"] < 0.95
    assert np.isnan(out[2]["wording_same"]) and out[2]["note"] == "short"
    assert np.isnan(out[3]["wording_same"]) and out[3]["note"] == "gone"


def test_wording_check_counts_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "sic3": "737", "industry": "Technology", "report_words": 100.0 + c,
             "wording_same": np.nan if c == 0 and y == 2014 else 1 - c / 100, "roic": c, "loss_years_5": c,
             "net_debt_to_op": c, "sbc_to_rev": c, "rev_growth": c, "log_float": c} for y in (2013, 2014) for c in range(40)]
    a, b = lab.wording_check(pd.DataFrame(rows), {1, 25})  # no ret column at all
    assert a["with_figure"] == 40 and a["kept"] is None and b["with_figure"] == 39 and b["kept"] == 0.975
    assert a["like"]["roic"] == -1 and a["top30_lowest"] == 0.71


def test_the_hidden_data_block_of_newer_reports_is_not_read_as_wording():
    old = "<html><body><p>We make boats.</p></body></html>"
    new = ('<html><body><div style="display:none"><ix:header><ix:hidden>us-gaap:CommonStockMember</ix:hidden></ix:header></div>'
           '<p>We make <ix:nonNumeric name="x">boats</ix:nonNumeric>.</p></body></html>')
    assert "member" in sec.plain_text(new).lower()  # the fault
    assert rw.visible_text(new).split() == ["We", "make", "boats", "."] and rw.visible_text(old) == sec.plain_text(old)


def test_figures_survive_the_trip_through_a_log():
    d = pd.DataFrame([{"cik": c, "as_of": T, "accession": "a", "accession_before": "b", "filed_on": T, "wording_same": 0.5,
                       "report_words": c, "note": "ok"} for c in range(500)])
    parts = rw.packed(d, 100)
    assert len(parts) > 1 and rw.unpacked(parts).equals(d)
