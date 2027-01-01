import json
import zipfile

import pandas as pd
import pytest
from test_strategy_lab import SPEC, TB, panel

from invest_ml import strategy_lab as lab
from invest_ml.sources import bankruptcy

T = pd.Timestamp("2020-06-30")


def events(*rows, cik=1):
    return pd.DataFrame([(cik, pd.Timestamp(d), frozenset(i.split())) for d, i in rows], columns=bankruptcy.COLUMNS)


def test_old_shares_are_cancelled_only_by_a_bankruptcy_and_a_later_loss_of_the_company_in_the_year():
    came_back = events(("2020-07-31", "1.03 2.04"), ("2021-02-09", "1.01 3.02 3.03 5.01"))
    assert bankruptcy.cancelled_on(came_back, T) == pd.Timestamp("2021-02-09")
    assert bankruptcy.cancelled_on(came_back, T - pd.DateOffset(years=1)) is None  # had not happened by June 2020
    assert bankruptcy.cancelled_on(came_back, T + pd.DateOffset(years=1)) is None  # the new shares start clean
    already = events(("2020-05-15", "1.03"), ("2020-09-18", "3.02 3.03 5.01"))
    assert bankruptcy.cancelled_on(already, T) == pd.Timestamp("2020-09-18")
    for other in (events(("2020-07-31", "1.03")),  # in court, shares still trading
                  events(("2020-09-18", "3.02 3.03 5.01")),  # a takeover, no bankruptcy
                  events(("2020-07-31", "1.03"), ("2020-09-18", "3.02 3.03")),  # the owners kept control (Garrett)
                  events(("2020-12-01", "1.03"), ("2020-09-18", "3.02 3.03 5.01")),  # the change came first
                  events(("2018-01-31", "1.03"), ("2020-09-18", "3.02 3.03 5.01"))):  # an old bankruptcy
        assert bankruptcy.cancelled_on(other, T) is None


def test_accounts_that_start_afresh_show_it_too_but_only_after_a_bankruptcy():
    def facts(**tags):
        return {"facts": {"us-gaap": {t: {"units": {"USD": [{"end": d, "filed": f, "val": 1}]}} for t, (d, f) in tags.items()}}}

    books = bankruptcy.new_books(facts(PostconfirmationStockholdersEquity=("2020-09-01", "2020-11-05"),
                                       FreshStartAdjustmentIncreaseDecreaseAssets=("2020-09-01", "2021-02-24")))
    assert books == [(pd.Timestamp("2020-09-01"), pd.Timestamp("2020-11-05"))]
    day, court = bankruptcy.new_books_known(books, T), events(("2020-04-01", "1.03"))
    assert bankruptcy.cancelled_on(court, T, day) == pd.Timestamp("2020-11-05")  # Whiting: its 8-K left item 3.03 out
    assert pd.isna(bankruptcy.new_books_known(books, T - pd.DateOffset(years=1)))
    assert pd.isna(bankruptcy.new_books_known(books, T + pd.DateOffset(years=1)))
    assert bankruptcy.cancelled_on(events(("2020-09-18", "3.03")), T, day) is None
    other = facts(PostconfirmationLiabilities=("2020-12-31", "2021-02-01"), ReorganizationValue=("2020-12-31", "2021-02-01"),
                  PostconfirmationLiabilitiesSubjectToCompromise=("2020-12-31", "2021-02-01"))
    assert bankruptcy.new_books(other) == []  # an arm in court (Dynegy), or still in court (GNC)


def test_only_the_outcome_changes_and_never_for_a_company_that_left():
    p = panel()
    a, b = p[p["as_of"] == T]["cik"].iloc[:2]
    p.loc[(p["cik"] == b) & (p["as_of"] == T), ["ret", "kind"]] = [0.0, "acquired"]
    e = pd.concat([events(("2020-07-31", "1.03"), ("2021-02-09", "3.02 3.03 5.01"), cik=c) for c in (a, b)])
    got = bankruptcy.put_right(p, e)
    hit = (p["cik"] == a) & (p["as_of"] == T)
    assert got.loc[hit, "ret"].tolist() == [-1.0] and got.loc[hit, "kind"].tolist() == ["distress"]
    assert got.loc[hit, "known_on"].tolist() == [pd.Timestamp("2021-02-09")]
    pd.testing.assert_frame_equal(got[~hit], p[~hit])
    same = [c for c in p.columns if c not in ("ret", "known_on", "kind")]
    pd.testing.assert_frame_equal(got[same], p[same])
    for x, y in zip(lab.replay(SPEC, p, TB, 6)["book"], lab.replay(SPEC, got, TB, 6)["book"], strict=True):
        assert list(x["held"]["cik"]) == list(y["held"]["cik"])  # a formula picks the same companies


def test_older_pages_are_read_and_corrections_are_not(tmp_path):
    f = tmp_path / "submissions.zip"
    page = {"form": ["8-K", "8-K/A", "10-K"], "filingDate": ["2016-05-16", "2016-05-20", "2016-03-30"],
            "items": ["1.03,9.01", "1.03", ""]}
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("CIK0000000001.json", json.dumps({"filings": {
            "recent": {"form": ["8-K", "8-K"], "filingDate": ["2016-10-04", "2026-01-02"], "items": ["3.02,3.03,5.01", "2.02"]},
            "files": [{"name": "CIK0000000001-submissions-001.json"}]}}))
        z.writestr("CIK0000000001-submissions-001.json", json.dumps(page))
    got = bankruptcy.read_bulk(f, [1, 2])
    assert got["filed"].astype(str).tolist() == ["2016-05-16", "2016-10-04"]
    assert bankruptcy.cancelled_on(got, pd.Timestamp("2016-06-30")) == pd.Timestamp("2016-10-04")


def test_the_check_never_sees_a_return():
    p = panel()
    c = int(p["cik"].iloc[0])
    e = events(("2020-07-31", "1.03"), ("2021-02-09", "3.02 3.03 5.01"), cik=c)
    got = lab.bankruptcy_check(p.drop(columns=["ret", "div_ret"]).assign(new_books_known=pd.NaT), e, {c: "A"})
    assert [r[:4] for r in got["cancelled"]] == [[2020, c, "A", "2021-02-09"]]
    assert "ret" not in json.dumps(got) and got["not_cancelled"] == [] and pytest.approx(0) == got["left_market"]
