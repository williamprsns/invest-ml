"""Replay stage (b): the as-of data layer sees nothing after D (docs/REPLAY.md section 8)."""

import dataclasses
from datetime import date

import pandas as pd
import pytest

from invest_ml.replay import asof
from invest_ml.sources import sec

D = pd.Timestamp("2015-06-30")


def _fund(cik, years, filed_month=3, bump_after=None):
    rows = []
    for y in years:
        filed = date(y + 1, filed_month, 1)
        rev = 100.0 * (1.1 ** (y - years[0]))
        rows.append({"cik": cik, "fiscal_year": y, "filed_on": filed, "revenue": rev, "operating_income": rev * 0.1,
                     "net_income": rev * 0.08, "cfo": rev * 0.12, "capex": rev * 0.02, "total_debt": 10.0,
                     "cash": 5.0, "equity": 50.0, "sbc": 1.0, "shares_diluted": 10.0})
    return rows


def test_planted_future_filing_is_ignored():
    """Section 8.1: a filing with filed_on > D never changes features at D."""
    base = pd.DataFrame(_fund(1, [2011, 2012, 2013, 2014]))
    planted = base.copy()
    future = dict(base.iloc[-1])
    future.update({"fiscal_year": 2015, "filed_on": date(2015, 7, 1), "revenue": 1e9, "net_income": -1e9})
    planted = pd.concat([planted, pd.DataFrame([future])], ignore_index=True)
    a = asof.features_at(D, base)
    b = asof.features_at(D, planted)
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[0, "fiscal_year"] == 2014


def test_embargo_and_sec_reveal_date():
    """Section 8.2: every example has as_of + 12 months <= D, and SEC labels only once revealed."""
    labels = pd.DataFrame({
        "cik": [1, 1, 2, 3, 3],
        "as_of": ["2014-03-31", "2014-09-30", "2014-03-31", "2014-03-31", "2014-06-30"],
        "severe_fall": [False, True, True, True, False],
        "label_source": ["price", "price", "sec_distress", "sec_distress", "sec_acquired"],
    })
    dl = pd.DataFrame({"cik": [2, 3], "delisted_on": ["2015-06-15", "2014-10-01"]})
    known = asof.known_examples(D, labels, dl)
    assert (pd.to_datetime(known["as_of"]) + pd.DateOffset(months=12) <= D).all()
    # cik 1 2014-09-30: window still open. cik 2: delisted 15 Jun 2015, revealed 15 Jul, after D.
    assert set(zip(known["cik"], known["as_of"].dt.strftime("%Y-%m-%d"), strict=True)) == {
        (1, "2014-03-31"), (3, "2014-03-31"), (3, "2014-06-30")}
    # a recorded revealing filing date wins over the 30-day fallback
    dl2 = dl.assign(revealed_on=["2015-06-20", None])
    assert 2 in set(asof.known_examples(D, labels, dl2)["cik"])
    # SEC labels with no delisting record are never treated as known
    assert set(asof.known_examples(D, labels, None)["label_source"]) == {"price"}


def test_a_label_from_two_yearly_reports_waits_for_the_second():
    labels = pd.DataFrame({"cik": [1, 2, 3], "as_of": "2013-06-30", "severe_fall": [True, False, True],
                           "label_source": "sec_float", "outcome_known_on": [D, D + pd.Timedelta(days=1), None]})
    assert asof.known_examples(D, labels)["cik"].tolist() == [1]  # no delisting record is needed, nor looked for
    assert asof.known_examples(D, labels.drop(columns="outcome_known_on")).empty


def test_prices_never_after_d():
    """Section 8.4: decisions at D use no price after month-end D."""
    prices = pd.DataFrame({"cik": [1, 1, 1], "month_end": ["2015-05-31", "2015-06-30", "2015-07-31"],
                           "close_adj": [10.0, 11.0, 99.0]})
    p = asof.prices_at(D, prices)
    assert p["close_adj"].tolist() == [11.0]
    series = pd.DataFrame({"series": ["DTB3", "DTB3", "SPY"], "value_date": ["2015-06-29", "2015-07-01", "2015-06-30"],
                           "value": [0.01, 5.0, 205.0]})
    assert asof.series_at(D, series, "DTB3") == 0.01
    assert asof.series_at(D, series, "SPY") == 205.0
    assert asof.series_at(pd.Timestamp("2015-01-31"), series, "SPY") is None


def test_universe_uses_nothing_after_d():
    """Section 8.5: later public float, later delistings and today's listing status never matter."""
    pf = pd.DataFrame({
        "cik": [1, 1, 2, 3, 4, 5],
        "float_date": ["2014-06-30", "2015-06-30", "2014-06-30", "2012-06-30", "2014-06-30", "2014-06-30"],
        "value_usd": [500e6, 10e6, 100e6, 900e6, 400e6, 400e6],
        "filed_on": ["2015-03-01", "2016-03-01", "2015-03-01", "2013-03-01", "2015-03-01", "2015-03-01"],
    })
    dl = pd.DataFrame({"cik": [4, 5], "delisted_on": ["2015-05-01", "2016-01-01"]})
    u = asof.universe_at(D, pf, dl)
    # 1: the 2016 cover (float 10m) is not yet public. 2: too small. 3: last 10-K over 15 months old.
    # 4: delisted before D. 5: delists after D, so still in the universe at D (no survivorship).
    assert u == [1, 5]


def test_planted_future_return_column_fails_the_leak_check():
    """Section 8.7: a leak test that cannot fail is no test."""
    feats = asof.features_at(D, pd.DataFrame(_fund(1, [2012, 2013, 2014])))
    asof.check_no_leak(feats, D)
    with pytest.raises(asof.LeakError):
        asof.check_no_leak(feats.assign(fwd_return_12m=0.5), D)
    with pytest.raises(asof.LeakError):
        asof.check_no_leak(feats.assign(filed_on=pd.Timestamp("2015-07-01")), D)


def test_model_at_d_is_last_quarter_end():
    """Section 8.3 (helper): the model deciding at D was trained at the last quarter-end on or before D."""
    assert asof.last_quarter_end("2015-06-30") == pd.Timestamp("2015-06-30")
    assert asof.last_quarter_end("2015-08-31") == pd.Timestamp("2015-06-30")
    assert asof.last_quarter_end("2015-01-31") == pd.Timestamp("2014-12-31")


def test_rules_are_frozen_and_match_the_design():
    """Section 8.9: one frozen rule block, and its values are the ones written in REPLAY.md."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        asof.RULES.floor_fraction = 0.9  # type: ignore[misc]
    r = asof.rules_dict()
    assert r["floor_fraction"] == 0.98 and r["interest_credit"] == 0.75
    assert r["universe_min_float_usd"] == 300e6 and r["max_positions"] == 10
    assert r["min_position_usd"] == 200.0 and r["cost_fraction"] == 0.002
    assert r["holdout_first_year"] == 2022 and r["horizon_months"] == 12


def test_public_float_keeps_first_reported_value():
    """A later amended cover never changes what was public earlier."""
    facts = {"cik": 7, "facts": {"dei": {"EntityPublicFloat": {"units": {"USD": [
        {"end": "2014-06-30", "val": 500e6, "filed": "2015-03-01", "form": "10-K"},
        {"end": "2014-06-30", "val": 900e6, "filed": "2015-09-01", "form": "10-K/A"},   # later amendment
        {"end": "2015-06-30", "val": 600e6, "filed": "2016-03-01", "form": "10-K"},
        {"end": "2015-06-30", "val": 1.0, "filed": "2015-08-01", "form": "10-Q"},      # not a cover page
        {"end": "2016-06-30", "val": 700e6, "filed": "2016-03-01", "form": "10-K"},    # filed before measured
    ]}}}}}
    rows = sec.parse_public_float(facts)
    assert [(r["float_date"], r["value_usd"], r["filed_on"]) for r in rows] == [
        (date(2014, 6, 30), 500e6, date(2015, 3, 1)), (date(2015, 6, 30), 600e6, date(2016, 3, 1))]
    assert sec.parse_public_float({"cik": 8, "facts": {}}) == []


def test_fred_monthly_takes_last_observation_and_skips_missing():
    from invest_ml.sources.prices import parse_fred_monthly

    csv = "observation_date,DTB3\n2015-05-28,0.01\n2015-05-29,.\n2015-06-29,0.02\n2015-06-30,0.03\n"
    m = parse_fred_monthly(csv, "DTB3")
    assert m["value"].tolist() == [0.01, 0.03]
    assert [str(d) for d in m["value_date"]] == ["2015-05-31", "2015-06-30"]
