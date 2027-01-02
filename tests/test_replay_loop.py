"""Replay stage (c): the loop sees nothing after D (docs/REPLAY.md section 8, tests 1-9)."""

import dataclasses
import inspect
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from invest_ml.replay import asof, loop

RULES = dataclasses.replace(asof.RULES, warmup_min_examples=100, warmup_min_positives=10, review_first_year=2012)
CUT = pd.Timestamp("2011-12-31")
END = "2013-12-31"


def quick_model():
    return HistGradientBoostingClassifier(max_iter=15, max_depth=3, class_weight="balanced", random_state=0)


def _make_inputs(seed: int = 0) -> loop.ReplayInputs:
    rng = np.random.default_rng(seed)
    fund, pf, px, dl = [], [], [], []
    months = pd.date_range("2005-12-31", "2015-12-31", freq="ME")
    for cik in range(1, 61):
        weak = cik % 4 == 0
        rev = 100.0
        for y in range(2005, 2015):
            rev *= (0.85 if weak else 1.08) + rng.normal(0, 0.05)
            fund.append({"cik": cik, "fiscal_year": y, "filed_on": date(y + 1, 3, 1), "revenue": rev,
                         "operating_income": rev * (0.02 if weak else 0.12) + rng.normal(0, 2),
                         "net_income": rev * 0.05, "cfo": rev * 0.1, "capex": rev * 0.03,
                         "total_debt": rev * (1.5 if weak else 0.3), "cash": 10.0, "equity": 50.0, "sbc": 1.0,
                         "shares_diluted": 10.0 * (1.1 if weak else 1.0) ** (y - 2005)})
            pf.append({"cik": cik, "float_date": date(y, 6, 30), "value_usd": 1e9, "filed_on": date(y + 1, 3, 1)})
        p = 20.0
        for m in months:
            p *= np.exp(rng.normal(-0.01 if weak else 0.008, 0.08))
            px.append({"cik": cik, "month_end": m, "close_adj": p})
    dl.append({"cik": 4, "delisted_on": date(2012, 5, 15), "distress": True})
    dl.append({"cik": 7, "delisted_on": date(2013, 2, 10), "distress": False})
    fund, pf, px, dl = pd.DataFrame(fund), pd.DataFrame(pf), pd.DataFrame(px), pd.DataFrame(dl)
    rows = []
    for q in pd.date_range("2007-03-31", "2014-12-31", freq="QE"):
        f = asof.features_at(q, fund)
        rows.append(f)
    panel = pd.concat(rows, ignore_index=True)
    weak = panel["cik"] % 4 == 0
    panel["severe_fall"] = (rng.random(len(panel)) < np.where(weak, 0.6, 0.1)).astype(float)
    panel["label_source"] = "price"
    feats = [c for c in panel.columns if c not in ("cik", "as_of", "fiscal_year", "severe_fall", "label_source")
             and panel[c].dtype.kind in "fi"]
    market = pd.DataFrame({"series": "DTB3", "value_date": months, "value": 1.0})
    return loop.ReplayInputs(fund, pf, dl, panel, px, market, feats)


@pytest.fixture(scope="module")
def inputs():
    return _make_inputs()


def _run(inp, end=END, **kw):
    return loop.run(inp, "2010-01-31", end, rules=kw.pop("rules", RULES), model_factory=quick_model, **kw)


@pytest.fixture(scope="module")
def full(inputs):
    return _run(inputs)


def _upto(res, d):
    dec = res.decisions[res.decisions["decided_on"] <= d].drop(
        columns=[c for c in ("outcome_known_on", "return_12m", "severe_fall", "misleading_feature")
                 if c in res.decisions], errors="ignore").reset_index(drop=True)
    mon = res.monthly[res.monthly["month_end"] <= d].reset_index(drop=True)
    return dec, mon


def test_loop_runs_and_keeps_its_rules(full):
    mon, dec = full.monthly, full.decisions
    assert len(mon) == 48 and mon["warm_up"].iloc[0]
    assert not mon["warm_up"].iloc[-1], "warm-up should end once enough outcomes are known"
    assert (mon["floor_usd"].diff().dropna() >= -1e-9).all(), "the floor never moves down"
    assert dec[dec["action"] == "buy"]["decided_on"].dt.month.isin([3, 6, 9, 12]).all()
    per_month = full.positions.groupby("month_end")["cik"].count()
    assert per_month.max() <= RULES.max_positions
    warm = set(mon.loc[mon["warm_up"], "month_end"])
    assert not dec[(dec["action"] == "buy") & dec["decided_on"].isin(warm)].shape[0]
    assert (dec[dec["action"] == "buy"]["decided_on"].value_counts() <= RULES.max_trades_each_way_per_quarter).all()


def test_1_planted_future_filing_never_reaches_a_decision(inputs, full):
    """8.1: a filing with filed_on > D changes nothing decided at or before D."""
    fund = inputs.fund.copy()
    planted = fund[fund["fiscal_year"] == 2011].copy()
    planted["fiscal_year"] = 2012
    planted["filed_on"] = date(2012, 1, 15)
    planted["revenue"] = 1e9
    planted["operating_income"] = -1e9
    alt = dataclasses.replace(inputs, fund=pd.concat([fund, planted], ignore_index=True))
    a = _run(alt, end=CUT.strftime("%Y-%m-%d"))
    pd.testing.assert_frame_equal(_upto(a, CUT)[0], _upto(full, CUT)[0])
    pd.testing.assert_frame_equal(_upto(a, CUT)[1], _upto(full, CUT)[1])


def test_2_training_pool_is_embargoed_and_sec_labels_revealed(inputs):
    """8.2: every training example at D has as_of + 12m <= D; SEC labels only once revealed."""
    panel = inputs.panel.copy()
    panel.loc[panel["cik"] == 4, "label_source"] = "sec_distress"
    dl = pd.DataFrame([{"cik": 4, "delisted_on": date(2011, 3, 1), "distress": True,
                        "revealed_on": date(2011, 11, 1)}])
    for d in [pd.Timestamp("2010-09-30"), pd.Timestamp("2011-09-30"), pd.Timestamp("2011-12-31")]:
        pool = loop.training_pool(d, panel, None, dl, RULES)
        assert (pd.to_datetime(pool["as_of"]) + pd.DateOffset(months=12) <= d).all()
        sec = pool[pool["label_source"].str.startswith("sec")]
        assert sec.empty or d >= pd.Timestamp("2011-11-01")
    j = pd.DataFrame([{"cik": 99, "as_of": pd.Timestamp("2011-06-30"), "outcome_known_on": pd.Timestamp("2012-06-30"),
                       "severe_fall": 1.0, "model_trained_on": pd.Timestamp("2011-06-30")}])
    assert 99 not in set(loop.training_pool(pd.Timestamp("2012-03-31"), panel, j, dl, RULES)["cik"])
    assert 99 in set(loop.training_pool(pd.Timestamp("2012-06-30"), panel, j, dl, RULES)["cik"])


def test_2_journal_never_uses_a_label_known_only_later(inputs, full):
    """A sec_float label is filed long after its year ends, so the journal must not fill an outcome in from one."""
    d0 = full.decisions.loc[full.decisions["action"] == "buy", "decided_on"].min()
    late = [{**inputs.panel.iloc[0].to_dict(), "cik": c, "as_of": d0, "severe_fall": True, "label_source": "sec_float",
             "outcome_known_on": pd.Timestamp("2030-01-01")} for c in inputs.panel["cik"].unique()]
    others = inputs.panel[pd.to_datetime(inputs.panel["as_of"]) != d0]
    never = _run(dataclasses.replace(inputs, panel=others))
    planted = _run(dataclasses.replace(inputs, panel=pd.concat([others, pd.DataFrame(late)], ignore_index=True)))
    pd.testing.assert_frame_equal(planted.decisions, never.decisions)


def test_3_model_used_at_d_is_last_quarter_ends(full):
    """8.3: the model deciding at D was trained at the last quarter-end on or before D."""
    dec = full.decisions.dropna(subset=["predicted_risk"])
    assert len(dec)
    expected = dec["decided_on"].map(asof.last_quarter_end)
    assert (pd.to_datetime(dec["model_trained_on"]) == expected).all()


def test_4_no_price_after_d_reaches_a_decision(inputs, full):
    """8.4: prices after D, including the D-to-next-month return, never change what was decided at D."""
    px = inputs.prices.copy()
    later = pd.to_datetime(px["month_end"]) > CUT
    px.loc[later, "close_adj"] *= np.where(px.loc[later, "cik"] % 2 == 0, 10.0, 0.01)
    a = _run(dataclasses.replace(inputs, prices=px), end=CUT.strftime("%Y-%m-%d"))
    pd.testing.assert_frame_equal(_upto(a, CUT)[0], _upto(full, CUT)[0])
    pd.testing.assert_frame_equal(_upto(a, CUT)[1], _upto(full, CUT)[1])
    # and a full run with the altered future still agrees up to the cut
    b = _run(dataclasses.replace(inputs, prices=px))
    pd.testing.assert_frame_equal(_upto(b, CUT)[0], _upto(full, CUT)[0])


def test_5_universe_uses_nothing_set_after_d(inputs, full):
    """8.5: later public float, later delistings and today's listing status never reach D."""
    pf = inputs.public_float.copy()
    later = pd.DataFrame([{"cik": c, "float_date": date(2011, 12, 31), "value_usd": 1.0, "filed_on": date(2012, 2, 1)}
                          for c in range(1, 61)])
    dl = pd.concat([inputs.delistings, pd.DataFrame([{"cik": c, "delisted_on": date(2012, 1, 20), "distress": True}
                                                     for c in range(10, 30)])], ignore_index=True)
    fund = inputs.fund.assign(is_active=False)
    alt = dataclasses.replace(inputs, public_float=pd.concat([pf, later], ignore_index=True), delistings=dl, fund=fund)
    a = _run(alt, end=CUT.strftime("%Y-%m-%d"))
    pd.testing.assert_frame_equal(_upto(a, CUT)[0], _upto(full, CUT)[0])
    assert asof.universe_at(CUT, alt.public_float, dl, RULES) == asof.universe_at(CUT, pf, inputs.delistings, RULES)


def test_6_feature_review_uses_only_outcomes_known_by_year_end(full):
    """8.6: a review on 31 Dec Y uses only outcomes known by then; later outcomes change nothing."""
    assert not full.reviews.empty and (pd.to_datetime(full.reviews["review_on"]).dt.month == 12).all()
    d = pd.Timestamp("2012-12-31")
    rows = full.decisions.dropna(subset=["predicted_risk"])
    assert rows["outcome_known_on"].notna().any()
    feats = full.summary["features_final"]

    class Fixed:
        features = feats

        def predict_proba(self, X):
            v = 1 / (1 + np.exp(-np.nan_to_num(X[feats[0]].to_numpy(dtype=float))))
            return np.c_[1 - v, v]

    fixed = loop._Fitted(d, feats, Fixed(), None, [], pd.Series(dtype=float), 0, 0)
    rng = np.random.default_rng(1)
    jr = pd.DataFrame({f: rng.normal(size=80) for f in feats})
    jr["cik"] = np.arange(80)
    jr["as_of"] = pd.Timestamp("2011-06-30")
    jr["model_trained_on"] = d
    jr["severe_fall"] = (jr[feats[0]] > 0).astype(float)
    jr["outcome_known_on"] = pd.Timestamp("2012-06-30")
    future = jr.copy()
    future["outcome_known_on"] = pd.Timestamp("2013-03-31")
    future["severe_fall"] = 1 - future["severe_fall"]
    future["cik"] += 1000

    def review(frame):
        return loop.feature_review(d, frame, {d: fixed}, list(feats), {}, {}, pd.DataFrame(), RULES, quick_model)

    base = review(jr)
    assert base == review(pd.concat([jr, future], ignore_index=True))
    assert review(future) == []


def test_7_planted_leak_column_fails(inputs):
    """8.7: the future 12-month return as a feature, or in a decision input, fails loudly."""
    panel = inputs.panel.copy()
    panel["fwd_return_12m"] = 0.1
    with pytest.raises(asof.LeakError):
        _run(dataclasses.replace(inputs, panel=panel, features=[*inputs.features, "fwd_return_12m"]))
    with pytest.raises(asof.LeakError):
        asof.check_no_leak(pd.DataFrame({"cik": [1], "fwd_return_12m": [0.2]}), CUT)
    with pytest.raises(asof.LeakError):
        asof.check_no_leak(pd.DataFrame({"cik": [1], "month_end": [CUT + pd.offsets.MonthEnd(1)]}), CUT)


def test_8_same_inputs_same_journal(inputs, full):
    """8.8: deterministic."""
    again = _run(inputs)
    pd.testing.assert_frame_equal(again.decisions, full.decisions)
    pd.testing.assert_frame_equal(again.monthly, full.monthly)
    r1 = _run(inputs, end="2011-06-30", ranker="random", seed=3)
    r2 = _run(inputs, end="2011-06-30", ranker="random", seed=3)
    pd.testing.assert_frame_equal(r1.decisions, r2.decisions)


def test_9_rules_live_in_one_frozen_block():
    """8.9: rule constants come only from the frozen block; nothing reads replay results to set them."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        asof.RULES.max_positions = 20
    with pytest.raises(TypeError):
        loop.run(_make_inputs(), rules=asof.rules_dict())
    src = inspect.getsource(loop).lower()
    assert "select" not in src and "execute(" not in src and "replay_decisions" not in src
    assert "rules.max_positions" in src and "rules.floor_fraction" in src


def test_journal_learns_from_mistakes(full):
    """REPLAY.md 4.2: a held company that fell severely names the feature that misled the model."""
    dec = full.decisions
    known = dec[dec["outcome_known_on"].notna()] if "outcome_known_on" in dec else dec.iloc[0:0]
    assert len(known)
    bad = known[(known["severe_fall"] == True) & known["action"].isin(["buy", "hold"])]  # noqa: E712
    for _, r in bad.iterrows():
        assert r["misleading_feature"] == min(r["contributions"], key=r["contributions"].get)
