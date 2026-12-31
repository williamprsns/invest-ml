from datetime import UTC, date

import numpy as np
import pandas as pd

from invest_ml import labels, model, policy
from invest_ml.features import attention, fundamentals, text
from invest_ml.sources import gdelt, sec


def _pt(start, end, val, filed, form="10-K"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "fy": 2023, "fp": "FY"}


def test_sec_parse_keeps_first_filed_value_and_skips_quarters():
    facts = {"cik": 123, "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            _pt("2022-01-01", "2022-12-31", 100.0, "2023-02-20"),
            _pt("2022-01-01", "2022-12-31", 95.0, "2024-02-20"),     # later restatement: ignored
            _pt("2023-01-01", "2023-12-31", 120.0, "2024-02-20"),
            _pt("2023-10-01", "2023-12-31", 30.0, "2024-02-20"),      # quarter inside a 10-K: ignored
            _pt("2023-01-01", "2023-12-31", 999.0, "2023-11-01", form="10-Q"),
        ]}},
        "NetIncomeLoss": {"units": {"USD": [_pt("2023-01-01", "2023-12-31", 12.0, "2024-02-21")]}},
        "StockholdersEquity": {"units": {"USD": [{"end": "2023-12-31", "val": 50.0, "filed": "2024-02-20", "form": "10-K"}]}},
    }}}
    rows = {r["fiscal_year"]: r for r in sec.parse_annual_fundamentals(facts)}
    assert rows[2022]["revenue"] == 100.0
    assert rows[2023]["revenue"] == 120.0
    assert rows[2023]["equity"] == 50.0
    assert rows[2023]["filed_on"] == date(2024, 2, 21)  # usable only once every field was public


def test_revenue_concept_priority_handles_asc606_switch():
    facts = {"cik": 1, "facts": {"us-gaap": {
        "SalesRevenueNet": {"units": {"USD": [_pt("2016-01-01", "2016-12-31", 80.0, "2017-02-01")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            _pt("2019-01-01", "2019-12-31", 90.0, "2020-02-01")]}},
    }}}
    rows = {r["fiscal_year"]: r["revenue"] for r in sec.parse_annual_fundamentals(facts)}
    assert rows == {2016: 80.0, 2019: 90.0}


def _late_facts():
    """2016 accounts filed in Feb 2017; the next reports restate sales under the 2018 tag and add a debt figure."""
    usd = lambda *p: {"units": {"USD": list(p)}}  # noqa: E731
    return {"cik": 1, "facts": {"us-gaap": {
        "SalesRevenueNet": usd(_pt("2016-01-01", "2016-12-31", 80.0, "2017-02-20")),
        "RevenueFromContractWithCustomerExcludingAssessedTax": usd(_pt("2016-01-01", "2016-12-31", 77.0, "2019-02-20")),
        "NetIncomeLoss": usd(_pt("2016-01-01", "2016-12-31", 8.0, "2017-02-20")),
        "LongTermDebt": usd({"end": "2016-12-31", "val": 30.0, "filed": "2018-02-20", "form": "10-K"}),
        "StockholdersEquity": usd({"end": "2016-12-31", "val": 50.0, "filed": "2017-04-15", "form": "10-K/A"}),
    }}}


def test_a_later_report_neither_delays_nor_rewrites_a_years_accounts():
    r = sec.parse_annual_fundamentals(_late_facts())[0]
    assert (r["revenue"], r["equity"], r["total_debt"]) == (80.0, 50.0, None)
    assert r["filed_on"] == date(2017, 4, 15)  # never before every figure kept was public
    old = sec.parse_annual_fundamentals(_late_facts(), window=None)[0]
    assert (old["revenue"], old["total_debt"], old["filed_on"]) == (77.0, 30.0, date(2019, 2, 20))


def test_operating_cash_falls_back_to_the_continuing_business_tag():
    f = _late_facts()
    pts = {"units": {"USD": [_pt("2016-01-01", "2016-12-31", 11.0, "2017-02-20")]}}
    late = {"units": {"USD": [_pt("2016-01-01", "2016-12-31", 12.0, "2018-02-20")]}}
    f["facts"]["us-gaap"] |= {"NetCashProvidedByUsedInOperatingActivitiesContinuingOperations": pts,
                              "NetCashProvidedByUsedInOperatingActivities": late}
    assert sec.parse_annual_fundamentals(f)[0]["cfo"] == 11.0


def test_audit_counts_figures_that_went_blank_or_changed():
    old, new = sec.parse_annual_fundamentals(_late_facts(), window=None), sec.parse_annual_fundamentals(_late_facts())
    got = {r["field"]: (r["blank_old"], r["blank_new"], r["changed"]) for r in policy.compare_rows(old, new)}
    assert got["total_debt"] == (False, True, False) and got["revenue"] == (False, False, True)
    assert got["net_income"] == (False, False, False)


def test_no_figure_is_used_before_it_was_filed():
    """Point in time: cut the SEC file at any date and the rows dated by then are exactly the same."""
    def cut(facts, t):
        g = {k: {"units": {"USD": [p for p in v["units"]["USD"] if p["filed"] <= t]}}
             for k, v in facts["facts"]["us-gaap"].items()}
        return {"cik": 1, "facts": {"us-gaap": g}}
    full = sec.parse_annual_fundamentals(_late_facts())
    for t in ("2017-04-15", "2017-12-31", "2018-02-20", "2019-02-20"):
        assert sec.parse_annual_fundamentals(cut(_late_facts(), t)) == [r for r in full if str(r["filed_on"]) <= t]


def test_gdelt_weekly_aggregation():
    raw = {"timeline": [{"data": [
        {"date": "20240101T000000Z", "value": 10, "norm": 1000},
        {"date": "20240103T000000Z", "value": 5, "norm": 1000},
        {"date": "20240108T000000Z", "value": 7, "norm": 700},
    ]}]}
    tone = {"timeline": [{"data": [{"date": "20240102T000000Z", "value": -2.0}]}]}
    rows = gdelt.parse_timeline(raw, tone)
    assert rows[0]["week_start"] == date(2024, 1, 1)
    assert rows[0]["article_count"] == 15
    assert abs(rows[0]["share_of_news"] - 0.0075) < 1e-9
    assert rows[0]["tone"] == -2.0
    assert rows[1]["article_count"] == 7


def test_price_labels_drawdown_and_no_future_leak():
    months = pd.date_range("2020-01-31", periods=30, freq="ME")
    px = np.r_[np.full(12, 100.0), np.linspace(100, 60, 6), np.full(12, 60.0)]
    prices = pd.DataFrame({"month_end": months, "close_adj": px})
    out = labels.price_labels(prices, [months[0], months[11], months[29]])
    assert bool(out.iloc[1]["severe_fall"]) is True        # falls 40% in the following year
    assert months[29] not in set(out["as_of"])             # no future data: no label


def test_distress_delisting_counts_as_severe_fall():
    months = pd.date_range("2020-01-31", periods=6, freq="ME")
    prices = pd.DataFrame({"month_end": months, "close_adj": [10, 10, 10, 9.5, 9.5, 9.5]})
    out = labels.price_labels(prices, [months[2]], delisted_on=months[5] + pd.Timedelta(days=10),
                              distress_delisting=True)
    assert bool(out.iloc[0]["severe_fall"]) is True


def test_fundamental_features_point_in_time():
    fund = pd.DataFrame({
        "fiscal_year": [2020, 2021, 2022], "filed_on": ["2021-03-01", "2022-03-01", "2023-03-01"],
        "revenue": [100, 130, 140], "operating_income": [10, 15, 10], "net_income": [8, 11, -2],
        "cfo": [12, 14, 9], "capex": [2, 3, 3], "total_debt": [20, 20, 30], "cash": [5, 6, 4],
        "equity": [50, 60, 55], "sbc": [1, 1, 2], "shares_diluted": [10, 10, 11],
    })
    feats = fundamentals.annual_features(fund)
    row = fundamentals.as_of(feats, pd.Timestamp("2022-12-31"))
    assert row["fiscal_year"] == 2021                       # 2022 accounts not yet filed
    assert abs(row["rev_growth"] - 0.30) < 1e-9
    assert fundamentals.as_of(feats, pd.Timestamp("2021-01-01")) is None


def test_attention_heat_detects_spike():
    weeks = pd.date_range("2022-01-03", periods=80, freq="W-MON")
    share = np.r_[np.random.default_rng(0).normal(1.0, 0.1, 72), np.full(8, 2.0)]
    df = pd.DataFrame({"week_start": weeks, "share_of_news": share, "tone": -1.0, "article_count": 1})
    h = attention.heat(df, weeks[-1] + pd.Timedelta(days=7))
    assert h["heat_z"] > 5


def test_text_similarity_and_risk_section():
    a = "Item 1A. Risk Factors competition may hurt us. Item 1B. Unresolved"
    b = "Item 1A. Risk Factors generative AI may replace our tutoring services entirely. Item 1B. Unresolved"
    sig = text.filing_signals(b, a, {"ai_substitution": ["generative ai"]})
    assert sig["sim_prev_risk"] < 0.6
    assert sig["theme_mentions"]["ai_substitution"] > 0
    assert text.cosine(a, a) > 0.999


def test_walk_forward_embargo_and_acceptance():
    rng = np.random.default_rng(1)
    n = 6000
    as_of = pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2024-12-31", freq="QE"), n))
    signal = rng.normal(size=n)
    df = pd.DataFrame({
        "cik": rng.integers(1, 800, n), "as_of": as_of,
        "op_margin": rng.normal(size=n), "rev_growth": rng.normal(size=n),
        "net_debt_to_op": rng.normal(size=n), "share_growth": rng.normal(size=n),
        "press_ai_substitution": signal,
    })
    # outcome depends non-linearly on the theme signal, which the baseline can't see
    df["severe_fall"] = (rng.random(n) < 1 / (1 + np.exp(-(2.5 * np.abs(signal) - 3)))).astype(int)
    feats = ["op_margin", "rev_growth", "net_debt_to_op", "share_growth", "press_ai_substitution"]
    res = model.walk_forward(df, feats, first_test_year=2012, last_test_year=2024)
    assert res.by_year, "expected test years"
    for y in res.by_year:
        assert y["train_rows"] < n
    assert res.accepted
    assert next(iter(res.feature_importance)) == "press_ai_substitution"


def test_walk_forward_rejects_noise():
    rng = np.random.default_rng(2)
    n = 5000
    df = pd.DataFrame({
        "cik": rng.integers(1, 500, n),
        "as_of": pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2020-12-31", freq="QE"), n)),
        **{f: rng.normal(size=n) for f in ["op_margin", "rev_growth", "net_debt_to_op", "share_growth", "noise"]},
    })
    df["severe_fall"] = (rng.random(n) < 0.15).astype(int)
    res = model.walk_forward(df, ["op_margin", "rev_growth", "net_debt_to_op", "share_growth", "noise"])
    assert not res.accepted


def test_gdelt_backs_off_then_gives_up(monkeypatch):
    calls = []

    class R:
        status_code = 429
        text = "Please limit requests to one every 5 seconds"

    monkeypatch.setattr(gdelt.time, "sleep", lambda s: calls.append(s))
    monkeypatch.setattr(gdelt.requests, "get", lambda *a, **k: R())
    from datetime import datetime

    import pytest
    with pytest.raises(gdelt.GdeltUnavailable):
        gdelt._fetch("q", "timelinevolraw", datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC))
    assert calls[0] == gdelt.PACE_SECONDS and calls[1:] == list(gdelt.BACKOFF_SECONDS)


def _holdout_panel(seed: int, holdout_signal: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 9000
    as_of = pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2024-12-31", freq="QE"), n))
    signal = rng.normal(size=n)
    df = pd.DataFrame({
        "cik": rng.integers(1, 900, n), "as_of": as_of,
        **{f: rng.normal(size=n) for f in model.BASELINE_FEATURES},
        "press_ai_substitution": signal,
    })
    p = 1 / (1 + np.exp(-(2.5 * np.abs(signal) - 3)))
    if not holdout_signal:  # the theme stops mattering from 2022: the signal is pure noise there
        p = np.where(as_of.year >= 2022, 0.2, p)
    df["severe_fall"] = (rng.random(n) < p).astype(int)
    return df


def test_locked_holdout_is_scored_separately():
    from invest_ml import config
    df = _holdout_panel(4, holdout_signal=True)
    feats = [*model.BASELINE_FEATURES, "press_ai_substitution"]
    res = model.walk_forward(df, feats, first_test_year=2012, last_test_year=2024)
    assert max(res.development["years"]) <= config.DEV_LAST_TEST_YEAR
    assert min(res.holdout["years"]) >= config.HOLDOUT_FIRST_YEAR
    assert res.development["n"] + res.holdout["n"] == res.pooled["n"]
    assert res.accepted and all(res.acceptance.values())
    assert "holdout" in res.summary() and "development" in res.summary()


def test_holdout_failure_blocks_acceptance():
    """A model that only works on development years is not accepted (stricter rule, 11 Dec 2026)."""
    df = _holdout_panel(5, holdout_signal=False)
    feats = [*model.BASELINE_FEATURES, "press_ai_substitution"]
    res = model.walk_forward(df, feats, first_test_year=2012, last_test_year=2024)
    assert res.acceptance["development"]
    assert not res.acceptance["holdout_ci_above_zero"]
    assert not res.accepted


def test_no_holdout_years_means_not_accepted():
    df = _holdout_panel(6, holdout_signal=True)
    df = df[df["as_of"].dt.year <= 2021]
    feats = [*model.BASELINE_FEATURES, "press_ai_substitution"]
    res = model.walk_forward(df, feats, first_test_year=2012)
    assert res.acceptance["development"]
    assert not res.accepted


def test_feature_importance_never_uses_holdout_years():
    from invest_ml import config
    seen = []
    orig = model.permutation_importance

    def spy(est, X, y, **kw):
        seen.append(X.index)
        return orig(est, X, y, **kw)
    df = _holdout_panel(7, holdout_signal=True)
    feats = [*model.BASELINE_FEATURES, "press_ai_substitution"]
    model.permutation_importance = spy
    try:
        model.walk_forward(df, feats, first_test_year=2012, last_test_year=2024)
    finally:
        model.permutation_importance = orig
    assert seen and all(df.loc[idx, "as_of"].dt.year.max() <= config.DEV_LAST_TEST_YEAR for idx in seen)


def test_growth_from_zero_is_missing_not_infinite():
    fund = pd.DataFrame({
        "fiscal_year": [2019, 2020, 2021, 2022], "filed_on": ["2020-03-01", "2021-03-01", "2022-03-01", "2023-03-01"],
        "revenue": [0.0, 50.0, 100.0, -20.0], "operating_income": [1.0, 2.0, 3.0, 4.0],
        "net_income": [1.0, 1.0, 1.0, 1.0], "cfo": [1.0] * 4, "capex": [0.0] * 4, "total_debt": [0.0] * 4,
        "cash": [0.0] * 4, "equity": [10.0] * 4, "sbc": [0.0] * 4, "shares_diluted": [0.0, 10.0, 11.0, 11.0]})
    out = fundamentals.annual_features(fund)
    num = out.drop(columns=["filed_on"]).to_numpy(dtype=float)
    assert not np.isinf(num).any()
    assert np.isnan(out["rev_growth"].iloc[1]) and out["rev_growth"].iloc[2] == 1.0
    assert np.isnan(out["share_growth"].iloc[1]) and abs(out["share_growth"].iloc[2] - 0.1) < 1e-12


def test_calibration_fitted_on_development_only_and_reported():
    rng = np.random.default_rng(11)
    n = 6000
    as_of = pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2024-12-31", freq="QE"), n))
    signal = rng.normal(size=n)
    df = pd.DataFrame({
        "cik": rng.integers(1, 800, n), "as_of": as_of,
        "op_margin": rng.normal(size=n), "rev_growth": rng.normal(size=n),
        "net_debt_to_op": rng.normal(size=n), "share_growth": rng.normal(size=n),
        "press_ai_substitution": signal,
    })
    df["severe_fall"] = (rng.random(n) < 1 / (1 + np.exp(-(2.0 * signal - 2.5)))).astype(int)
    feats = ["op_margin", "rev_growth", "net_debt_to_op", "share_growth", "press_ai_substitution"]
    res = model.walk_forward(df, feats, first_test_year=2012, last_test_year=2024)
    cal = res.calibration
    assert cal["fitted_on"] == "development test years"
    dev, hold = cal["blocks"]["development"], cal["blocks"]["holdout"]
    assert len(dev["deciles"]) == 10 and sum(d["n"] for d in dev["deciles"]) == dev["n"]
    # balanced class weights inflate raw probabilities; the map pulls them to the observed rate
    assert dev["mean_raw"] > dev["observed_rate"] + 0.1
    assert abs(hold["mean_calibrated"] - hold["observed_rate"]) < 0.05
    assert hold["brier_calibrated"] < hold["brier_raw"]


def test_calibration_never_sees_holdout():
    pool = pd.DataFrame({"year": [2015] * 200 + [2023] * 200,
                         "y": [0, 1] * 100 + [1] * 200,
                         "pm": list(np.linspace(0, 1, 200)) * 2})
    iso, _ = model.fit_calibration(pool)
    iso2, _ = model.fit_calibration(pool.assign(y=[0, 1] * 100 + [0] * 200))
    grid = np.linspace(0, 1, 50)
    assert np.allclose(iso.predict(grid), iso2.predict(grid))  # holdout labels change nothing
