import io
import zipfile
from datetime import date

import pandas as pd

from invest_ml import labels
from invest_ml.sources import prices as px
from invest_ml.sources import sec_delistings as sd


def _sub(cik, filings, name="Acme Widgets Inc"):
    keys = ["form", "filingDate", "items", "accessionNumber"]
    recent = {k: [] for k in keys}
    for form, filed, items in filings:
        recent["form"].append(form)
        recent["filingDate"].append(filed)
        recent["items"].append(items)
        recent["accessionNumber"].append(f"0000-{len(recent['form'])}")
    return {"cik": str(cik), "name": name, "tickers": [], "exchanges": [], "formerNames": [],
            "filings": {"recent": recent}}


def test_bankruptcy_beats_takeover():
    sub = _sub(1, [("10-K", "2019-03-01", ""), ("8-K", "2019-11-01", "1.03,9.01"),
                   ("8-K", "2020-02-01", "2.01,5.01"), ("25-NSE", "2020-02-10", "")])
    r = sd.classify(sub)
    assert r["reason"] == "bankruptcy" and r["distress"] is True
    assert r["delisted_on"] == date(2020, 2, 10)


def test_takeover_is_not_distress():
    sub = _sub(2, [("10-K", "2019-03-01", ""), ("DEFM14A", "2019-10-01", ""),
                   ("8-K", "2019-12-01", "2.01,3.01,5.01"), ("25-NSE", "2019-12-02", ""), ("15-12B", "2019-12-12", "")])
    r = sd.classify(sub)
    assert r["reason"] == "acquired" and r["distress"] is False


def test_exchange_removal_and_voluntary_and_still_listed():
    removed = _sub(3, [("10-Q", "2021-05-01", ""), ("8-K", "2021-06-01", "3.01"), ("25-NSE", "2021-09-01", "")])
    assert sd.classify(removed)["reason"] == "exchange_removal"
    dark = _sub(4, [("10-K", "2016-03-01", ""), ("15-12G", "2016-08-01", "")])
    r = sd.classify(dark)
    assert r["reason"] == "voluntary" and r["distress"] is None
    moved = _sub(5, [("10-K", "2016-03-01", ""), ("25", "2016-08-01", ""), ("10-Q", "2017-05-01", "")])
    assert sd.classify(moved) is None                    # kept reporting: changed exchange, not gone
    assert sd.classify(removed, active_ciks={3}) is None  # listed today


def test_a_deal_with_the_wrong_item_typed_is_a_takeover_not_a_bankruptcy():
    base = [("10-K", "2017-03-01", "")]
    left = ("25-NSE", "2017-09-19", "")
    clubcorp = _sub(6, [*base, ("DEFM14A", "2017-08-10", ""), ("8-K", "2017-09-18", "1.01,1.02,1.03"), left,
                        ("15-12B", "2017-09-29", "")])
    assert sd.classify(clubcorp)["reason"] == "acquired" and sd.classify(clubcorp)["distress"] is False
    vista = _sub(7, [*base, ("8-K", "2017-09-18", "1.03,2.01,3.01,5.01"), ("25-NSE", "2017-09-18", "")])
    assert sd.classify(vista)["reason"] == "acquired"
    no_buyer = _sub(8, [*base, ("8-K", "2017-09-18", "1.03,2.01"), ("25-NSE", "2017-09-18", "")])
    # sold in bankruptcy: went to court first, however long ago, or its shares left weeks after the notice
    end, buyer = ("8-K", "2017-09-18", "1.03,2.01,5.01"), ("DEFM14A", "2017-05-01", "")
    prepack = _sub(9, [*base, buyer, ("8-K", "2017-08-15", "1.03,2.04"), end, left])
    long_case = _sub(10, [("8-K", "2015-01-05", "1.03"), *base, end, left])
    weeks = _sub(11, [*base, buyer, end, ("25-NSE", "2017-10-10", "")])
    for sub in (no_buyer, prepack, long_case, weeks):
        assert sd.classify(sub)["reason"] == "bankruptcy" and sd.classify(sub)["distress"] is True


def test_merger_papers_count_only_if_the_deal_was_still_alive():
    def reason(extra=(), closed="2017-09-29"):
        dereg = [("15-12B", closed, "")] if closed else []
        return sd.classify(_sub(13, [("10-K", "2017-03-01", ""), ("DEFM14A", "2017-06-01", ""), *extra,
                                     ("8-K", "2017-09-18", "1.03"), ("25-NSE", "2017-09-19", ""), *dereg]))["reason"]
    assert reason() == "acquired"
    assert reason(closed=None) == "bankruptcy" and reason(closed="2017-11-15") == "bankruptcy"  # never closed, or too late
    assert reason([("8-K", "2017-07-10", "1.02,9.01")]) == "bankruptcy"  # called off (Majestic Capital 2011)
    assert reason([("8-K", "2017-07-10", "1.01,1.02,2.03")]) == "acquired"  # a loan replaced, not the deal ended
    assert reason([("8-K", "2017-05-10", "1.02")]) == "acquired"  # before the merger papers


def test_shares_swapped_in_a_deal_are_not_an_exchange_removal():
    def reason(items, filed, left="2016-12-01"):
        return sd.classify(_sub(12, [("10-K", "2016-03-01", ""), ("8-K", filed, items), ("25-NSE", left, "")]))["reason"]
    assert reason("1.01,2.01,3.01,3.03", "2016-12-01") == "acquired"
    assert reason("2.01,3.01,5.02", "2016-12-02") == "acquired"          # the deal closed as the shares left
    assert reason("2.01,2.05,3.01", "2016-11-25") == "exchange_removal"  # selling assets before being thrown off
    assert reason("3.01,3.03", "2016-10-20") == "exchange_removal"       # weeks before: a reverse split, say
    assert reason("3.01,9.01", "2016-12-01") == "exchange_removal"


def test_only_the_reason_changes_and_only_for_the_same_delisting():
    import json
    buf = io.BytesIO()
    deal = _sub(6, [("10-K", "2016-03-01", ""), ("8-K", "2016-12-01", "2.01,3.01,3.03"), ("25-NSE", "2016-12-01", "")])
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("CIK0000000006.json", json.dumps(deal))
    assert [r["cik"] for r in sd.takeovers_counted_as_failures(buf, {6: date(2016, 12, 1), 7: date(2016, 1, 1)})] == [6]
    assert sd.takeovers_counted_as_failures(buf, {6: date(2016, 11, 1)}) == []


def test_relabel_touches_only_the_named_companies():
    from invest_ml import dataset
    c = ["cik", "as_of", "severe_fall", "max_drawdown_12m", "label_source"]
    old = pd.DataFrame([[1, 1, True, None, "sec_distress"], [2, 1, True, None, "sec_distress"]], columns=c)
    out = dataset.relabel(old, pd.DataFrame([[1, 1, False, None, "sec_acquired"]], columns=c)).sort_values("cik")
    assert out["label_source"].tolist() == ["sec_acquired", "sec_distress"] and out["severe_fall"].tolist() == [False, True]


def test_bulk_zip_prefilter():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        import json
        z.writestr("CIK0000000003.json", json.dumps(_sub(3, [("10-Q", "2021-05-01", ""), ("25-NSE", "2021-09-01", "")])))
        z.writestr("CIK0000000009.json", json.dumps(_sub(9, [("10-K", "2021-05-01", "")])))
        z.writestr("CIK0000000003-submissions-001.json", "{}")
    rows = list(sd.iter_bulk(buf.getvalue(), set()))
    assert [r["cik"] for r in rows] == [3]


def test_name_matching_rejects_recycled_ticker():
    delisted = pd.DataFrame({
        "cik": [10, 11], "name": ["Acme Widgets Inc", "Bolt Robotics Corp"], "aliases": [None, ["Old Bolt Co"]],
        "ticker": [None, None], "delisted_on": [date(2015, 6, 30), date(2015, 7, 15)]})
    hit = px.match_ended_series("BOLT", "Bolt Robotics Corp (BOLT) Prices, Dividends, Splits", date(2015, 7, 10), delisted)
    assert hit["cik"] == 11
    assert px.match_ended_series("ZZZ", "Zeta Foods Inc (ZZZ) Prices", date(2015, 7, 10), delisted) is None
    assert px.match_ended_series("BOLT", "Bolt Robotics Corp", date(2012, 1, 1), delisted) is None  # dates too far


def test_wiki_monthly_month_end():
    csv = "ticker,date,adj_close\nAAA,2015-01-02,10\nAAA,2015-01-30,11\nAAA,2015-02-27,9\nBBB,2015-01-30,5\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("WIKI_PRICES.csv", csv)
    out = px.wiki_monthly(buf.getvalue())
    assert list(out["AAA"]["close_adj"]) == [11.0, 9.0]
    assert out["BBB"]["month_end"].iloc[0] == date(2015, 1, 31)


def test_combined_labels_sources():
    months = pd.date_range("2019-01-31", periods=14, freq="ME")
    pr = pd.DataFrame({"month_end": months, "close_adj": [10] * 6 + [9.5] * 8})
    q = [pd.Timestamp("2019-03-31"), pd.Timestamp("2019-12-31")]
    # bankruptcy in window -> severe fall even though prices barely moved
    out = labels.combined_labels(pr, q, delisted_on=pd.Timestamp("2020-03-15"), distress=True)
    assert out.set_index("as_of").loc[q[0], "source"] == "sec_distress"
    assert bool(out.set_index("as_of").loc[q[0], "severe_fall"])
    # takeover with no prices -> not a severe fall, labelled from the SEC
    out = labels.combined_labels(None, q, delisted_on=pd.Timestamp("2020-03-15"), distress=False)
    assert set(out["source"]) == {"sec_acquired"} and not out["severe_fall"].any()
    # unclear exit with no prices -> no label at all
    out = labels.combined_labels(None, q, delisted_on=pd.Timestamp("2020-03-15"), distress=None)
    assert out.empty


def test_db_adapt_arrays_vs_json():
    from invest_ml import db
    assert db._adapt(["A Corp", "B Corp"]) == ["A Corp", "B Corp"]          # text[] column
    assert db._adapt([{"form": "25"}]) == '[{"form": "25"}]'               # jsonb column
    assert db._adapt({"ai": 1.0}) == '{"ai": 1.0}'


def test_redact_keys_in_errors():
    from invest_ml import db
    msg = "404 for url: https://data.nasdaq.com/api/v3/x?api_key=abc123XYZ&y=1 and ?token=zzz"
    out = db.redact(msg)
    assert "abc123XYZ" not in out and "zzz" not in out and "api_key=REDACTED" in out


def test_wikipedia_weekly_sum():
    from invest_ml.sources import wikipedia as wp
    items = [{"timestamp": "2024010100", "views": 5}, {"timestamp": "2024010300", "views": 7},
             {"timestamp": "2024010800", "views": 1}]
    out = wp.parse_items(items)
    assert out[date(2024, 1, 1)] == 12 and out[date(2024, 1, 8)] == 1


def test_feature_selection_ignores_test_years():
    from invest_ml import dataset
    panel = pd.DataFrame({
        "cik": [1, 2, 3, 4], "as_of": pd.to_datetime(["2010-03-31", "2010-06-30", "2015-03-31", "2015-06-30"]),
        "old_feature": [1.0, 2.0, None, None], "future_only": [None, None, 3.0, 4.0]})
    cols = dataset.feature_columns(panel, before=pd.Timestamp("2012-01-01"))
    assert "old_feature" in cols and "future_only" not in cols


def test_no_training_row_overlaps_test_outcomes():
    """Every training example's 12-month outcome must have ended before its test year starts."""
    import numpy as np

    from invest_ml import config, model
    rng = np.random.default_rng(3)
    n = 4000
    df = pd.DataFrame({
        "cik": rng.integers(1, 400, n),
        "as_of": pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2020-12-31", freq="QE"), n)),
        **{f: rng.normal(size=n) for f in ["op_margin", "rev_growth", "net_debt_to_op", "share_growth"]},
        "label_source": rng.choice(["price", "sec_distress"], n)})
    df["severe_fall"] = (rng.random(n) < 0.2).astype(int)
    seen = []
    orig = model.make_model

    def spy():
        m = orig()
        fit = m.fit

        def fit_spy(X, y):
            seen.append(X.index)
            return fit(X, y)
        m.fit = fit_spy
        return m
    model.make_model = spy
    try:
        res = model.walk_forward(df, ["op_margin", "rev_growth", "net_debt_to_op", "share_growth"])
    finally:
        model.make_model = orig
    for idx, yr in zip(seen, [y["year"] for y in res.by_year], strict=True):
        latest_outcome_end = df.loc[idx, "as_of"].max() + pd.DateOffset(months=config.HORIZON_MONTHS)
        assert latest_outcome_end <= pd.Timestamp(year=yr, month=1, day=1)
    assert set(res.pooled["by_label_source"]) == {"price", "sec_distress"}


def test_missing_names_never_match_and_never_crash():
    # Tiingo meta can return "name": null and pandas gives NaN aliases; both crashed prices_tiingo.
    assert px.name_tokens(None) == set()
    assert px.name_tokens(float("nan")) == set()
    assert px.name_score(None, "Acme Widgets Inc") == 0.0
    assert px.name_score("Acme Widgets Inc", float("nan")) == 0.0
    delisted = pd.DataFrame([{"cik": 7, "name": None, "aliases": [float("nan")], "ticker": None,
                              "delisted_on": date(2020, 1, 15)}])
    assert px.match_ended_series("acme", "Acme Widgets Inc", date(2020, 1, 31), delisted) is None


def test_gone_filing_is_skipped_but_other_errors_raise(monkeypatch):
    import pytest
    import requests

    from invest_ml.sources import sec

    class R:
        def __init__(self, code):
            self.status_code, self.text = code, "<p>hi</p>"

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

    monkeypatch.setenv("SEC_USER_AGENT", "test agent test@example.com")
    for code, exc in [(404, sec.DocumentGone), (410, sec.DocumentGone), (403, requests.HTTPError)]:
        monkeypatch.setattr(sec.requests, "get", lambda *a, _c=code, **k: R(_c))
        monkeypatch.setattr(sec, "_MIN_INTERVAL", 0)
        with pytest.raises(exc):
            sec.fetch_document_text("https://www.sec.gov/x")
    monkeypatch.setattr(sec.requests, "get", lambda *a, **k: R(200))
    assert sec.fetch_document_text("https://www.sec.gov/x") == "hi"


def test_tiingo_candidates_skip_missing_tickers():
    """Regression (13 Dec 2026 overnight): a blank ticker in Tiingo's list reached .lower() as NaN."""
    from datetime import date

    import pandas as pd

    from invest_ml.sources.prices import tiingo_candidates

    supported = pd.DataFrame({
        "ticker": ["ABC", None, float("nan"), "XYZ", "OLD", "LATE"],
        "endDate": [date(2020, 3, 1), date(2020, 3, 2), date(2020, 3, 3), date(2020, 2, 20), None,
                    date(2021, 1, 1)],
    })
    cands = tiingo_candidates(supported, date(2020, 3, 1), "xyz")
    assert cands == ["xyz", "ABC"]
    assert tiingo_candidates(supported, date(2020, 3, 1), float("nan")) == ["ABC", "XYZ"]
    assert tiingo_candidates(supported, date(2020, 3, 1), None) == ["ABC", "XYZ"]


def test_tiingo_candidates_nearest_us_tickers_first():
    """Regression (11-14 Dec 2026): 202 Tiingo symbols were spent alphabetically on unrelated
    tickers (AAGEF, 1125:HK, 900956, ABEOW...) and not one price was stored."""
    from datetime import date

    import pandas as pd

    from invest_ml.sources.prices import tiingo_candidates

    d = date(2020, 3, 1)
    supported = pd.DataFrame({
        "ticker": ["AAGEF", "1125:HK", "900956", "ABEOW", "ZZZ", "ACETQ", "MMM", "BBB"],
        "endDate": [d, d, d, d, date(2020, 3, 2), date(2020, 3, 5), date(2020, 2, 1), date(2020, 4, 25)],
    })
    cands = tiingo_candidates(supported, d, None)
    assert cands[:2] == ["ZZZ", "ACETQ"]  # nearest end dates, bankruptcy suffix Q kept in front
    assert "1125:HK" not in cands and "900956" not in cands
    assert cands == ["ZZZ", "ACETQ", "MMM", "BBB", "AAGEF", "ABEOW"]
    assert tiingo_candidates(supported, d, "bbb")[0] == "bbb"


def test_tiingo_candidates_fit_company_name():
    """Regression (15 Dec 2026 overnight): delisted companies have no ticker in SEC data, so each
    company's two tries went to symbols that merely ended near the same date (ATAOD, BOXD-WS, BFFI...)
    and 50 more symbols stored no price. Only symbols whose letters fit the name are tried now."""
    from datetime import date

    import pandas as pd

    from invest_ml.sources.prices import ticker_fits_name, tiingo_candidates

    d = date(2019, 10, 28)
    supported = pd.DataFrame({
        "ticker": ["ATAOD", "BFFI", "MDSO", "MDSO-WS", "GCI", "MRDY"],
        "endDate": [d, d, date(2019, 10, 30), d, date(2019, 10, 29), date(2019, 11, 20)],
    })
    cands = tiingo_candidates(supported, d, None, names=["Medidata Solutions, Inc."])
    assert cands == ["MDSO", "MDSO-WS"]  # share-class suffix last; unrelated symbols never tried
    assert ticker_fits_name("INAPQ", ["Internap Corp"])  # bankruptcy Q ignored
    assert ticker_fits_name("AKUMQ", ["AKUMIN INC."])
    assert ticker_fits_name("BOXD-WS", ["Boxed, Inc."])
    assert not ticker_fits_name("BFFI", ["Boxed, Inc."])
    assert not ticker_fits_name("ATAOD", ["Medidata Solutions, Inc."])
    assert ticker_fits_name("GCI", ["The GCI Liberty Group"])  # leading 'The' dropped
    assert not ticker_fits_name("123", ["Anything"])
    # no names: unchanged behaviour; own ticker always kept even if it does not fit the name
    assert tiingo_candidates(supported, d, None)[:2] == ["ATAOD", "BFFI"]
    assert tiingo_candidates(supported, d, "bffi", names=["Medidata Solutions"])[0] == "bffi"
    assert tiingo_candidates(supported, d, None, names=["Zeta Corp"]) == []


def test_sec_server_errors_are_retried_then_left_for_next_run(monkeypatch):
    """Regression (18 Dec 2026 overnight): one 502 from sec.gov failed the whole filings job."""
    import pytest
    import requests

    from invest_ml.sources import sec

    class R:
        def __init__(self, code):
            self.status_code, self.text = code, "<p>hi</p>"

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

    monkeypatch.setenv("SEC_USER_AGENT", "test agent test@example.com")
    monkeypatch.setattr(sec, "_MIN_INTERVAL", 0)
    monkeypatch.setattr(sec.time, "sleep", lambda s: None)
    codes = iter([502, 503, 200])
    monkeypatch.setattr(sec.requests, "get", lambda *a, **k: R(next(codes)))
    assert sec.fetch_document_text("https://www.sec.gov/x") == "hi"
    calls = []
    monkeypatch.setattr(sec.requests, "get", lambda *a, **k: calls.append(1) or R(502))
    with pytest.raises(sec.DocumentUnavailable):
        sec.fetch_document_text("https://www.sec.gov/x")
    assert len(calls) == 4
