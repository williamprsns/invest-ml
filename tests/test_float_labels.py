"""sec_float labels: 10-K public float per share, first-reported, with a publication-date embargo."""

import numpy as np
import pandas as pd

from invest_ml import dataset, labels, model
from invest_ml.sources import sec


def _facts():
    return {"cik": 7, "facts": {"dei": {
        "EntityPublicFloat": {"units": {"USD": [
            {"end": "2015-06-30", "val": 1000.0, "accn": "a1", "form": "10-K", "filed": "2016-02-20"},
            {"end": "2015-06-30", "val": 9999.0, "accn": "a1x", "form": "10-K/A", "filed": "2016-09-01"},
            {"end": "2016-06-30", "val": 600.0, "accn": "a2", "form": "10-K", "filed": "2017-02-20"},
            {"end": "2017-06-30", "val": 700.0, "accn": "a3", "form": "10-Q", "filed": "2017-08-01"},
        ]}},
        "EntityCommonStockSharesOutstanding": {"units": {"shares": [
            {"end": "2016-02-01", "val": 100.0, "accn": "a1"},
            {"end": "2016-09-01", "val": 100.0, "accn": "a1x"},
            {"end": "2017-02-01", "val": 100.0, "accn": "a2"},
        ]}},
    }}}


def test_parse_float_per_share_first_reported_10k_only():
    pts = sec.parse_float_per_share(_facts())
    assert [str(p["float_date"]) for p in pts] == ["2015-06-30", "2016-06-30"]
    assert pts[0]["value_per_share"] == 10.0  # the later 10-K/A (9999) never replaces the first value
    assert str(pts[0]["filed_on"]) == "2016-02-20"


def test_float_labels_window_and_outcome_date():
    pts = pd.DataFrame(sec.parse_float_per_share(_facts()))
    dates = list(pd.date_range("2014-12-31", "2016-12-31", freq="QE"))
    out = labels.float_labels(pts, dates)
    # only 2015-03-31 has a float date (2015-06-30) within 92 days after it, followed a year later
    assert list(out["as_of"]) == [pd.Timestamp("2015-03-31")]
    r = out.iloc[0]
    assert abs(r["fwd_return_12m"] - (-0.4)) < 1e-9 and bool(r["severe_fall"])
    assert r["outcome_known_on"] == pd.Timestamp("2017-02-20")
    assert r["source"] == "sec_float"
    # the window starts after the as-of date: no part of the outcome is before t
    assert (pd.to_datetime(pts["float_date"]).min() > r["as_of"])


def test_float_labels_skip_share_jumps_and_gaps():
    pts = pd.DataFrame({"float_date": ["2015-06-30", "2016-06-30", "2018-06-30"],
                        "value_per_share": [10.0, 1.0, 1.0], "shares": [100.0, 1000.0, 1000.0],
                        "filed_on": ["2016-02-01", "2017-02-01", "2019-02-01"]})
    out = labels.float_labels(pts, [pd.Timestamp("2015-03-31"), pd.Timestamp("2016-03-31")])
    assert out.empty  # first pair: shares moved 10x; second pair: two years apart


def test_add_float_labels_never_overwrites():
    panel = pd.DataFrame({"cik": [1, 1, 2], "as_of": pd.to_datetime(["2015-03-31", "2015-06-30", "2015-03-31"]),
                          "x": [0.1, 0.2, 0.3], "severe_fall": [True, None, None],
                          "label_source": ["price", None, None]})
    fl = pd.DataFrame({"cik": [1, 1, 2], "as_of": pd.to_datetime(["2015-03-31", "2015-06-30", "2015-03-31"]),
                       "severe_fall": [False, True, False],
                       "outcome_known_on": pd.to_datetime(["2017-01-01", "2017-02-01", "2017-03-01"])})
    out = dataset.add_float_labels(panel, fl).sort_values(["cik", "as_of"]).reset_index(drop=True)
    assert out.loc[0, "severe_fall"] is True and out.loc[0, "label_source"] == "price"
    assert pd.isna(out.loc[0, "outcome_known_on"])
    assert out.loc[1, "label_source"] == "sec_float" and out.loc[1, "severe_fall"] is True
    assert out.loc[2, "label_source"] == "sec_float" and out.loc[2, "severe_fall"] is False
    assert "outcome_known_on" not in dataset.feature_columns(out)


def test_walk_forward_trains_only_on_published_float_outcomes():
    rng = np.random.default_rng(5)
    n = 4000
    as_of = pd.to_datetime(rng.choice(pd.date_range("2005-03-31", "2020-12-31", freq="QE"), n))
    df = pd.DataFrame({"cik": rng.integers(1, 400, n), "as_of": as_of,
                       **{f: rng.normal(size=n) for f in ["op_margin", "rev_growth", "net_debt_to_op", "share_growth"]},
                       "label_source": "sec_float",
                       "outcome_known_on": as_of + pd.DateOffset(months=20)})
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
    assert seen
    for idx, yr in zip(seen, [y["year"] for y in res.by_year], strict=True):
        assert df.loc[idx, "outcome_known_on"].max() < pd.Timestamp(year=yr, month=1, day=1)


def test_float_label_check():
    lab = pd.DataFrame({"cik": [1, 1, 2, 2], "as_of": pd.to_datetime(["2015-03-31"] * 2 + ["2015-06-30"] * 2),
                        "severe_fall": [True, False, True, False], "label_source": ["price"] * 4})
    lab = lab.drop_duplicates(["cik", "as_of"])
    fl = pd.DataFrame({"cik": [1, 2], "as_of": pd.to_datetime(["2015-03-31", "2015-06-30"]),
                       "severe_fall": [True, True]})
    chk = dataset.float_label_check(lab, fl)
    assert chk["n_overlap"] == 2 and chk["precision"] == 1.0
