"""Macro regime features: point in time (only observations strictly before the as-of date)."""

import pandas as pd

from invest_ml.features import macro
from invest_ml.sources import fred


def test_parse_fred_csv_drops_missing():
    s = fred.parse_csv("observation_date,VIXCLS\n2020-03-30,57.1\n2020-03-31,.\n2020-04-01,57.0\n")
    assert list(s.index) == [pd.Timestamp("2020-03-30"), pd.Timestamp("2020-04-01")]


def test_macro_features_use_only_data_before_as_of():
    idx = pd.to_datetime(["2019-03-29", "2020-03-30", "2020-03-31", "2020-04-01"])
    series = {"vix": pd.Series([14.0, 57.1, 99.0, 80.0], index=idx),
              "credit_spread": pd.Series([2.0, 4.0, 9.0, 9.0], index=idx)}
    f = macro.features_at(series, pd.Timestamp("2020-03-31"))
    assert f["macro_vix"] == 57.1          # the 31 March value itself is not used
    assert f["macro_credit_spread"] == 4.0
    assert f["macro_credit_spread_chg_1y"] == 2.0
    assert macro.features_at(series, pd.Timestamp("2019-01-01"))["macro_vix"] is None


def test_macro_added_to_every_company_row():
    panel = pd.DataFrame({"cik": [1, 2], "as_of": pd.to_datetime(["2020-03-31", "2020-03-31"])})
    s = {"vix": pd.Series([20.0], index=pd.to_datetime(["2020-03-30"]))}
    out = macro.add_to_panel(panel, s)
    assert list(out["macro_vix"]) == [20.0, 20.0]
