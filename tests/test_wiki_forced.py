import numpy as np
import pandas as pd

from invest_ml import dataset


def test_wikipedia_columns_are_forced_in_even_if_missing_early():
    panel = pd.DataFrame({
        "cik": [1, 1, 1], "as_of": pd.to_datetime(["2010-03-31", "2016-03-31", "2017-03-31"]),
        "op_margin": [0.1, 0.2, 0.3],
        "wheat_ai_frontier": [np.nan, 1.5, np.inf],
        "wpress_quantum": [np.nan, np.nan, 0.2],
        "heat_ai_frontier": [np.nan, 1.0, 2.0],
        "wheat_empty": [np.nan, np.nan, np.nan],
    })
    chosen = dataset.feature_columns(panel, before=pd.Timestamp("2012-01-01"))
    assert "wheat_ai_frontier" not in chosen
    forced = dataset.forced_feature_columns(panel, chosen)
    assert forced == ["wheat_ai_frontier", "wpress_quantum"]  # GDELT heat and all-empty columns are not forced
    assert np.isnan(panel.loc[2, "wheat_ai_frontier"])


def test_wikipedia_heat_uses_only_finished_weeks():
    from invest_ml.features import attention

    weeks = pd.date_range("2015-07-06", periods=80, freq="W-MON")
    w = pd.DataFrame({"week_start": weeks, "article_count": np.r_[1 + np.arange(70) % 3, np.full(10, 50.0)], "tone": 0.0})
    t = weeks[69] + pd.Timedelta(days=7)  # the spike starts in the week that begins on t
    z = attention.heat(w, t)["heat_z"]
    assert np.isfinite(z) and z == attention.heat(w[w["week_start"] < t], t)["heat_z"]
