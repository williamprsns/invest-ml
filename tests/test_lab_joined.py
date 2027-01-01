from contextlib import nullcontext

import numpy as np
import pandas as pd

from invest_ml import strategy_lab as lab


def test_checks_that_drop_the_outcomes_still_get_their_industries(monkeypatch):
    """The bankruptcy rule changes outcomes, so it must step aside when a counts-only check has thrown them away."""
    monkeypatch.setattr(lab.sec_industry, "bulk", lambda: nullcontext("x"))
    monkeypatch.setattr(lab.sec_industry, "read_bulk", lambda path, ciks, codes: {c: "7372" for c in ciks})
    events = pd.DataFrame({"cik": [1], "filed_on": [pd.NaT], "items": [""]})
    monkeypatch.setattr(lab.bankruptcy, "read_bulk", lambda path, ciks: events)
    monkeypatch.setattr(lab.bankruptcy, "cancelled_on", lambda events, t, books: pd.Timestamp("2016-01-31"))
    full = pd.DataFrame({"cik": [1, 2], "as_of": pd.Timestamp("2015-06-30"), "ret": [3.0, 0.1], "div_ret": 0.0,
                         "known_on": pd.NaT, "kind": "float"})
    assert lab.add_lab_fields(full.copy(), [])["ret"].tolist() == [-1.0, 0.1]
    counts = lab.add_lab_fields(full.drop(columns=["ret", "div_ret", "kind"]), [])
    assert "ret" not in counts and counts["sic"].tolist() == ["7372"] * 2 and not np.any(counts["industry"].isna())
