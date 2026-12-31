import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from test_strategy_lab import SPEC, TB, panel

from invest_ml import policy
from invest_ml import strategy_lab as lab
from invest_ml.sources import sec_industry


def with_industry():
    p = panel()
    return p.assign(industry=np.where(p["cik"] < 60, "Technology", np.where(p["cik"] < 90, "Health", "Energy")))


def test_codes_map_to_one_industry_and_blanks_are_not_guessed():
    got = [sec_industry.group(x) for x in ("7372", 2834, "1311", "6021", "0100", "9999", None, "", "0000")]
    assert got == ["Technology", "Health", "Energy", "Finance", "Everyday goods", "Other", "Unknown", "Unknown", "Unknown"]
    for code in range(100, 10_000):  # published groups never overlap
        assert sum(a <= code <= b for rs in sec_industry.RANGES.values() for a, b in rs) <= 1


def test_listed_and_delisted_companies_get_their_code_the_same_way(tmp_path):
    f = tmp_path / "submissions.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("CIK0000000001.json", json.dumps({"sic": "7372", "tickers": ["AAA"]}))
        z.writestr("CIK0000000002.json", json.dumps({"sic": "7372", "tickers": []}))
    assert sec_industry.read_bulk(f, [1, 2, 3]) == {1: "Technology", 2: "Technology", 3: "Unknown"}


def test_ranking_within_an_industry_ignores_how_industries_compare():
    p = with_industry()
    p["roic"] = p["roic"] + np.where(p["industry"] == "Health", 100.0, 0.0)  # one industry looks best on the raw figure
    c = p[p["as_of"] == pd.Timestamp("2015-06-30")]
    tr = p[p["known_on"] <= pd.Timestamp("2015-06-30")]
    raw = lab.pick(lab.check_spec(SPEC), c, tr)
    own = lab.pick(lab.check_spec({**SPEC, "within_industry": True}), c, tr)
    assert set(raw["industry"]) == {"Health"} and set(own["industry"]) == {"Technology", "Health", "Energy"}
    again = lab.pick(lab.check_spec({**SPEC, "within_industry": True}), c.assign(ret=9.0), tr)
    assert list(own["cik"]) == list(again["cik"])  # outcomes never change the picks


def test_industry_cap_holds_and_the_default_changes_nothing():
    p = with_industry()
    c, tr = p[p["as_of"] == pd.Timestamp("2015-06-30")], p[p["known_on"] <= pd.Timestamp("2015-06-30")]
    capped = lab.pick(lab.check_spec({**SPEC, "industry_cap": 4}), c, tr)
    assert capped["industry"].value_counts().max() <= 4 and len(capped) == 10
    a, b = lab.replay(SPEC, p, TB, 6), lab.replay(SPEC, p.drop(columns="industry"), TB, 6)
    for x, y in zip(a.pop("book"), b.pop("book"), strict=True):  # tables can't be compared with ==
        pd.testing.assert_frame_equal(x["held"].drop(columns="industry"), y["held"])
    assert a == b
    for bad in ({"industry_cap": 0}, {"industry_cap": True}, {"within_industry": 1}, {"within_industry": True, "target": "rank"}):
        with pytest.raises(ValueError):
            lab.check_spec({**SPEC, **bad})
    assert "industry" not in lab.FIELDS and "industry" not in policy.FEATS


def test_split_adds_up_and_finds_a_pure_industry_bet():
    p = with_industry()
    p["ret"] = np.where(p["industry"] == "Health", 0.5, 0.0)  # everyone in an industry does the same
    p["roic"] = np.where(p["industry"] == "Health", 1.0, 0.0) + p["cik"] / 1e6
    r = lab.replay(SPEC, p, TB, 6)
    h = pd.DataFrame(r["holdings"]).assign(part=lambda d: d["w"] * d["full"])
    s = lab.industry_split(h, p)
    assert s["mean_picking"] == pytest.approx(0) and s["mean_industry"] == pytest.approx(0.375)
    p["ret"] = p["ret"] + np.random.default_rng(1).normal(0, 0.2, len(p))
    r = lab.replay(SPEC, p, TB, 6)
    s = lab.industry_split(pd.DataFrame(r["holdings"]).assign(part=lambda d: d["w"] * d["full"]), p)
    for a, b in zip(s["years"], r["years"], strict=True):
        lead = b["companies"] + policy.COST * b["traded"] - b["average_company"]
        assert a["industry"] + a["picking"] == pytest.approx(lead, abs=5e-4)
