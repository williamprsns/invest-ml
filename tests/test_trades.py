import json

import numpy as np
import pandas as pd
import pytest

from invest_ml import trades

COMP = pd.DataFrame({"name": ["Alpha", "Beta", "Gamma"], "ticker": ["A", None, "C"]}, index=[1, 2, 3])


def held(rows):
    return pd.DataFrame(rows, columns=["cik", "w", "ret", "div_ret", "kind", "known_on", "start_value"])


BOOK = [
    {"year": 2013, "held": held([[1, 0.5, 0.10, 0.02, "float", None, 20.0],
                                [2, 0.5, 0.0, 0.0, "acquired", pd.Timestamp("2014-03-31"), np.nan]])},
    {"year": 2014, "held": held([[1, 0.5, 0.20, 0.0, "float", None, 22.0], [3, 0.5, -0.3, 0.0, "missing", None, 5.0]])},
    {"year": 2015, "held": held([[3, 1.0, 1.0, 0.0, "float", None, 5.0]])},
]


def by_name(t):
    return {x["name"]: x for x in t["trades"]}


def test_years_in_a_row_are_one_holding_and_returns_compound():
    t = trades.build(9, BOOK, [0.1, 0.0, 0.5], COMP, {})
    a, b, c = (by_name(t)[k] for k in ("Alpha", "Beta", "Gamma"))
    assert (a["from"], a["to"], a["end"], len(a["years"])) == (2013, 2015, "sold", 2)
    assert a["ret"] == pytest.approx(1.12 * 1.2 - 1)
    assert (a["bought"], a["sold"], a["price"]) == (20.0, 26.4, "filing")
    assert (b["end"], b["left"], b["bought"]) == ("acquired", "2014-03-01", None)
    assert c["end"] == "open" and t["last"] == 2016
    assert t["pots"] == [10000, 11000, 11000, 16500]


def test_gains_add_up_to_the_pot_before_costs():
    t = trades.build(9, BOOK[:1], [0.06], COMP, {})
    assert sum(x["gain"] for x in t["trades"]) == pytest.approx(600)


def test_a_real_price_needs_both_ends():
    t = trades.build(9, BOOK, [0.1, 0, 0.5], COMP, {(1, 2013): 10.0, (1, 2015): 15.0, (3, 2014): 4.0})
    a, c = by_name(t)["Alpha"], by_name(t)["Gamma"]
    assert (a["price"], a["bought"], a["sold"], a["market"]) == ("market", 10.0, 15.0, 0.5)
    assert c["price"] == "filing" and c["market"] is None


def test_the_log_round_trips(capsys):
    t = trades.build(9, BOOK, [0.1, 0, 0.5], COMP, {})
    trades.show(t)
    log = capsys.readouterr().out
    assert trades.read_log("x\tstep\t2026 " + log) == [t]
    with pytest.raises(ValueError):
        trades.read_log(log.replace("1/1", "1/2"))


def test_a_share_count_in_thousands_is_not_shown_as_a_price():
    b = [{"year": 2013, "held": held([[1, 1.0, 0.1, 0.0, "float", None, 38_374.0]])}]
    x = trades.build(9, b, [0.1], COMP, {})["trades"][0]
    assert (x["bought"], x["sold"], x["price"]) == (None, None, None) and x["ret"] == pytest.approx(0.1)


def test_names_read_well():
    assert trades.tidy("IDEXX LABORATORIES INC /DE") == "Idexx Laboratories Inc"
    assert trades.tidy("UNIVERSAL DISPLAY CORP \\PA\\") == "Universal Display Corp"
    assert trades.tidy("Gentherm Inc") == "Gentherm Inc"


def test_a_corrected_result_keeps_the_first_recorded_one(tmp_path):
    f = tmp_path / "0009-x.result.json"
    f.write_text(json.dumps({"n": 9, "rate": 17.9, "years": [1], "run": 1, "audit": "Warn"}))
    for rate, run in ((16.7, 2), (16.0, 3)):
        line = "RESULT_AGAIN " + json.dumps({"n": 9, "rate": rate, "years": [2]})
        assert trades.corrected("job\tstep\t2026 " + line, run, tmp_path) == [9]
    d = json.loads(f.read_text())
    assert (d["rate"], d["run"], d["audit"]) == (16.0, 3, "Warn")
    assert d["before_data_fix"] == {"rate": 17.9, "years": [1], "run": 1}
