import io
import zipfile

import pandas as pd
import pytest

from invest_ml.sources import sec_fails

RAW = (b"SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE\n"
       b"20150615|123456789|ACME|500|ACME WIDGETS INC|10.00\n"
       b"20150629|123456789|ACME|700|ACME WIDGETS INC|12.50\n"
       b"20150701|123456789|ACME|700|ACME WIDGETS INC|99.00\n"
       b"20150629|987654321|ZZZ|100|ZEBRA HOLDINGS CORP|.\n"
       b"Trailer record count 4\n")


def test_parse_keeps_last_june_line_of_each_security():
    df = sec_fails.parse(RAW)
    assert list(df["cusip"]) == ["123456789"]  # July row and a row with no price are dropped
    assert df["price"].iloc[0] == 12.5


def test_match_by_ticker_and_name_and_drops_unsure():
    comp = pd.DataFrame({"cik": [1, 2, 3], "name": ["Acme Widgets Inc", "Zebra Holdings Corp", "Zebra Holdings Corp"],
                         "ticker": ["ACME", None, None], "aliases": [None, None, None]})
    fails = pd.DataFrame({"cusip": ["A", "B"], "symbol": ["ACME", "ZZZ"], "name": ["ACME WIDGETS INC", "ZEBRA HOLDINGS CORP"],
                          "price": [10.0, 5.0], "year": [2015, 2015]})
    m = sec_fails.match(fails, comp)
    assert m[["cik", "year"]].values.tolist() == [[1, 2015]]  # two companies share Zebra's name: left out


def test_returns_need_the_same_security_in_both_junes():
    m = pd.DataFrame({"cik": [1, 1, 2, 2], "year": [2015, 2016, 2015, 2016], "cusip": ["A", "A", "B", "C"],
                      "price": [10.0, 15.0, 4.0, 40.0]})
    r = sec_fails.returns(m)
    assert r.values.tolist() == [[1, 2015, pytest.approx(0.5)]]  # cik 2 changed CUSIP (a reverse split, say)


def test_check_reads_the_rule_set_before_the_run():
    fr = pd.DataFrame({"cik": [1, 2, 3], "year": [2015] * 3, "fails_ret": [0.10, 0.20, 0.30]})
    px = pd.DataFrame({"cik": [1, 2], "year": [2015] * 2, "px_ret": [0.12, 0.21]})
    un = pd.DataFrame({"cik": [3, 4], "year": [2015, 2015]})
    out = sec_fails.check(fr, px, un)
    assert out["compared"] == 2 and out["coverage"] == 0.5 and out["fit"]
    bad = sec_fails.check(fr.assign(fails_ret=[0.9, 0.2, 0.3]), px, un)
    assert not bad["fit"]


def test_nothing_after_june_2021_is_fetched():
    with pytest.raises(ValueError):
        sec_fails.fetch(years=[2022])


def test_zip_reading_round_trip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("cnsfails201506b.txt", RAW)
    z = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    assert len(sec_fails.parse(z.read(z.namelist()[0]))) == 1
