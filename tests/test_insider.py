import io
import zipfile

import pandas as pd

from invest_ml.features import insider
from invest_ml.sources import form4


def _trades():
    return pd.DataFrame({
        "accession": ["a1", "a1", "a2", "a3", "a4"],
        "issuer_cik": [10, 10, 10, 10, 20],
        "filed_on": pd.to_datetime(["2015-03-01", "2015-03-01", "2015-06-30", "2015-07-01", "2014-01-01"]),
        "owner_cik": [1, 2, 3, 4, 5],
        "trans_sk": ["t1", "t1", "t2", "t3", "t4"],
        "code": ["P", "P", "S", "S", "P"],
        "shares": [100.0, 100.0, 10.0, 1e6, 5.0],
        "price": [10.0, 10.0, 10.0, 10.0, 1.0],
    })


def test_insider_features_are_point_in_time():
    """Only Form 4s filed on or before the as-of date, within 365 days, are used."""
    f = insider.features_at(_trades(), pd.Timestamp("2015-06-30")).set_index("cik")
    # a3 is filed the day after the as-of date and must not appear; a4 is over a year old
    assert 20 not in f.index
    row = f.loc[10]
    assert row["ins_buyers_12m"] == 2  # two reporting owners on one filing
    assert row["ins_sellers_12m"] == 1
    # the shared transaction counts once: 1000 bought - 100 sold
    assert abs(row["ins_net_value_12m"] - __import__("numpy").log1p(900.0)) < 1e-9
    later = insider.features_at(_trades(), pd.Timestamp("2015-07-01")).set_index("cik")
    assert later.loc[10, "ins_sellers_12m"] == 2 and later.loc[10, "ins_net_value_12m"] < 0


def test_insider_panel_join_fills_zero_without_trades():
    panel = pd.DataFrame({"cik": [10, 30], "as_of": pd.to_datetime(["2015-06-30", "2015-06-30"])})
    out = insider.add_to_panel(panel, _trades())
    assert list(out["cik"]) == [10, 30]
    assert (out.loc[out["cik"] == 30, insider.FEATURES] == 0).all(axis=None)
    assert out.loc[out["cik"] == 10, "ins_buyers_12m"].item() == 2


def test_form4_parse_keeps_original_form4_open_market_trades():
    sub = ("ACCESSION_NUMBER\tFILING_DATE\tPERIOD_OF_REPORT\tDOCUMENT_TYPE\tISSUERCIK\n"
           "x1\t02-JAN-2015\t31-DEC-2014\t4\t0000000010\n"
           "x2\t03-JAN-2015\t31-DEC-2014\t4/A\t0000000010\n")
    own = "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNERNAME\nx1\t0000000001\tA\nx2\t0000000002\tB\n"
    tr = ("ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n"
          "x1\t1\tP\t100\t2.5\nx1\t2\tA\t50\t0\nx2\t3\tS\t10\t1\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", sub)
        z.writestr("REPORTINGOWNER.tsv", own)
        z.writestr("NONDERIV_TRANS.tsv", tr)
    out = form4.parse_quarter(buf.getvalue())
    assert len(out) == 1
    r = out.iloc[0]
    assert r["code"] == "P" and r["issuer_cik"] == 10 and r["filed_on"] == pd.Timestamp("2015-01-02")
    assert r["shares"] * r["price"] == 250
