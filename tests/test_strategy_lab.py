import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import strategy_lab as lab

TB = pd.Series([1.0], index=[pd.Timestamp("2010-01-01")])
SPEC = {"n": 6, "name": "x", "rule": "x", "why": "x", "learned_from": [3], "target": "formula", "formula": {"roic": 1},
        "sleeves": [{"names": 10, "filters": [["fcf", ">", 0]]}]}


def panel(seed=0, last=2020, n=120):
    rng = np.random.default_rng(seed)
    out = []
    for y in range(2010, last + 1):
        d = pd.DataFrame(rng.normal(size=(n, len(policy.FEATS))), columns=policy.FEATS)
        out.append(d.assign(cik=range(n), as_of=pd.Timestamp(y, 6, 30), known_on=pd.Timestamp(y + 1, 6, 1), log_float=9.0,
                            ret=rng.normal(0.08, 0.3, n), div_ret=0.01, fcf=1.0, div=1.0, kind="float"))
    return pd.concat(out, ignore_index=True)


def test_locked_years_are_refused():
    with pytest.raises(AssertionError):
        lab.replay(SPEC, panel(last=2021), TB, 6)


def test_picks_never_see_this_years_outcomes():
    p = panel()
    t = pd.Timestamp("2015-06-30")
    c, tr = p[p["as_of"] == t], p[(p["as_of"] < t) & (p["known_on"] <= t)]
    for spec in (SPEC, {**SPEC, "target": "rank"}, {**SPEC, "target": "avoid_fall"}):
        s = lab.check_spec(spec)
        assert list(lab.pick(s, c, tr)["cik"]) == list(lab.pick(s, c.assign(ret=9.0), tr)["cik"])
    with pytest.raises(AssertionError):
        lab.pick(lab.check_spec(SPEC), c, tr.assign(known_on=pd.Timestamp("2015-07-01")))


def test_missing_values_never_pass_a_filter():
    c = panel().head(4).assign(roic=[0.1, 0.2, np.nan, 0.4])
    assert list(lab.passes(c, [["roic", ">", 0.15]])) == [False, True, False, True]


def test_holding_longer_trades_less():
    p = panel()
    one, two = lab.replay(SPEC, p, TB, 6), lab.replay({**SPEC, "hold_years": 2}, p, TB, 6)
    assert sum(y["traded"] for y in two["years"]) < sum(y["traded"] for y in one["years"])
    assert two["years"][1]["traded"] == pytest.approx(0) and len(two["years"]) == 8


def test_random_picks_fail_and_the_luck_bar_rises_with_every_try():
    p = panel()
    a, b = lab.replay(SPEC, p, TB, 6), lab.replay(SPEC, p, TB, 60)
    assert b["luck_bar"] > a["luck_bar"] and a["verdict"] == "fail"
    good = lab.replay(SPEC, p.assign(ret=np.where(p.groupby("as_of")["roic"].rank(ascending=False) <= 10, 0.6, 0.0)), TB, 60)
    assert good["verdict"] == "pass"


def test_all_index_like_pot_tracks_the_index():
    r = lab.replay({**SPEC, "index_share": 0.99}, panel(), TB, 6)
    assert abs(r["rate"] - r["spy"]) < 0.5


def test_every_strategy_file_is_complete_and_numbered_once():
    files = sorted(pathlib.Path("strategies").glob("[0-9]*.json"))
    files = [f for f in files if not f.name.endswith(".result.json")]
    ns = [lab.check_spec(json.loads(f.read_text()))["n"] for f in files]
    assert len(ns) == len(set(ns)) and all(int(f.name[:4]) == n for f, n in zip(files, ns, strict=True))


def test_unwritten_or_unknown_ideas_are_refused():
    for bad in ({"why": ""}, {"learned_from": [6]}, {"target": "magic"}, {"index_share": 1.0},
                {"sleeves": [{"names": 10, "filters": [["ret", ">", 0]]}]}):
        with pytest.raises(ValueError):
            lab.check_spec({**SPEC, **bad})


def test_rejudge_leaves_the_recorded_result_alone_and_says_how_old_the_accounts_are():
    p = panel().assign(fiscal_year=lambda d: d["as_of"].dt.year - 1)
    late = p.assign(fiscal_year=np.where(p["cik"] < 30, p["fiscal_year"] - 1, p["fiscal_year"]))
    row = lab.rejudge([SPEC], late, p, TB, 30)[0]
    assert row["recorded"] == row["fresh"] and row["recorded"]["rate"] == lab.replay(SPEC, p, TB, 30)["rate"]
    assert {y["accounts_out_of_date"] for y in lab.accounts_age(late)} == {0.25}
    assert {y["accounts_out_of_date"] for y in lab.accounts_age(p)} == {0.0} and len(lab.accounts_age(p)) == 8


def test_holdings_audit_matches_the_result_and_never_reads_a_later_price():
    r = lab.replay(SPEC, panel(), TB, 6)
    comp = pd.DataFrame({"name": [f"C{i}" for i in range(120)]})
    prices = {(c, y): 10.0 * 1.1 ** (y - 2013) for c in range(120) for y in range(2013, 2023)}
    rows = pd.DataFrame(lab.holdings_audit(r["book"], comp, prices))
    got = (rows["w"] * (rows["ret"] + rows["div_ret"])).groupby(rows["year"]).sum()
    assert np.allclose(got, [y["companies"] + policy.COST * y["traded"] for y in r["years"]], atol=1e-3)
    assert rows["real"].dropna().round(3).eq(0.1).all() and rows["year"].max() == 2020


def test_concentration_shows_when_three_companies_made_the_gain():
    p = panel()
    p["roic"] = p["cik"] * -1.0  # always picks companies 0 to 9
    flat = p.assign(ret=0.1)
    lucky = p.assign(ret=np.where(p["cik"] < 3, 2.0, 0.1))
    a, b = (lab.replay(SPEC, q, TB, 6) for q in (flat, lucky))
    assert abs(a["concentration"]["rate_without_best_3_each_year"] - a["rate"]) < 0.2
    assert b["rate"] - b["concentration"]["rate_without_best_3_each_year"] > 40
    assert {x["cik"] for x in b["concentration"]["best_3_each_year"]} == {0, 1, 2}
    assert b["bar"].keys() == a["bar"].keys() and "concentration" not in b["bar"]


def test_price_check_swaps_only_outcomes_and_measures_the_gap():
    p = panel()
    px = pd.DataFrame([(0, "wiki", 2013, 10.0), (0, "wiki", 2014, 15.0), (1, "a", 2013, 10.0), (1, "b", 2014, 90.0),
                       (2, "wiki", 2014, 10.0), (2, "wiki", 2016, 90.0)], columns=["cik", "source", "year", "close_adj"])
    r = lab.price_returns(px)
    assert r.to_dict("records") == [{"cik": 0, "year": 2013, "px_ret": 0.5}]  # never across sources or a gap in years
    real, gaps = lab.price_check(p, r)
    hit = (p["cik"] == 0) & (p["as_of"].dt.year == 2013)
    assert float((real["ret"] + real["div_ret"])[hit].iloc[0]) == pytest.approx(0.5)
    assert (real["ret"][~hit] == p["ret"][~hit]).all() and [g["n"] for g in gaps] == [1]
    assert (real.drop(columns="ret") == p.drop(columns="ret")).all().all()
    s, t = lab.check_spec(SPEC), pd.Timestamp("2013-06-30")
    picks = [lab.pick(s, q[q["as_of"] == t], q[q["known_on"] <= t])["cik"].tolist() for q in (p, real)]
    assert picks[0] == picks[1]


def test_every_holding_is_listed_and_adds_up_to_the_companies_return():
    r = lab.replay(SPEC, panel(), TB, 6)
    h = pd.DataFrame(r["holdings"])
    for y in r["years"]:
        g = h[h["year"] == y["year"]]
        assert len(g) == y["names"]
        assert (g["w"] * g["full"]).sum() - policy.COST * y["traded"] == pytest.approx(y["companies"], abs=2e-4)


def test_price_list_asks_for_unchecked_holdings_only_and_ignores_how_they_did():
    held = {6: [{"year": 2018, "cik": 1, "full": 9.0}, {"year": 2014, "cik": 2, "full": 0.1},
                {"year": 2019, "cik": 3, "full": 0.0}],
            7: [{"year": 2019, "cik": 1, "full": -1.0}, {"year": 2018, "cik": 1, "full": 9.0}]}
    px_ret = pd.DataFrame([(2, 2014, 0.1), (3, 2018, 0.1)], columns=["cik", "year", "px_ret"])
    got = lab.price_list(held, px_ret)
    assert got[0] == {"cik": 1, "holdings": 3, "strategies": 2, "first": 2018, "last": 2019}
    assert [r["cik"] for r in got] == [1, 3]
    flipped = {k: [{**x, "full": -x["full"]} for x in v] for k, v in held.items()}
    assert lab.price_list(flipped, px_ret) == got


def test_all_specs_leaves_out_results():
    ns = [s["n"] for s in lab.all_specs()]
    assert ns == sorted(set(ns)) and 9 in ns


def test_missing_outcomes_counts_reasons_for_listed_companies_only():
    p = pd.DataFrame({"cik": [1, 2, 3, 4], "as_of": lab.FIRST_DECISION, "log_float": [11.0, 10.0, 9.0, 9.0],
                      "kind": ["missing", "missing", "missing", "float"],
                      "why_missing": [("start", 33), ("end", -365), ("start", 40), None]})
    y = lab.missing_outcomes(p, {3}, {1: "Big"})
    assert y["years"] == [{"year": 2013, "companies": 4, "missing": 3, "still_listed": 2,
                           "listed_reasons": {"end no_cover": 1, "start just_outside": 1}}]
    assert y["largest_listed"][0] == [2013, 1, "Big", "start", 33]


def test_dates_check_compares_filled_outcomes_with_prices_and_never_counts_strategies():
    def f(kinds, rets):
        return pd.DataFrame({"cik": range(len(kinds)), "as_of": lab.FIRST_DECISION, "kind": kinds, "ret": rets, "div_ret": 0.0})
    old = f(["float", "missing", "missing"], [0.1, -0.3, -0.3])
    new = f(["float", "float", "missing", "float"], [0.1, 0.5, -0.3, 0.0])
    px = pd.DataFrame({"cik": [0, 1], "year": 2013, "px_ret": [0.1, 0.1]})
    d = lab.dates_check(old, new, px, {2})
    assert d["years"] == [{"year": 2013, "missing_before": 2, "missing_after": 1, "listed_before": 1, "listed_after": 0,
                           "joined": 1, "left": 0}]
    assert d["filled"] == {"rows": 1, "with_price": 1, "median_gap": 0.4, "off_by_over_25pts": 1.0}
    assert d["had_before"]["median_gap"] == 0 and d["joined_the_test"]["with_price"] == 0


def test_tax_paid_check_counts_profitable_companies_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "industry": "Tech", "sic3": "737", "fcf": 1.0 if c % 2 else -1.0,
             "tax_paid_to_profit": np.nan if c >= 20 or (c == 0 and y == 2014) else c / 10,
             "earnings_yield": 1.0 + c if c < 30 else -1.0,
             "roic": float(c), "fcf_to_net_income": -float(c), "sbc_to_rev": 1.0 + c, "log_float": 9.0 + c}
            for y in (2013, 2014) for c in range(40)]
    a, b = lab.tax_paid_check(pd.DataFrame(rows), {1, 25})  # no ret column at all
    assert a["profitable"] == 30 and a["of_profitable"] == 0.667 and a["with_spare_cash"] == 10 and a["over_1"] == 9
    assert a["kept"] is None and b["kept"] == 0.95 and a["like"]["roic"] == 1 and a["like"]["fcf_to_net_income"] == -1


def test_research_check_counts_who_states_a_figure_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "industry": "Tech" if c < 20 else "Shops",
             "research_to_value": c / 100 if c < 20 and not (c == 0 and y == 2014) else np.nan, "fcf": 1.0 if c % 2 else -1.0,
             "sbc_to_rev": float(c), "log_float": 9.0 + c, "earnings_yield": -float(c)} for y in (2013, 2014) for c in range(40)]
    a, b = lab.research_check(pd.DataFrame(rows), {1, 2, 30})  # no ret column at all
    assert a["stated"] == 0.5 and a["gap_same_industry"] == 0 and a["kept"] is None and b["kept"] == 0.95
    assert a["spends_and_spare_cash"] == 10 and a["like_share_pay"] == 1 and a["like_profit"] == -1
    assert b["gap_same_industry"] < 0  # the only one that stopped stating it is still listed


def test_paid_ahead_check_counts_who_states_a_figure_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "industry": "Tech" if c < 20 else "Shops", "fcf": 1.0 if c % 2 else -1.0,
             "paid_ahead_rise": c - 9.5 if c < 20 and not (c == 0 and y == 2014) else np.nan, "paid_ahead_to_rev": 0.1,
             "sbc_to_rev": float(c), "rev_growth": -float(c), "log_float": 9.0 + c} for y in (2013, 2014) for c in range(40)]
    a, b = lab.paid_ahead_check(pd.DataFrame(rows), {1, 2, 30})  # no ret column at all
    assert a["stated"] == 0.5 and a["gap_same_industry"] == 0 and a["kept"] is None and b["kept"] == 0.95
    assert a["rising_and_spare_cash"] == 5 and a["up"] == 0.5 and a["like_share_pay"] == 1 and a["like_sales_growth"] == -1


def test_stated_gap_is_taken_inside_each_group():
    g = pd.DataFrame({"kind": ["a"] * 4 + ["b"] * 4, "left": [False, False, True, True] * 2,
                      "has": [True, True, True, True, True, False, False, False]})
    assert lab.stated_gap(g, "kind")[0] == 0.25  # none in a, a half in b, equal sizes


def test_why_lost_names_the_reason_from_reports_already_filed():
    def facts(*rows):
        out = {}
        for tag, end, filed in rows:
            point = {"end": end, "filed": filed, "val": 1, "form": "10-K"}
            out.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(point)
        return {"facts": {"us-gaap": out}}
    end, by, read = pd.Timestamp("2018-12-31"), pd.Timestamp("2019-06-30"), "ContractWithCustomerLiabilityCurrent"
    assert lab.why_lost(facts((read, "2018-12-31", "2019-02-20")), end, by)[0] == "no_year_before"
    assert lab.why_lost(facts(("DeferredRevenue", "2018-12-31", "2019-02-20")), end, by) == ("other_tag", ["DeferredRevenue"])
    late = facts((read, "2018-12-31", "2020-02-20"), (read, "2017-12-31", "2018-02-20"))
    assert lab.why_lost(late, end, by) == ("nothing", [])
    tax = facts(("DeferredIncomeTaxLiabilities", "2018-12-31", "2019-02-20"))
    assert lab.why_lost(tax, end, by) == ("nothing", [])  # deferred tax is not money from customers


def test_shares_check_counts_what_moved_and_whether_it_got_nearer():
    def f(rets):
        return pd.DataFrame({"cik": range(3), "as_of": lab.FIRST_DECISION, "kind": "float", "ret": rets, "div_ret": 0.0})
    px = pd.DataFrame({"cik": [0, 1], "year": 2013, "px_ret": [0.1, -0.6]})
    d = lab.shares_check(f([0.1, 3.0, 3.0]), f([0.1, -0.5, 1.0]), px)
    assert (d["at_cap_old"], d["at_cap_new"], d["moved_old"]["n"], d["moved_nearer"]) == (2, 0, 1, 1.0)
    assert d["priced_new"]["off_by_over_25pts"] == 0


def test_overhead_check_counts_companies_with_spare_cash_and_never_reads_a_return():
    rows = [{"cik": c, "as_of": pd.Timestamp(y, 6, 30), "industry": "Tech", "sic3": "737", "fcf": 1.0 if c < 40 else -1.0,
             "overhead_to_value": np.nan if c == 0 and y == 2014 else c / 20, "fcf_yield": float(c), "roic": -float(c),
             "earnings_yield": 1.0 if c % 2 else -1.0, "log_float": 9.0 + c, "gross_to_capital": float(c),
             "sbc_to_rev": float(c), "research_to_value": float(c)} for y in (2013, 2014) for c in range(50)]
    a, b = lab.overhead_check(pd.DataFrame(rows), {1, 25})  # no ret column at all
    assert a["companies"] == a["with_figure"] == 40 and a["kept"] is None and b["kept"] == 0.975
    assert a["over_whole_value"] == 19 and a["like"]["fcf_yield"] == 1 and a["like"]["roic"] == -1
    assert a["top30_industries"] == {"Tech": 30} and a["top30_loss_making"] == 15


def test_the_holdings_audit_sees_what_the_recorded_results_saw(monkeypatch, capsys):
    """It skipped the lab's own fields, so a strategy judged within industries crashed it (2 Jan 2027)."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from invest_ml import db, trades

    p, asked = panel(), []
    monkeypatch.setattr(lab.sys, "argv", ["lab", "strategies/holdings-31.json"])
    monkeypatch.setattr(db, "connect", lambda: SimpleNamespace(read_only=False, close=nullcontext))
    monkeypatch.setattr(lab.policy, "load", lambda conn, last: (p, None, pd.DataFrame({"name": []}), None, None))
    monkeypatch.setattr(lab, "add_lab_fields", lambda d, specs: asked.append([s["n"] for s in specs]) or d.assign(sic="7372"))
    monkeypatch.setattr(lab, "replay", lambda s, d, tb, tries: {"book": [s["n"]]} if "sic" in d else None)
    monkeypatch.setattr(lab, "holdings_audit", lambda book, comp, prices: book)
    monkeypatch.setattr(trades, "june_prices", lambda conn: {})
    lab.main()
    assert asked == [[31]] and "HOLDINGS 31 [31]" in capsys.readouterr().out
