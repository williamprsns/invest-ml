"""Tests one written-down paper strategy on the learning years only. Rules: docs/STRATEGIES.md.

Usage: python -m invest_ml.strategy_lab strategies/0006-name.json
Reads the database, writes nothing to it, places no orders. Prints one STRATEGY_RESULT line of JSON.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import config, dataset, policy
from .sources import bankruptcy, form4, report_wording, sec, sec_industry

# Decisions June 2013 to June 2020, outcomes to June 2021. Later years are the locked holdout, already looked at
# three times for stock picking (docs/EXPERIMENTS.md), so they are never loaded here.
FIRST_DECISION, LAST_DECISION = pd.Timestamp("2013-06-30"), pd.Timestamp("2020-06-30")
# S&P 500 total return, July to June, as recorded for investing tries 1 to 5.
SPY = {2013: 0.244, 2014: 0.072, 2015: 0.040, 2016: 0.178, 2017: 0.143, 2018: 0.101, 2019: 0.073, 2020: 0.409}
WORDING = ("wording_same",)
WORDING_FILE = "strategies/report-wording.csv.gz"  # made by the report-wording-check branch, public filings only
FIELDS = {*policy.FEATS, "fcf", "div", "capital_growth", "gross_to_capital", "past_return", "past_worst", "days_to_file",
          "days_to_file_change", "research_to_value", "research_to_rev", "paid_ahead_to_rev", "paid_ahead_rise",
          "tax_paid_to_profit", "overhead_to_value", "rivals_capital_growth", "tax_doubt_eased", "quarter_profit_rise",
          "equipment_worn", *form4.FIELDS, *WORDING}
RIVALS = 5  # fewest rivals with a figure for their middle one to mean anything
TARGETS = {"rank", "double", "avoid_fall", "formula"}
OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}
WORST_YEAR, YEARS_AHEAD, LUCK, DRAWS = -0.10, 5, 0.05, 20_000


def check_spec(s: dict) -> dict:
    """Refuse a strategy that isn't fully written down, or that asks for something the lab can't test honestly."""
    for k in ("n", "name", "rule", "why", "learned_from", "target", "sleeves"):
        if s.get(k) in (None, "", []):
            raise ValueError(f"write down '{k}' before running")
    if any(int(x) >= s["n"] for x in s["learned_from"]):
        raise ValueError("learned_from must name earlier strategies")
    if s["target"] not in TARGETS:
        raise ValueError(f"unknown target {s['target']}")
    if s["target"] == "formula" and (not s.get("formula") or set(s["formula"]) - FIELDS):
        raise ValueError("formula needs known fields")
    for sl in s["sleeves"]:
        if not 5 <= sl["names"] <= 100:
            raise ValueError("5 to 100 names a sleeve")
        for f, op, v in sl.get("filters", []):
            if f not in FIELDS or op not in OPS or not (v == "median" or isinstance(v, int | float) or v in FIELDS):
                raise ValueError(f"bad filter {f} {op} {v}")
    out = {"hold_years": 1, "weight": "equal", "cap": 0.10, "index_share": 0.0, "safe_share": 0.0,
           "within_industry": False, "industry_cap": None, **s}
    if out["hold_years"] not in (1, 2, 3, 4) or out["weight"] not in ("equal", "size"):
        raise ValueError("bad holding period or weights")
    if not isinstance(out["within_industry"], bool) or (out["within_industry"] and out["target"] != "formula"):
        raise ValueError("within_industry is true or false, and only a formula can use it")
    if out["industry_cap"] is not None and not (type(out["industry_cap"]) is int and out["industry_cap"] >= 1):
        raise ValueError("industry_cap is the most companies from one industry in a sleeve, a whole number")
    if min(out["index_share"], out["safe_share"]) < 0 or out["index_share"] + out["safe_share"] >= 1:
        raise ValueError("shares of the pot must leave something for companies")
    return out


def uses(spec: dict, fields) -> bool:
    """True if the formula or any filter names one of these fields."""
    named = set(spec.get("formula") or {})
    for sl in spec["sleeves"]:
        named |= {x for f, _, v in sl.get("filters", []) for x in (f, v) if isinstance(x, str)}
    return bool(named & set(fields))


def without_funds(panel: pd.DataFrame) -> pd.DataFrame:
    """The panel without commodity and currency funds. They file yearly reports like companies, but they are baskets of
    futures, metal or cash with no business to judge, and their value also moves when units are issued or redeemed."""
    return panel[panel["sic"] != sec_industry.FUNDS].reset_index(drop=True)


def add_rivals(panel: pd.DataFrame) -> pd.DataFrame:
    """Adds rivals_capital_growth: how fast the money tied up in a company's rivals grew in their last reported year.

    Rivals share its three-digit SEC industry code and are in the same June's list, itself left out, companies that later
    left the market included. The middle rival counts, so one merger can't move it. Each rival's figure was public that
    June, because capital_growth is. Blank with fewer than RIVALS of them, or no code. No model sees it."""
    code = panel["sic"].fillna("").astype(str).str.zfill(4).str[:3].where(panel["sic"].fillna("").astype(str).str.len() >= 3)
    out = pd.Series(np.nan, index=panel.index)
    for _, g in panel.groupby([panel["as_of"], code])["capital_growth"]:
        v = g.to_numpy(dtype=float)
        for i, k in enumerate(g.index):
            others = np.delete(v, i)
            others = others[~np.isnan(others)]
            if len(others) >= RIVALS:
                out[k] = float(np.median(others))
    return panel.assign(rivals_capital_growth=out)


def add_lab_fields(panel: pd.DataFrame, specs: list[dict], keep_funds: bool = False, fix_cancelled: bool = True) -> pd.DataFrame:
    """What the panel needs beyond the accounts: each company's industry, and directors' trades if a strategy uses them.

    Funds are left out here, from what is learned and from what can be bought. keep_funds=True keeps them, as every
    result up to strategy 49 did. Shares cancelled in a bankruptcy become a total loss here; fix_cancelled=False leaves
    them as they were read, as every result up to strategy 54 did."""
    with sec_industry.bulk() as path:
        panel["sic"] = panel["cik"].map(sec_industry.read_bulk(path, panel["cik"].unique(), codes=True))
        if fix_cancelled and "kind" in panel:  # a check that dropped the outcomes has none to put right
            panel = bankruptcy.put_right(panel, bankruptcy.read_bulk(path, panel["cik"].unique()))
    panel["industry"] = panel["sic"].map(sec_industry.group)
    if not keep_funds:
        panel = without_funds(panel)
    if any(uses(s, ("rivals_capital_growth",)) for s in specs):
        panel = add_rivals(panel)
    if any(uses(s, WORDING) for s in specs):
        panel = report_wording.add_fields(panel, pd.read_csv(WORDING_FILE))
    return form4.add_fields(panel, *form4.fetch()) if any(uses(s, form4.FIELDS) for s in specs) else panel


def scores(spec: dict, cohort: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    if spec["target"] == "formula":  # average percentile rank, a missing value ranks last
        g = cohort.groupby("industry") if spec["within_industry"] else cohort  # against its own industry, or everyone
        parts = [g[f].rank(pct=True, ascending=w > 0).fillna(0) * abs(w) for f, w in spec["formula"].items()]
        return np.asarray(sum(parts))
    kw = dict(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=50, l2_regularization=1.0, random_state=0)
    x = train[policy.FEATS]
    if spec["target"] == "rank":
        y = train.groupby("as_of")["ret"].rank(pct=True)
        return HistGradientBoostingRegressor(**kw).fit(x, y).predict(cohort[policy.FEATS])
    y = train["ret"] >= 1.0 if spec["target"] == "double" else train["ret"] > -0.30
    return HistGradientBoostingClassifier(**kw).fit(x, y).predict_proba(cohort[policy.FEATS])[:, 1]


def passes(cohort: pd.DataFrame, filters: list) -> pd.Series:
    ok = pd.Series(True, index=cohort.index)
    for f, op, v in filters:  # a missing value never passes
        ref = cohort[f].median() if v == "median" else cohort[v] if isinstance(v, str) else v
        ok &= OPS[op](cohort[f], ref)
    return ok


def pick(spec: dict, cohort: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """The names to hold from this June, using only what was public then."""
    t = cohort["as_of"].iloc[0]
    if (train["known_on"] > t).any() or (train["as_of"] >= t).any():
        raise AssertionError("look-ahead: training outcome not public at decision date")
    c = cohort.assign(score=scores(spec, cohort, train))
    taken: list[pd.DataFrame] = []
    for i, sl in enumerate(spec["sleeves"]):
        used = {x for h in taken for x in h["cik"]}
        pool = c[passes(cohort, sl.get("filters", [])) & ~c["cik"].isin(used)]
        pool = pool.sort_values(["score", "cik"], ascending=[False, True])
        if spec["industry_cap"]:
            pool = pool[pool.groupby("industry").cumcount() < spec["industry_cap"]]
        taken.append(pool.head(sl["names"]).assign(sleeve=i))
    return pd.concat(taken)


def weights(spec: dict, h: pd.DataFrame) -> pd.Series:
    if spec["weight"] == "size":
        return policy.size_weights(h, max(spec["cap"], 1 / len(h)))
    return pd.Series(1 / len(h), index=h.index)


def per_year(total: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.prod(1 + total, axis=axis) ** (1 / total.shape[axis]) - 1


def concentration(picks: pd.DataFrame, years: list[dict]) -> dict:
    """For the audit only: how much rests on a few holdings. Swaps each year's three biggest contributors for the
    average company that year (same weights), which is harsh on any real strategy, so it never feeds the bar."""
    swapped, tops = [], []
    for y in years:
        p = picks[picks["year"] == y["year"]].sort_values(["part", "cik"], ascending=[False, True])
        top = p.head(3)
        swapped.append(y["companies"] - float(top["part"].sum()) + float(top["w"].sum()) * y["average_company"])
        tops += top[["year", "cik", "w", "full", "kind"]].round(4).to_dict("records")
    return {"rate_without_best_3_each_year": round(100 * float(per_year(np.array(swapped))), 1), "best_3_each_year": tops}


def industry_split(picks: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """For the audit only: splits each year's lead over the average company in two. industry is what the same money
    would have gained on the average company of each holding's industry; picking is what the holdings added to that."""
    p = panel.assign(year=panel["as_of"].dt.year, full=panel["ret"] + panel["div_ret"])
    ind = p.groupby(["year", "industry"])["full"].mean().rename("ind_avg").reset_index()
    m = picks.merge(p[["year", "cik", "industry"]], on=["year", "cik"]).merge(ind, on=["year", "industry"])
    years = []
    for y, g in m.groupby("year"):
        avg, same = float(p.loc[p["year"] == y, "full"].mean()), float((g["w"] * g["ind_avg"]).sum())
        years.append({"year": int(y), "industry": round(same - avg, 4), "picking": round(float(g["part"].sum()) - same, 4)})
    n = m["year"].nunique()
    held, everyone = m.groupby("industry")["w"].sum() / n, p[p["year"].isin(m["year"])]["industry"].value_counts(normalize=True)
    part = (m["part"] - m["w"] * m["ind_avg"]).groupby(m["industry"]).sum() / n
    rows = [{"industry": k, "held": round(float(held.get(k, 0)), 3), "of_all": round(float(v), 3),
             "picking": round(float(part.get(k, 0)), 4)} for k, v in everyone.items()]
    return {"mean_industry": round(float(np.mean([y["industry"] for y in years])), 4),
            "mean_picking": round(float(np.mean([y["picking"] for y in years])), 4), "years": years, "industries": rows}


def june_prices(conn) -> pd.DataFrame:
    """Dividend- and split-adjusted June closes we already hold, up to June 2021 and never later."""
    june = "extract(month from month_end) = 6 and month_end between '2013-06-01' and '2021-06-30'"
    px = dataset._read(conn, f"select cik, month_end, source, close_adj from {config.SCHEMA}.prices_monthly where {june} "
                             f"union all select cik, month_end, 'lab_' || source, close_adj from {config.SCHEMA}.lab_prices "
                             f"where {june}")  # lab_prices: past holdings, for these checks only
    return px.assign(year=pd.to_datetime(px["month_end"]).dt.year, close_adj=px["close_adj"].astype(float))


def price_returns(px: pd.DataFrame) -> pd.DataFrame:
    """June-to-June return a company, start and end from the same source; the first source by name if there are two."""
    b = px.assign(year=px["year"] - 1)
    m = px.merge(b, on=["cik", "source", "year"], suffixes=("", "_next")).query("close_adj > 0")
    m = m.assign(px_ret=m["close_adj_next"] / m["close_adj"] - 1).sort_values(["cik", "year", "source"])
    return m.drop_duplicates(["cik", "year"])[["cik", "year", "px_ret"]]


def price_check(panel: pd.DataFrame, px_ret: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """For the audit only: how far filing-based outcomes sit from real prices, and the panel with real prices where
    we hold them. Same rows and same picks for a formula strategy: only the outcome of a row can change."""
    d = panel.assign(year=panel["as_of"].dt.year).merge(px_ret, on=["cik", "year"], how="left")
    has = d["px_ret"].notna() & (d["kind"] == "float") & (d["as_of"] >= FIRST_DECISION)
    gap = (d["ret"] + d["div_ret"] - d["px_ret"])[has]
    out = [{"year": int(y), "n": len(g), "of": int((d["year"] == y).sum()), "mean_gap": round(float(g.mean()), 4),
            "median_gap": round(float(g.median()), 4), "off_by_over_25pts": round(float((g.abs() > 0.25).mean()), 4),
            "over_50pts_too_high": int((g > 0.5).sum()), "over_50pts_too_low": int((g < -0.5).sum())}
           for y, g in gap.groupby(d["year"][has])]
    real = d.assign(ret=d["ret"].where(~has, d["px_ret"] - d["div_ret"]))
    return real.drop(columns=["year", "px_ret"]), out


def shares_check(old: pd.DataFrame, new: pd.DataFrame, px_ret: pd.DataFrame) -> dict:
    """For the audit of the June share count: are outcomes nearer the real June prices we hold? No strategy is looked at."""
    k = ["cik", "as_of"]
    m = old[[*k, "kind", "ret", "div_ret"]].merge(new[[*k, "kind", "ret"]], on=k, suffixes=("_old", "_new"))
    m = m[m["as_of"] >= FIRST_DECISION].assign(year=lambda d: d["as_of"].dt.year)
    out = {"rows": len(m)}
    for side in ("old", "new"):
        out[f"missing_{side}"] = int((m[f"kind_{side}"] == "missing").sum())
        out[f"at_cap_{side}"] = int((m[f"ret_{side}"] >= policy.CAP).sum())
    m = m[(m["kind_old"] == "float") & (m["kind_new"] == "float")].merge(px_ret, on=["cik", "year"])
    a, b = ((m[c] + m["div_ret"] - m["px_ret"]).abs() for c in ("ret_old", "ret_new"))
    moved = (m["ret_old"] - m["ret_new"]).abs() > 0.05
    def said(g):
        return {"n": len(g), "median_gap": round(float(g.median()), 4), "off_by_over_25pts": round(float((g > 0.25).mean()), 4),
                "off_by_over_100pts": int((g > 1).sum())} if len(g) else {"n": 0}
    return out | {"priced_old": said(a), "priced_new": said(b), "moved_old": said(a[moved]), "moved_new": said(b[moved]),
                  "moved_nearer": round(float((b < a)[moved].mean()), 4) if moved.any() else None}


def replay(spec: dict, panel: pd.DataFrame, tb: pd.Series, tries: int) -> dict:
    spec = check_spec(spec)
    if panel["as_of"].max() > LAST_DECISION:
        raise AssertionError("the locked years must not be loaded")
    rng = np.random.default_rng(0)
    years, prev, rand, book, picks = [], {}, [], [], []
    for i, t in enumerate(sorted(d for d in panel["as_of"].unique() if d >= FIRST_DECISION)):
        cohort = panel[panel["as_of"] == t]
        train = panel[(panel["as_of"] < t) & (panel["known_on"] <= t)]
        kept = cohort[cohort["cik"].isin(prev)]
        if i % spec["hold_years"] == 0 or kept.empty:
            h = pick(spec, cohort, train)
            if len(h) < 5:
                raise ValueError(f"only {len(h)} companies pass the filters in {t.year}")
            w = weights(spec, h)
        else:  # still holding: let winners run, and share out what was sold or has left the market
            h = kept
            w = h["cik"].map(prev)
            w = w / w.sum()
        book.append({"year": t.year, "held": h.assign(w=w)})
        s = policy.summarise_weighted(h, w, prev)
        prev = s["after"]
        got = h["ret"] + h["div_ret"]
        picks.append(pd.DataFrame({"year": t.year, "cik": h["cik"], "w": w, "full": got, "part": w * got, "kind": h["kind"]}))
        y = max(float(tb.loc[:t].iloc[-1]) / 100 - policy.SAFE_ETF_FEE, 0.0)
        spy = SPY[t.year]
        idx, safe = spec["index_share"], spec["safe_share"]
        full = (cohort["ret"] + cohort["div_ret"]).to_numpy()
        n = min(len(h), len(full))
        draw = rng.integers(0, len(full), size=(DRAWS, n))  # random baskets of the same size
        rand.append(full[draw].mean(axis=1) - policy.COST * s["traded"])
        years.append({"year": t.year, "total": (1 - idx - safe) * s["total"] + idx * spy + safe * y, "companies": s["total"],
                      "spy": spy, "average_company": float(full.mean()), "names": len(h), "traded": s["traded"],
                      "universe": len(cohort), "trained_on": len(train), "missing": int((h["kind"] == "missing").sum()),
                      "failed": int((h["kind"] == "distress").sum()), "top_weight": s["top"]})
    d = pd.DataFrame(years)
    ours, spy, avg, comp = (float(per_year(d[c].to_numpy())) for c in ("total", "spy", "average_company", "companies"))
    beat_random = float(np.mean(per_year(np.stack(rand)) < comp))
    need = 1 - LUCK / tries
    ahead = int((d["total"] > d["spy"]).sum())
    bar = {"beats the S&P 500": ours > spy, "beats the average company": ours > avg,
           f"ahead of the S&P 500 in {YEARS_AHEAD} of 8 years": ahead >= YEARS_AHEAD,
           "no year worse than -10%": float(d["total"].min()) >= WORST_YEAR,
           "too good to be luck, given every try so far": beat_random >= need}
    return {"n": spec["n"], "name": spec["name"], "verdict": "pass" if all(bar.values()) and len(d) == 8 else "fail",
            "rate": round(100 * ours, 1), "spy": round(100 * spy, 1), "average_company": round(100 * avg, 1),
            "companies_only": round(100 * comp, 1), "worst": round(100 * float(d["total"].min()), 1),
            "best": round(100 * float(d["total"].max()), 1),
            "years_ahead": ahead, "beat_random": round(beat_random, 4), "luck_bar": round(need, 4), "tries": tries,
            "bar": bar, "years": years, "concentration": concentration(pd.concat(picks), years),
            "holdings": pd.concat(picks)[["year", "cik", "w", "full", "kind"]].round(4).to_dict("records"), "book": book}


def price_list(held: dict[int, list[dict]], px_ret: pd.DataFrame) -> list[dict]:
    """For the audit only: companies any strategy held whose outcome no real price has checked, most used first.

    held: strategy number -> its holdings (year, cik). Says which prices would settle the most, whatever they show:
    it never looks at how a holding did, so it can't favour prices that help a strategy."""
    h = pd.concat([pd.DataFrame(v)[["year", "cik"]].assign(n=k) for k, v in held.items()], ignore_index=True)
    m = h.merge(px_ret[["cik", "year"]].drop_duplicates(), on=["cik", "year"], how="left", indicator=True)
    m = m[m["_merge"] == "left_only"]
    g = m.groupby("cik").agg(holdings=("n", "size"), strategies=("n", "nunique"), first=("year", "min"), last=("year", "max"))
    g = g.reset_index().sort_values(["holdings", "strategies", "cik"], ascending=[False, False, True])
    return [{k: int(v) for k, v in r.items()} for r in g.to_dict("records")]


def all_specs(folder: str = "strategies") -> list[dict]:
    files = sorted(f for f in pathlib.Path(folder).glob("[0-9]*.json") if not f.name.endswith(".result.json"))
    return [check_spec(json.loads(f.read_text())) for f in files]


def accounts_age(panel: pd.DataFrame) -> list[dict]:
    """For the audit: how old the accounts behind each decision are. Every company here has a December or January year
    end, so in June the last finished year is t.year - 1 (a January end carries the decision year itself)."""
    d = panel[panel["as_of"] >= FIRST_DECISION]
    old = d["fiscal_year"] < d["as_of"].dt.year - 1
    return [{"year": int(y), "companies": len(g), "accounts_out_of_date": round(float(old[g.index].mean()), 3)}
            for y, g in d.groupby(d["as_of"].dt.year)]


def rejudge(specs: list[dict], recorded: pd.DataFrame, fresh: pd.DataFrame, tb: pd.Series, tries: int) -> list[dict]:
    """For the audit of a data fix, not new tries: every written-down strategy on the recorded and the corrected data."""
    out = []
    for s in specs:
        row = {"n": s["n"], "name": s["name"]}
        for k, p in (("recorded", recorded), ("fresh", fresh)):
            r = replay(s, p, tb, tries)
            row[k] = {x: r[x] for x in ("rate", "average_company", "worst", "years_ahead", "beat_random", "verdict")}
            row[k]["years"] = [round(y["total"], 3) for y in r["years"]]
        out.append(row)
    return out


def holdings_audit(book: list[dict], comp: pd.DataFrame, prices: dict) -> list[dict]:
    """For the audit: every holding with its outcome, the real June-to-June return where we hold both prices (none
    after June 2021), and the figures it was picked on."""
    out = []
    for b in book:
        y = b["year"]
        for r in b["held"].to_dict("records"):
            a, z = prices.get((int(r["cik"]), y)), prices.get((int(r["cik"]), y + 1)) if y < 2021 else None
            nums = {k: None if pd.isna(r[k]) else round(float(r[k]), 4) for k in
                    ("w", "ret", "div_ret", "sbc_to_rev", "earnings_yield", "fcf_yield", "log_float", "months_since_filing")}
            name = str(comp["name"].get(r["cik"], ""))
            out.append({"year": y, "cik": int(r["cik"]), "name": name, "kind": r["kind"], **nums,
                        "real": round(z / a - 1, 4) if a and z else None})
    return out


def missing_outcomes(panel: pd.DataFrame, delisted: set[int], names: dict) -> dict:
    """For the audit, counts only: why the lab found no outcome for a company, and whether it is still listed.

    just_outside is a cover value 32 to 45 days from the June it is needed for (the lab looks within 31);
    other_date is one up to 200 days away; no_cover means nothing nearer. Never looks at a return."""
    d = panel[(panel["as_of"] >= FIRST_DECISION) & (panel["kind"] == "missing")]
    end, days = d["why_missing"].str[0], d["why_missing"].str[1].abs()
    size = np.select([end == "units", days <= 45, days <= 200], ["units", "just_outside", "other_date"], "no_cover")
    d = d.assign(year=d["as_of"].dt.year, end=end, size=size, listed=~d["cik"].isin(delisted))
    of = panel.groupby(panel["as_of"].dt.year).size()
    years = [{"year": int(y), "companies": int(of[y]), "missing": len(g), "still_listed": int(g["listed"].sum()),
              "listed_reasons": {f"{a} {b}": int(n) for (a, b), n in g[g["listed"]].groupby(["end", "size"]).size().items()}}
             for y, g in d.groupby("year")]
    big = d[d["listed"]].sort_values("log_float", ascending=False).groupby("year").head(12)
    return {"years": years, "largest_listed": [[r.year, int(r.cik), str(names.get(r.cik, "")), *r.why_missing]
                                               for r in big.sort_values("year").itertuples()]}


def speed_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit, counts only: how many companies filing_speed covers, split by whether they have left the market."""
    out, gone = [], panel["cik"].isin(delisted)
    for t, c in panel[panel["as_of"] >= FIRST_DECISION].groupby("as_of"):
        row = {"year": int(t.year), "companies": len(c)}
        for f in ("days_to_file", "days_to_file_change"):
            has, g = c[f].notna(), gone.loc[c.index]
            row[f] = {"covered": round(float(has.mean()), 3), "left_market": round(float(has[g].mean()), 3),
                      "still_listed": round(float(has[~g].mean()), 3), "below_zero": int((c[f] < 0).sum()),
                      "p10_p50_p90": [round(float(v), 1) for v in c[f].quantile([0.1, 0.5, 0.9])]}
        row["size_rank_corr"] = round(float(c["days_to_file"].corr(c["log_float"], method="spearman")), 3)
        row["change_size_rank_corr"] = round(float(c["days_to_file_change"].corr(c["log_float"], method="spearman")), 3)
        out.append(row)
    return out


def research_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: is what companies say they spend on research fit for a strategy? Counts only, no returns.

    gap_same_industry compares, inside each industry, how often companies that later left the market and those still
    listed state a figure, weighted by the industry's size: a wide gap would give survivors away. kept is how many of
    last June's companies with a figure still have one. like_share_pay is the rank correlation with pay in shares."""
    d = panel[panel["as_of"] >= FIRST_DECISION].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d["research_to_value"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        by = g.groupby(["industry", "left"])["has"].agg(["mean", "size"]).unstack()
        both = by.dropna()
        w = both["size"].sum(axis=1)
        gap = float(((both[("mean", False)] - both[("mean", True)]) * w).sum() / w.sum()) if len(both) else np.nan
        some, still = g[g["research_to_value"] > 0], g[g["cik"].isin(prev)]
        rows.append({"year": int(y), "companies": len(g), "stated": round(float(g["has"].mean()), 3),
                     "stated_listed": round(float(g.loc[~g["left"], "has"].mean()), 3),
                     "stated_left": round(float(g.loc[g["left"], "has"].mean()), 3), "gap_same_industry": round(gap, 3),
                     "spends_and_spare_cash": int((some["fcf"] > 0).sum()),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "over_whole_value": int((g["research_to_value"] > 1).sum()),
                     **{k: round(float(some["research_to_value"].corr(some[f], method="spearman")), 2) for k, f in
                        (("like_share_pay", "sbc_to_rev"), ("like_size", "log_float"), ("like_profit", "earnings_yield"))},
                     "industries": some["industry"].value_counts(normalize=True).round(2).head(4).to_dict()})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def paid_ahead_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: is money customers paid in advance fit for a strategy? Counts only, no returns.

    Read as research_check, for the rise in the year. up is the share of stated rises above zero: a jump for June 2019
    alone would mean the 2018 change of sales rules is being read as growth."""
    d = panel[panel["as_of"] >= FIRST_DECISION].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d["paid_ahead_rise"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        by = g.groupby(["industry", "left"])["has"].agg(["mean", "size"]).unstack().dropna()
        w = by["size"].sum(axis=1)
        gap = float(((by[("mean", False)] - by[("mean", True)]) * w).sum() / w.sum()) if len(by) else np.nan
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        rows.append({"year": int(y), "companies": len(g), "stated": round(float(g["has"].mean()), 3),
                     "level_stated": round(float(g["paid_ahead_to_rev"].notna().mean()), 3), "gap_same_industry": round(gap, 3),
                     "rising_and_spare_cash": int(((some["paid_ahead_rise"] > 0) & (some["fcf"] > 0)).sum()),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "up": round(float((some["paid_ahead_rise"] > 0).mean()), 3),
                     "over_a_years_sales": int((some["paid_ahead_to_rev"] > 1).sum()),
                     "p10_p50_p90": [round(float(v), 4) for v in some["paid_ahead_rise"].quantile([0.1, 0.5, 0.9])],
                     **{k: round(float(some["paid_ahead_rise"].corr(some[f], method="spearman")), 2) for k, f in
                        (("like_share_pay", "sbc_to_rev"), ("like_sales_growth", "rev_growth"), ("like_size", "log_float"))},
                     "industries": some["industry"].value_counts(normalize=True).round(2).head(4).to_dict()})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def tax_paid_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: is tax paid over reported profit fit for a strategy? Counts only, no returns.

    The column sic3 is the three-digit industry code. of_profitable is the share of companies with a profit that state
    a figure. kept is how many of last June's profitable companies with a figure, and still with a profit, have one."""
    d = panel[panel["as_of"] >= FIRST_DECISION].assign(year=lambda x: x["as_of"].dt.year)
    d = d[d["earnings_yield"] > 0]  # the figure needs a profit, so everyone else is blank by design
    d = d.assign(left=d["cik"].isin(delisted), has=d["tax_paid_to_profit"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        rows.append({"year": int(y), "profitable": len(g), "of_profitable": round(float(g["has"].mean()), 3),
                     "gap_sic3": stated_gap(g, "sic3"), "with_spare_cash": int((some["fcf"] > 0).sum()),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "over_1": int((some["tax_paid_to_profit"] > 1).sum()),
                     "refunds": int((some["tax_paid_to_profit"] < 0).sum()),
                     "p10_p50_p90": [round(float(v), 3) for v in some["tax_paid_to_profit"].quantile([0.1, 0.5, 0.9])],
                     "like": {k: round(float(some["tax_paid_to_profit"].corr(some[k], method="spearman")), 2) for k in
                              ("roic", "earnings_yield", "fcf_to_net_income", "sbc_to_rev", "log_float")},
                     "industries": some["industry"].value_counts(normalize=True).round(2).head(4).to_dict()})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def overhead_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: are selling and head office costs over public value fit for a strategy? Counts only, no
    returns. panel: companies with spare cash, with their three-digit industry code in sic3. top30: what the idea,
    judged within industries, would hold."""
    d = panel[(panel["as_of"] >= FIRST_DECISION) & (panel["fcf"] > 0)].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d["overhead_to_value"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        rank = some.assign(r=some.groupby("industry")["overhead_to_value"].rank(pct=True))
        top = rank.sort_values(["r", "cik"], ascending=[False, True]).head(30)
        rows.append({"year": int(y), "companies": len(g), "with_figure": len(some), "gap_sic3": stated_gap(g, "sic3"),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "over_whole_value": int((some["overhead_to_value"] > 1).sum()),
                     "p10_p50_p90": [round(float(v), 3) for v in some["overhead_to_value"].quantile([0.1, 0.5, 0.9])],
                     "like": {k: round(float(some["overhead_to_value"].corr(some[k], method="spearman")), 2) for k in
                              ("fcf_yield", "earnings_yield", "log_float", "roic", "gross_to_capital", "sbc_to_rev",
                               "research_to_value")},
                     "top30_industries": top["industry"].value_counts().to_dict(),
                     "top30_middle_log_float": round(float(top["log_float"].median()), 2),
                     "top30_loss_making": int((top["earnings_yield"] < 0).sum())})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def rivals_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: is the growth of rivals' capital fit for a strategy? Counts only, no returns.

    panel: good companies with spare cash, with their three-digit industry code in sic3. top30: what the idea would hold."""
    d = panel[panel["as_of"] >= FIRST_DECISION].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d["rivals_capital_growth"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        top = some.sort_values(["rivals_capital_growth", "cik"]).head(30)
        share = {side: round(float(g.loc[g["left"] == v, "has"].mean()), 3) for side, v in (("left", True), ("listed", False))}
        rows.append({"year": int(y), "companies": len(g), "with_figure": len(some), "stated": share,
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "p10_p50_p90": [round(float(v), 3) for v in some["rivals_capital_growth"].quantile([0.1, 0.5, 0.9])],
                     "like": {k: round(float(some["rivals_capital_growth"].corr(some[k], method="spearman")), 2) for k in
                              ("capital_growth", "rev_growth", "roic", "log_float", "earnings_yield", "sbc_to_rev",
                               "gross_to_capital")},
                     "top30_codes": top["sic3"].value_counts().to_dict(),
                     "top30_industries": top["industry"].value_counts().to_dict()})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def tax_doubt_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: is the easing of managers' doubt about their tax credits fit for a strategy? Counts only, no
    returns. panel: companies with spare cash, with their three-digit industry code in sic3. top30: what the idea would
    hold. eased_5 is how many eased by at least 5 points of their credits."""
    d = panel[(panel["as_of"] >= FIRST_DECISION) & (panel["fcf"] > 0)].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d["tax_doubt_eased"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        top = some.sort_values(["tax_doubt_eased", "cik"], ascending=[False, True]).head(30)
        rows.append({"year": int(y), "companies": len(g), "with_figure": len(some), "gap_sic3": stated_gap(g, "sic3"),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "eased_5": int((some["tax_doubt_eased"] >= 0.05).sum()),
                     "p10_p50_p90": [round(float(v), 3) for v in some["tax_doubt_eased"].quantile([0.1, 0.5, 0.9])],
                     "like": {k: round(float(some["tax_doubt_eased"].corr(some[k], method="spearman")), 2) for k in
                              ("loss_years_5", "earnings_yield", "roic", "op_margin_change", "rev_growth", "log_float",
                               "sbc_to_rev", "gross_to_capital")},
                     "top30_least": round(float(top["tax_doubt_eased"].min()), 3),
                     "top30_codes": top["sic3"].value_counts().to_dict(),
                     "top30_industries": top["industry"].value_counts().to_dict(),
                     "top30_loss_making": int((top["earnings_yield"] < 0).sum())})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def figure_check(panel: pd.DataFrame, delisted: set[int], figure: str, like: tuple[str, ...],
                 within_industry: bool = False) -> list[dict]:
    """For the audit only: is one lab figure fit for a strategy that holds the 30 highest? Counts only, no returns.

    panel: companies with spare cash are kept, with their three-digit industry code in sic3. like: the rank correlation
    with each of these. top30: what the idea would hold, ranked against its own industry with within_industry."""
    d = panel[(panel["as_of"] >= FIRST_DECISION) & (panel["fcf"] > 0)].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d[figure].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        rank = (some.groupby("industry") if within_industry else some)[figure].rank(pct=True)
        top = some.assign(r=rank).sort_values(["r", "cik"], ascending=[False, True]).head(30)
        rows.append({"year": int(y), "companies": len(g), "with_figure": len(some), "gap_sic3": stated_gap(g, "sic3"),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "above_0": round(float((some[figure] > 0).mean()), 3),
                     "p10_p50_p90": [round(float(v), 4) for v in some[figure].quantile([0.1, 0.5, 0.9])],
                     "like": {k: round(float(some[figure].corr(some[k], method="spearman")), 2) for k in like},
                     "top30_least": round(float(top[figure].min()), 4),
                     "top30_codes": top["sic3"].value_counts().to_dict(),
                     "top30_industries": top["industry"].value_counts().to_dict(),
                     "top30_middle_log_float": round(float(top["log_float"].median()), 2),
                     "top30_loss_making": int((top["earnings_yield"] < 0).sum())})
        prev = set(g.loc[g["has"], "cik"])
    return rows


QUARTER_LIKE = ("earnings_yield", "fcf_yield", "op_margin_change", "rev_growth", "rev_growth_change", "capital_growth", "roic",
                "past_return", "log_float", "sbc_to_rev", "gross_to_capital", "tax_doubt_eased")
WORN_LIKE = (*QUARTER_LIKE, "quarter_profit_rise", "loss_years_5", "net_debt_to_op", "years_of_history", "overhead_to_value",
             "research_to_value")


def wording_check(panel: pd.DataFrame, delisted: set[int]) -> list[dict]:
    """For the audit only: is the change in a report's wording fit for a strategy? Counts only, no returns.

    panel: companies with spare cash that were read, with their three-digit industry code in sic3."""
    d = panel[panel["as_of"] >= FIRST_DECISION].assign(year=lambda x: x["as_of"].dt.year)
    d = d.assign(left=d["cik"].isin(delisted), has=d["wording_same"].notna())
    rows, prev = [], set()
    for y, g in d.groupby("year"):
        some, still = g[g["has"]], g[g["cik"].isin(prev)]
        top = some.sort_values(["wording_same", "cik"], ascending=[False, True]).head(30)
        rows.append({"year": int(y), "companies": len(g), "with_figure": len(some), "gap_sic3": stated_gap(g, "sic3"),
                     "kept": round(float(still["has"].mean()), 3) if len(still) else None,
                     "p1_p10_p50_p90": [round(float(v), 4) for v in some["wording_same"].quantile([0.01, 0.1, 0.5, 0.9])],
                     "like": {k: round(float(some["wording_same"].corr(some[k], method="spearman")), 2) for k in
                              ("report_words", "roic", "loss_years_5", "net_debt_to_op", "sbc_to_rev", "rev_growth",
                               "log_float")},
                     "top30_lowest": round(float(top["wording_same"].min()), 4),
                     "top30_industries": top["industry"].value_counts().head(4).to_dict()})
        prev = set(g.loc[g["has"], "cik"])
    return rows


def stated_gap(g: pd.DataFrame, by: str) -> list[float]:
    """For the audit, counts only: how much more often still-listed companies state a figure than those that left, inside
    each group of column by, weighted by the group's size, with its standard error in points of a share."""
    c = g.groupby([by, "left"])["has"].agg(["mean", "size"]).unstack().dropna()
    w = c["size"].sum(axis=1) / c["size"].to_numpy().sum()
    gap = ((c[("mean", False)] - c[("mean", True)]) * w).sum()
    var = sum(c[("mean", k)] * (1 - c[("mean", k)]) / c[("size", k)] for k in (False, True))
    return [round(float(gap), 3), round(float((var * w**2).sum() ** 0.5), 3)]


def why_lost(facts: dict, year_end: pd.Timestamp, by: pd.Timestamp) -> tuple[str, list[str]]:
    """For the audit, tags only: what became of a figure on money paid in advance in the report on year_end, filed by by.

    no_year_before: a tag the lab reads holds this year end, but not the one before. other_tag: only a tag the lab does
    not read holds it. nothing: no such tag at all."""
    found: dict[str, set[bool]] = {}
    for tag, node in facts.get("facts", {}).get("us-gaap", {}).items():
        if not re.match(r"ContractWithCustomerLiab|Deferred(Revenue|Income(?!Tax))|Customer(Advances|Deposits)", tag):
            continue
        for p in node.get("units", {}).get("USD", []):
            if str(p.get("form", "")).startswith("10-K") and "start" not in p and pd.Timestamp(p["filed"]) <= by:
                off = (year_end - pd.Timestamp(p["end"])).days
                if off == 0 or 350 <= off <= 380 and pd.Timestamp(p["filed"]) > year_end:
                    found.setdefault(tag, set()).add(off == 0)
    now = sorted(t for t, ends in found.items() if True in ends)
    if any(t in policy.PAID_AHEAD_TAGS for t in now):
        return "no_year_before", now
    return ("other_tag" if now else "nothing"), now


def why_not_worn(facts: dict, year_end: pd.Timestamp, by: pd.Timestamp) -> tuple[str, list[str]]:
    """For the audit, tags only: why a company has no equipment_worn for the year that ended on year_end, from what it had
    filed by then. one_side: it states the cost or what is left, not what is written off. other_tag: what is written off is
    there under a name the lab does not read. never a value."""
    found = set()
    for tag, node in facts.get("facts", {}).get("us-gaap", {}).items():
        if re.search(r"Accumulated(Depreciation|Depletion)|^PropertyPlantAndEquipment(Gross|Net)$|AndAccumulatedDepreciation", tag):
            found |= {tag for p in node.get("units", {}).get("USD", []) if str(p.get("form", "")).startswith("10-K")
                      and "start" not in p and p["end"] == str(year_end.date()) and pd.Timestamp(p["filed"]) <= by}
    other = sorted(t for t in found if t not in (policy.WORN_TAG, policy.COST_TAG, policy.LEFT_TAG))
    if policy.WORN_TAG in found:
        return "slip_or_no_cost", other
    return ("other_tag" if other else "one_side" if found else "nothing"), other


def bankruptcy_check(panel: pd.DataFrame, events: pd.DataFrame, names: dict) -> dict:
    """For the audit, dates and item numbers only: whose old shares the rule calls cancelled, and every other company-year
    with a bankruptcy report near it, so both kinds of mistake can be read by name. Never looks at a return."""
    by, out = dict(tuple(events.groupby("cik"))), {"cancelled": [], "not_cancelled": [], "left_market": 0}
    for r in panel[(panel["as_of"] >= FIRST_DECISION) & panel["cik"].isin(by)].itertuples():
        e, t = by[r.cik], r.as_of
        near = e[(e["filed"] > t - bankruptcy.COURT) & (e["filed"] <= t + pd.DateOffset(months=13))]
        if not near["items"].map(lambda i: "1.03" in i).any():
            continue
        if r.kind not in ("float", "missing"):
            out["left_market"] += 1
            continue
        day = bankruptcy.cancelled_on(e, t, r.new_books_known)
        row = [int(t.year), int(r.cik), str(names.get(r.cik, "")), None if day is None else str(day.date()),
               [[str(d.date()), " ".join(sorted(i))] for d, i in zip(near["filed"], near["items"], strict=True)]]
        out["not_cancelled" if day is None else "cancelled"].append(row)
    return out


def dates_check(old: pd.DataFrame, new: pd.DataFrame, px_ret: pd.DataFrame, delisted: set[int]) -> dict:
    """For the audit of the cover-date fix: what it fills, and whether the outcomes it fills agree with the real June
    prices we hold as well as the outcomes we already had do. No strategy's picks or returns are looked at."""
    k = ["cik", "as_of"]
    m = old[[*k, "kind"]].merge(new[[*k, "kind", "ret", "div_ret"]], on=k, how="outer", suffixes=("_old", "_new"))
    m = m[m["as_of"] >= FIRST_DECISION]
    m = m.assign(year=m["as_of"].dt.year, listed=~m["cik"].isin(delisted)).merge(px_ret, on=["cik", "year"], how="left")
    gap = (m["ret"] + m["div_ret"] - m["px_ret"]).abs()
    was, now = m["kind_old"], m["kind_new"]
    groups = {"had_before": (was == "float") & (now == "float"), "filled": (was == "missing") & (now == "float"),
              "joined_the_test": was.isna() & (now == "float")}
    out = {"years": [{"year": int(y), "missing_before": int((g["kind_old"] == "missing").sum()),
                      "missing_after": int((g["kind_new"] == "missing").sum()),
                      "listed_before": int((g["listed"] & (g["kind_old"] == "missing")).sum()),
                      "listed_after": int((g["listed"] & (g["kind_new"] == "missing")).sum()),
                      "joined": int(g["kind_old"].isna().sum()), "left": int(g["kind_new"].isna().sum())}
                     for y, g in m.groupby("year")]}
    for name, w in groups.items():
        g = gap[w].dropna()
        out[name] = {"rows": int(w.sum()), "with_price": len(g), "median_gap": round(float(g.median()), 4) if len(g) else None,
                     "off_by_over_25pts": round(float((g > 0.25).mean()), 4) if len(g) else None}
    return out


def cover_dates(cik: int) -> list[list]:
    """For the audit: every public-value date a company's yearly reports state, to June 2021's report, and whether the
    same report gives a share count (without one the lab can't use it). Dates and forms only."""
    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    got = {}
    for tag in ("EntityPublicFloat", "EntityCommonStockSharesOutstanding"):
        r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/{tag}.json",
                         headers={"User-Agent": ua}, timeout=60)
        r.raise_for_status()
        got[tag] = [p for ps in r.json()["units"].values() for p in ps]
    counted = {p["accn"] for p in got["EntityCommonStockSharesOutstanding"]}
    return [[p["end"], p["filed"], p["form"], p["accn"] in counted]
            for p in got["EntityPublicFloat"] if p["filed"] < "2022-07-01"]


def main() -> None:
    from . import db, trades

    stem = pathlib.Path(sys.argv[1]).stem
    conn = db.connect()
    conn.read_only = True
    if stem == "accounts-check":  # branch strategy/accounts-check: figures only, no strategy
        print("ACCOUNTS_CHECK " + policy.compare_accounts(conn).round(4).to_json(orient="records"))
        return
    if stem == "june-shares":  # branch strategy/june-shares: audit of a data fix, no new strategy is tested
        specs = [s for s in all_specs() if s["n"] == 3 or any(pathlib.Path("strategies").glob(f"{s['n']:04d}-*.result.json"))]
        old, tb, _, _, _ = policy.load(conn, LAST_DECISION, fix_shares=False)
        new, _, _, _, _ = policy.load(conn, LAST_DECISION)
        print("SHARES_CHECK " + json.dumps(shares_check(old, new, price_returns(june_prices(conn)))), flush=True)
        old, new = add_lab_fields(old, specs), add_lab_fields(new, specs)
        for row in rejudge(specs, old, new, tb, max(s["n"] for s in specs)):
            print("REJUDGE " + json.dumps(row, default=float), flush=True)
        return
    if stem == "rejudge":  # branch strategy/rejudge: no new strategy is tested
        specs = all_specs()
        recorded, tb, _, _, _ = policy.load(conn, LAST_DECISION, fix_units=False)
        fresh, _, _, _, _ = policy.load(conn, LAST_DECISION, reparse=True)
        m = recorded.merge(fresh, on=["cik", "as_of"], how="left", suffixes=("", "_new"))
        m = m[m["as_of"] >= FIRST_DECISION]
        wrong = m[m["log_float_new"].isna() | (m["log_float"] - m["log_float_new"] > 1)]
        gone = int(wrong["log_float_new"].isna().sum())  # out of the test: too small once the units are right
        print("UNITS " + json.dumps({"rows": len(m), "wrong_size": len(wrong), "gone": gone,
                                     "by_year": wrong["as_of"].dt.year.value_counts().sort_index().to_dict()}))
        print("GIANTS " + json.dumps(fresh[fresh["log_float"] > 11.7][["cik", "as_of", "log_float"]].astype(str).values.tolist()))
        print("ACCOUNTS_AGE " + json.dumps({"recorded": accounts_age(recorded), "fresh": accounts_age(fresh)}))
        for row in rejudge(specs, recorded, fresh, tb, max(s["n"] for s in specs)):
            print("REJUDGE " + json.dumps(row, default=float), flush=True)
        return
    if stem.startswith("holdings-"):  # branch strategy/holdings-29-23: audit, no new strategy
        fresh, tb, comp, _, _ = policy.load(conn, LAST_DECISION, reparse=True)
        for n in stem.split("-")[1:]:
            f = next(f for f in pathlib.Path("strategies").glob(f"{int(n):04d}-*.json") if not f.name.endswith(".result.json"))
            book = replay(json.loads(f.read_text()), fresh, tb, int(n))["book"]
            print(f"HOLDINGS {n} " + json.dumps(holdings_audit(book, comp, trades.june_prices(conn))))
        return
    if stem == "price-list":  # branch strategy/price-list: no strategy is tested
        panel, tb, comp, _, _ = policy.load(conn, LAST_DECISION)
        panel = add_lab_fields(panel, all_specs())
        held = {s["n"]: replay(s, panel, tb, s["n"])["holdings"] for s in all_specs()}
        rows = price_list(held, price_returns(june_prices(conn)))
        print("PRICE_LIST " + json.dumps([[r["cik"], str(comp["name"].get(r["cik"], "")), r["holdings"], r["strategies"],
                                           r["first"], r["last"]] for r in rows]))
        return
    if stem == "cover-dates":  # branch strategy/cover-dates: audit of a data fix, no new strategy is tested
        specs = [s for s in all_specs() if s["n"] == 3 or any(pathlib.Path("strategies").glob(f"{s['n']:04d}-*.result.json"))]
        old, tb, _, _, _ = policy.load(conn, LAST_DECISION, fix_dates=False)
        new, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        print("DATES_CHECK " + json.dumps(dates_check(old, new, price_returns(june_prices(conn)), gone)), flush=True)
        old, new = add_lab_fields(old, specs), add_lab_fields(new, specs)
        for row in rejudge(specs, old, new, tb, max(s["n"] for s in specs)):
            print("REJUDGE " + json.dumps(row, default=float), flush=True)
        return
    if stem == "no-funds":  # branch strategy/no-funds: audit of a data fix, no new strategy is tested
        specs = [s for s in all_specs() if s["n"] == 3 or any(pathlib.Path("strategies").glob(f"{s['n']:04d}-*.result.json"))]
        panel, tb, comp, _, _ = policy.load(conn, LAST_DECISION)
        old = add_lab_fields(panel, specs, keep_funds=True)
        gone = old[old["sic"] == sec_industry.FUNDS]
        names = [[int(c), str(comp["name"].get(c, "")), len(g)] for c, g in gone.groupby("cik")]
        print("FUNDS " + json.dumps(names), flush=True)
        print("FUNDS_BY_YEAR " + json.dumps(gone["as_of"].dt.year.value_counts().sort_index().to_dict()), flush=True)
        for row in rejudge(specs, old, without_funds(old), tb, max(s["n"] for s in specs)):
            print("REJUDGE " + json.dumps(row, default=float), flush=True)
        return
    if stem == "bankruptcy-check":  # branch strategy/bankruptcy-check: audit of a data fix, no new strategy is tested
        specs = [s for s in all_specs() if s["n"] == 3 or any(pathlib.Path("strategies").glob(f"{s['n']:04d}-*.result.json"))]
        panel, tb, comp, _, _ = policy.load(conn, LAST_DECISION)
        old = add_lab_fields(panel, specs, fix_cancelled=False)
        with sec_industry.bulk() as path:
            events = bankruptcy.read_bulk(path, old["cik"].unique())
        found = bankruptcy_check(old.drop(columns=["ret", "div_ret"]), events, comp["name"].to_dict())
        print("BANKRUPTCY_COUNTS " + json.dumps({k: v if isinstance(v, int) else len(v) for k, v in found.items()}))
        for k in ("cancelled", "not_cancelled"):
            for row in found[k]:
                print(f"BANKRUPTCY {k} " + json.dumps(row), flush=True)
        for row in rejudge(specs, old, bankruptcy.put_right(old, events), tb, max(s["n"] for s in specs)):
            print("REJUDGE " + json.dumps(row, default=float), flush=True)
        return
    if stem == "missing-check":  # branch strategy/missing-check: dates and counts only, no strategy is tested
        panel, _, comp, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        found = missing_outcomes(panel, gone, comp["name"].to_dict())
        print("MISSING_CHECK " + json.dumps(found))
        print("SPEED_CHECK " + json.dumps(speed_check(panel, gone)))
        for cik in dict.fromkeys(r[1] for r in found["largest_listed"][:40]):
            print("COVER_DATES " + json.dumps([cik, cover_dates(cik)]))
        return
    if stem == "research-check":  # branch strategy/research-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        for row in research_check(add_lab_fields(panel, []), gone):
            print("RESEARCH_CHECK " + json.dumps(row))
        return
    if stem == "paid-ahead-check":  # branch strategy/paid-ahead-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        for row in paid_ahead_check(add_lab_fields(panel, []), gone):
            print("PAID_AHEAD_CHECK " + json.dumps(row))
        d = panel[panel["as_of"] >= FIRST_DECISION]
        code = d["cik"].map(sec_industry.load(d["cik"].unique(), codes=True))
        d = d.assign(year=d["as_of"].dt.year, left=d["cik"].isin(gone), has=d["paid_ahead_rise"].notna(),
                     sic3=code.str.zfill(4).str[:3])
        for y, g in d.groupby("year"):  # condition (b) is read here, inside three-digit industry codes
            print("STATED_GAP " + json.dumps({"year": int(y), "sic3": stated_gap(g, "sic3")}))
        return
    if stem == "tax-paid-check":  # branch strategy/tax-paid-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        panel = add_lab_fields(panel, [])
        code = panel["cik"].map(sec_industry.load(panel["cik"].unique(), codes=True))
        for row in tax_paid_check(panel.assign(sic3=code.str.zfill(4).str[:3]), gone):
            print("TAX_PAID_CHECK " + json.dumps(row))
        return
    if stem == "overhead-check":  # branch strategy/overhead-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        # Results are dropped here, before anything is read, so this check cannot look at one.
        panel = add_lab_fields(panel.drop(columns=["ret", "div_ret", "kind"]), [])
        code = panel["cik"].map(sec_industry.load(panel["cik"].unique(), codes=True))
        for row in overhead_check(panel.assign(sic3=code.str.zfill(4).str[:3]), gone):
            print("OVERHEAD_CHECK " + json.dumps(row))
        return
    if stem == "rivals-check":  # branch strategy/rivals-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        # Results are dropped here, before anything is read, so this check cannot look at one.
        panel = add_rivals(add_lab_fields(panel.drop(columns=["ret", "div_ret", "kind"]), []))
        good = panel[(panel["fcf"] > 0) & (panel["roic"] > panel.groupby("as_of")["roic"].transform("median"))]
        for row in rivals_check(good.assign(sic3=good["sic"].astype(str).str.zfill(4).str[:3]), gone):
            print("RIVALS_CHECK " + json.dumps(row))
        return
    if stem == "tax-doubt-check":  # branch strategy/tax-doubt-check: counts only, no strategy is tested
        panel, _, comp, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        # Results are dropped here, before anything is read, so this check cannot look at one.
        panel = add_lab_fields(panel.drop(columns=["ret", "div_ret", "kind"]), [])
        panel = panel.assign(sic3=panel["sic"].fillna("").astype(str).str.zfill(4).str[:3])
        for row in tax_doubt_check(panel, gone):
            print("TAX_DOUBT_CHECK " + json.dumps(row))
        good = panel[(panel["as_of"] >= FIRST_DECISION) & (panel["fcf"] > 0) & panel["tax_doubt_eased"].notna()]
        for t, g in good.groupby("as_of"):  # names, so the figure can be checked against the reports themselves
            top = g.sort_values(["tax_doubt_eased", "cik"], ascending=[False, True]).head(30)
            print("TAX_DOUBT_TOP " + json.dumps([t.year, [[int(c), str(comp["name"].get(c, "")), round(float(v), 3)]
                                                         for c, v in zip(top["cik"], top["tax_doubt_eased"], strict=True)]]))
        return
    if stem == "newest-quarter-check":  # branch strategy/newest-quarter-check: counts only, no strategy is tested
        panel, _, comp, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        # Results are dropped here, before anything is read, so this check cannot look at one.
        panel = add_lab_fields(panel.drop(columns=["ret", "div_ret", "kind"]), [])
        panel = panel.assign(sic3=panel["sic"].fillna("").astype(str).str.zfill(4).str[:3])
        for row in figure_check(panel, gone, "quarter_profit_rise", QUARTER_LIKE):
            print("QUARTER_CHECK " + json.dumps(row))
        good = panel[(panel["as_of"] >= FIRST_DECISION) & (panel["fcf"] > 0) & panel["quarter_profit_rise"].notna()]
        for t, g in good.groupby("as_of"):  # names, so the figure can be checked against the reports themselves
            top = g.sort_values(["quarter_profit_rise", "cik"], ascending=[False, True]).head(30)
            print("QUARTER_TOP " + json.dumps([t.year, [[int(c), str(comp["name"].get(c, "")), round(float(v), 3)]
                                                       for c, v in zip(top["cik"], top["quarter_profit_rise"], strict=True)]]))
        return
    if stem == "worn-equipment-check":  # branch strategy/worn-equipment-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        # Results are dropped here, before anything is read, so this check cannot look at one.
        panel = add_lab_fields(panel.drop(columns=["ret", "div_ret", "kind"]), [])
        panel = panel.assign(sic3=panel["sic"].fillna("").astype(str).str.zfill(4).str[:3])
        for row in figure_check(panel, gone, "equipment_worn", WORN_LIKE, within_industry=True):
            print("WORN_CHECK " + json.dumps(row))
        return
    if stem == "worn-equipment-why":  # branch strategy/worn-equipment-why: counts and tag names only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        panel = add_lab_fields(panel.drop(columns=["ret", "div_ret", "kind"]), [])
        d = panel[panel["as_of"].isin(pd.to_datetime(["2015-06-30", "2016-06-30", "2020-06-30"])) & (panel["fcf"] > 0)
                  & panel["equipment_worn"].isna()]
        fund = dataset._read(conn, f"select cik, period_end, filed_on from {config.SCHEMA}.fundamentals")
        fund = fund.assign(period_end=pd.to_datetime(fund["period_end"]), filed_on=pd.to_datetime(fund["filed_on"]))
        out = []
        for cik, g in d.groupby("cik"):
            facts, own = sec.fetch_company_facts(int(cik)), fund[fund["cik"] == cik]
            for r in g.itertuples():
                end = own.loc[own["filed_on"] <= r.as_of, "period_end"].max()
                out.append((r.as_of.year, "left" if cik in gone else "listed", r.industry, *why_not_worn(facts, end, r.as_of)))
        w = pd.DataFrame(out, columns=["year", "side", "industry", "why", "tags"])
        for (y, side), g in w.groupby(["year", "side"]):
            size = int(((panel["as_of"].dt.year == y) & (panel["fcf"] > 0) & (panel["cik"].isin(gone) == (side == "left"))).sum())
            print("WORN_WHY " + json.dumps({"year": int(y), "side": side, "of": size, "blank": len(g),
                                            "why": g["why"].value_counts().to_dict(),
                                            "industries": g["industry"].value_counts().to_dict(),
                                            "tags": Counter(t for ts in g["tags"] for t in ts).most_common(8)}))
        return
    if stem.startswith("report-wording-check"):  # that branch, or -2019 to start in June 2019: counts only, no strategy
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        # Results are dropped here, before anything is read, so this check cannot look at one.
        first = pd.Timestamp(int(stem.rsplit("-", 1)[1]), 6, 30) if stem[-1].isdigit() else FIRST_DECISION
        want = panel[(panel["as_of"] >= first) & (panel["fcf"] > 0)].drop(columns=["ret", "div_ret", "kind"])
        with sec_industry.bulk() as path:
            code = want["cik"].map(sec_industry.read_bulk(path, want["cik"].unique(), codes=True))
            todo = report_wording.plan(path, want[["cik", "as_of"]])
        conn.close()
        docs = {r["accession"] for _, found in todo for _, p in found for r in p}
        print("WORDING_PLAN " + json.dumps({"rows": len(want), "companies": int(want["cik"].nunique()), "found": len(todo),
                                            "documents": len(docs)}), flush=True)
        words = report_wording.read_all(todo, "report_wording.csv", minutes=60)
        print("WORDING_NOTES " + json.dumps(words["note"].value_counts().to_dict()))
        # A company still unread when time ran out is not a blank: leave it out of the count. One never found is.
        unread = {c for c, _ in todo} - set(words["cik"])
        d = report_wording.add_fields(want, words).assign(sic3=code.str.zfill(4).str[:3].to_numpy(),
                                                          industry=code.map(sec_industry.group).to_numpy())
        for row in wording_check(d[~d["cik"].isin(unread)], gone):
            print("WORDING_CHECK " + json.dumps(row))
        for i, part in enumerate(report_wording.packed(words)):  # the figures themselves, to save as WORDING_FILE
            print(f"WORDING_DATA {i} {part}")
        return
    if stem == "paid-ahead-why":  # branch strategy/paid-ahead-why: counts and tag names only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        gone = set(dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"].astype(int))
        d = panel[panel["as_of"] >= FIRST_DECISION]
        code = d["cik"].map(sec_industry.load(d["cik"].unique(), codes=True))
        d = d.assign(year=d["as_of"].dt.year, left=d["cik"].isin(gone), has=d["paid_ahead_rise"].notna(),
                     broad=code.map(sec_industry.group), sic2=code.str.zfill(4).str[:2], sic3=code.str.zfill(4).str[:3])
        for y, g in d.groupby("year"):
            print("STATED_GAP " + json.dumps({"year": int(y), **{k: stated_gap(g, k) for k in ("broad", "sic2", "sic3")}}))
        for y in (2018, 2019, 2020):
            was = set(d.loc[(d["year"] == y - 1) & d["has"], "cik"])
            lost = d[(d["year"] == y) & d["cik"].isin(was) & ~d["has"]]
            fund = dataset._read(conn, f"select cik, period_end, filed_on from {config.SCHEMA}.fundamentals "
                                       f"where filed_on <= '{y}-06-30'").sort_values("period_end").groupby("cik").last()
            why = [why_lost(sec.fetch_company_facts(int(c)), pd.Timestamp(fund.loc[c, "period_end"]), pd.Timestamp(y, 6, 30))
                   for c in lost["cik"]]
            print("WHY_LOST " + json.dumps({"year": y, "lost": len(why), "why": dict(Counter(w for w, _ in why)),
                                            "tags": Counter(" + ".join(ts) for w, ts in why if w == "other_tag").most_common(9)}))
        return
    if stem == "insider-check":  # branch strategy/insider-check: counts only, no strategy is tested
        panel, _, _, _, _ = policy.load(conn, LAST_DECISION)
        panel = form4.add_fields(panel[panel["as_of"] >= FIRST_DECISION], *form4.fetch())
        gone = dataset._read(conn, f"select cik from {config.SCHEMA}.delistings")["cik"]
        print("INSIDER_CHECK " + json.dumps(form4.coverage(panel, set(gone.astype(int)))))
        return
    spec = check_spec(json.load(open(sys.argv[1])))
    panel, tb, comp, _, _ = policy.load(conn, LAST_DECISION)
    panel = add_lab_fields(panel, [spec])
    # Strategy 3 again, every time: if this number moves, the data or the code changed, not the idea. It made
    # 15.3% a year in the learning years on 24 Dec 2026 (its cost was counted by name, not by weight).
    ref = replay(json.load(open("strategies/0003-quality-companies.json")), panel, tb, 1)
    print("CHECK strategy 3: " + json.dumps({k: ref[k] for k in ("rate", "spy", "average_company", "worst")}))
    out = replay(spec, panel, tb, spec["n"])
    book = out.pop("book")
    for p in out["concentration"]["best_3_each_year"]:  # public company names, so an audit can spot a filing error
        p["name"] = str(comp["name"].get(p["cik"], ""))
    real, gaps = price_check(panel, price_returns(june_prices(conn)))
    print("PRICE_GAPS " + json.dumps(gaps))
    if spec["target"] == "formula":  # a model would retrain on the new outcomes, so its picks would change
        r = replay(spec, real, tb, spec["n"])
        print("AUDIT with real prices where held, never the recorded result: " + json.dumps(
            {k: r[k] for k in ("rate", "average_company", "worst", "years_ahead", "beat_random")}
            | {"years": [[y["year"], round(y["total"], 4), round(y["average_company"], 4)] for y in r["years"]]}))
    split = industry_split(pd.DataFrame(out["holdings"]).assign(part=lambda d: d["w"] * d["full"]), panel)
    print("INDUSTRY_SPLIT " + json.dumps(split))
    held = [[h["year"], h["cik"], str(comp["ticker"].get(h["cik"], "")), str(comp["name"].get(h["cik"], "")), h["w"], h["full"],
             h["kind"]] for h in out.pop("holdings")]  # for the audit: every holding, so outside prices can check it
    print("HOLDINGS " + json.dumps(held, default=float))
    print("STRATEGY_RESULT " + json.dumps(out, default=float))
    share = 1 - spec["index_share"] - spec["safe_share"]
    trades.show(trades.build(spec["n"], book, [y["total"] for y in out["years"]], comp, trades.june_prices(conn), share))


if __name__ == "__main__":
    main()
