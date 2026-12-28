"""Tests one written-down paper strategy on the learning years only. Rules: docs/STRATEGIES.md.

Usage: python -m invest_ml.strategy_lab strategies/0006-name.json
Reads the database, writes nothing to it, places no orders. Prints one STRATEGY_RESULT line of JSON.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import policy

# Decisions June 2013 to June 2020, outcomes to June 2021. Later years are the locked holdout, already looked at
# three times for stock picking (docs/EXPERIMENTS.md), so they are never loaded here.
FIRST_DECISION, LAST_DECISION = pd.Timestamp("2013-06-30"), pd.Timestamp("2020-06-30")
# S&P 500 total return, July to June, as recorded for investing tries 1 to 5.
SPY = {2013: 0.244, 2014: 0.072, 2015: 0.040, 2016: 0.178, 2017: 0.143, 2018: 0.101, 2019: 0.073, 2020: 0.409}
FIELDS = {*policy.FEATS, "fcf", "div"}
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
    out = {"hold_years": 1, "weight": "equal", "cap": 0.10, "index_share": 0.0, "safe_share": 0.0, **s}
    if out["hold_years"] not in (1, 2, 3, 4) or out["weight"] not in ("equal", "size"):
        raise ValueError("bad holding period or weights")
    if min(out["index_share"], out["safe_share"]) < 0 or out["index_share"] + out["safe_share"] >= 1:
        raise ValueError("shares of the pot must leave something for companies")
    return out


def scores(spec: dict, cohort: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    if spec["target"] == "formula":  # average percentile rank, a missing value ranks last
        parts = [cohort[f].rank(pct=True, ascending=w > 0).fillna(0) * abs(w) for f, w in spec["formula"].items()]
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
        taken.append(pool.sort_values(["score", "cik"], ascending=[False, True]).head(sl["names"]).assign(sleeve=i))
    return pd.concat(taken)


def weights(spec: dict, h: pd.DataFrame) -> pd.Series:
    if spec["weight"] == "size":
        return policy.size_weights(h, max(spec["cap"], 1 / len(h)))
    return pd.Series(1 / len(h), index=h.index)


def per_year(total: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.prod(1 + total, axis=axis) ** (1 / total.shape[axis]) - 1


def replay(spec: dict, panel: pd.DataFrame, tb: pd.Series, tries: int) -> dict:
    spec = check_spec(spec)
    if panel["as_of"].max() > LAST_DECISION:
        raise AssertionError("the locked years must not be loaded")
    rng = np.random.default_rng(0)
    years, prev, rand, book = [], {}, [], []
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
            "bar": bar, "years": years, "book": book}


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


def main() -> None:
    from . import db, trades

    conn = db.connect()
    conn.read_only = True
    if pathlib.Path(sys.argv[1]).stem == "accounts-check":  # branch strategy/accounts-check: figures only, no strategy
        print("ACCOUNTS_CHECK " + policy.compare_accounts(conn).round(4).to_json(orient="records"))
        return
    if pathlib.Path(sys.argv[1]).stem == "rejudge":  # branch strategy/rejudge: no new strategy is tested
        files = sorted(f for f in pathlib.Path("strategies").glob("[0-9]*.json") if not f.name.endswith(".result.json"))
        specs = [check_spec(json.loads(f.read_text())) for f in files]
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
    if pathlib.Path(sys.argv[1]).stem.startswith("holdings-"):  # branch strategy/holdings-29-23: audit, no new strategy
        fresh, tb, comp, _, _ = policy.load(conn, LAST_DECISION, reparse=True)
        for n in pathlib.Path(sys.argv[1]).stem.split("-")[1:]:
            f = next(f for f in pathlib.Path("strategies").glob(f"{int(n):04d}-*.json") if not f.name.endswith(".result.json"))
            book = replay(json.loads(f.read_text()), fresh, tb, int(n))["book"]
            print(f"HOLDINGS {n} " + json.dumps(holdings_audit(book, comp, trades.june_prices(conn))))
        return
    spec = check_spec(json.load(open(sys.argv[1])))
    panel, tb, comp, _, _ = policy.load(conn, LAST_DECISION)
    # Strategy 3 again, every time: if this number moves, the data or the code changed, not the idea. It made
    # 15.3% a year in the learning years on 24 Dec 2026 (its cost was counted by name, not by weight).
    ref = replay(json.load(open("strategies/0003-quality-companies.json")), panel, tb, 1)
    print("CHECK strategy 3: " + json.dumps({k: ref[k] for k in ("rate", "spy", "average_company", "worst")}))
    res = replay(spec, panel, tb, spec["n"])
    book = res.pop("book")
    print("STRATEGY_RESULT " + json.dumps(res, default=float))
    share = 1 - spec["index_share"] - spec["safe_share"]
    trades.show(trades.build(spec["n"], book, [y["total"] for y in res["years"]], comp, trades.june_prices(conn), share))


if __name__ == "__main__":
    main()
