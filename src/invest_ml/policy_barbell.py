"""Investing try 5: barbell. Rules: docs/EXPERIMENTS.md, 24 Dec 2026. Development decisions only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import policy

LAST_DECISION = pd.Timestamp("2020-06-30")  # outcomes end June 2021, before the locked holdout
N, DOUBLE, BASE_CAP, WIDE_CAP = 20, 1.0, 3.0, 9.0


def stake(y: float) -> float:
    """Risky share that leaves the pot flat after a total loss: (1 - w)(1 + y) = 1."""
    return max(y, 0.0) / (1 + max(y, 0.0))


def pot(y: float, basket: float) -> float:
    w = stake(y)
    return (1 - w) * (1 + max(y, 0.0)) + w * (1 + max(basket, -1.0)) - 1


def multiple_needed(y: float, target: float) -> float:
    """How many times over the risky end must multiply for the pot to end at `target` times."""
    return (target - 1) / stake(y)


def gate(c: pd.DataFrame) -> pd.Series:
    return (c["fcf"] > 0) & (c["net_debt_to_op"] < 0) & (c["op_margin"] > 0) & (c["rev_growth"] > 0)


def score(cohort: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    t = cohort["as_of"].iloc[0]
    if t > LAST_DECISION:
        raise AssertionError("holdout decisions must not reach the barbell test")
    if (train["known_on"] > t).any() or (train["as_of"] >= t).any():
        raise AssertionError("look-ahead: training outcome not public at decision date")
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=50,
                                       l2_regularization=1.0, random_state=0)
    m.fit(train[policy.FEATS], train["ret"] >= DOUBLE)
    return pd.Series(m.predict_proba(cohort[policy.FEATS])[:, 1], index=cohort.index)


def basket_return(h: pd.DataFrame, cap: float) -> float:
    return float((h["ret"].clip(upper=cap) + h["div_ret"]).mean() - 2 * policy.COST)


def study(panel: pd.DataFrame, tb: pd.Series, comp: pd.DataFrame) -> dict:
    rng = np.random.default_rng(0)
    years, holds, ranks = [], [], []
    for t in sorted(panel["as_of"].unique()):
        cohort = panel[panel["as_of"] == t]
        train = panel[(panel["as_of"] < t) & (panel["known_on"] <= t)]
        if t.year < 2012 or len(train) < 500:
            continue
        c = cohort.assign(p=score(cohort, train))
        g = c[gate(c)].sort_values(["p", "cik"], ascending=[False, True])
        h = g.head(N)
        rnd = np.array([basket_return(g.iloc[rng.choice(len(g), min(N, len(g)), replace=False)], BASE_CAP)
                        for _ in range(2000)])
        best = cohort.nlargest(N, "ret")
        y = max(float(tb.loc[:t].iloc[-1]) / 100 - policy.SAFE_ETF_FEE, 0.0)
        r, rw, ceil = basket_return(h, BASE_CAP), basket_return(h, WIDE_CAP), basket_return(best, WIDE_CAP)
        years.append({"start": t.date().isoformat(), "n_train": len(train), "universe": len(cohort), "gated": len(g),
                      "yield": y, "stake": stake(y), "basket": r, "basket_wide": rw,
                      "ew": float((cohort["ret"].clip(upper=BASE_CAP) + cohort["div_ret"]).mean()),
                      "rand_med": float(np.median(rnd)), "beat_random": float((r > rnd).mean()),
                      "rand_best": float(rnd.max()), "pot": pot(y, r), "pot_4pct": pot(0.04, rw),
                      "ceiling_basket": ceil, "ceiling_pot": pot(y, ceil), "ceiling_pot_4pct": pot(0.04, ceil),
                      "doubled_picks": int((h["ret"] >= DOUBLE).sum()), "doubled_gated": float((g["ret"] >= DOUBLE).mean()),
                      "severe_picks": float((h["ret"] <= -0.3).mean()), "severe_all": float((cohort["ret"] <= -0.3).mean()),
                      "kinds": h["kind"].value_counts().to_dict()})
        ranks.append(pd.DataFrame({"hit": g["ret"] >= DOUBLE, "rank": g["p"].rank(pct=True)}))
        for x in h.itertuples():
            name = comp.loc[x.cik, "name"] if x.cik in comp.index else None
            holds.append([t.year, int(x.cik), name, round(x.p, 3), round(x.ret, 3), x.kind])
    pooled = pd.concat(ranks)
    ret = panel["ret"]
    d = pd.DataFrame(years)
    return {"years": years, "holds": holds, "summary": {
        "auc_double": float(roc_auc_score(pooled["hit"], pooled["rank"])), "hits": int(pooled["hit"].sum()),
        "n_gated": len(pooled), "basket_mean": d["basket"].mean(), "basket_wide_mean": d["basket_wide"].mean(),
        "ew_mean": d["ew"].mean(), "rand_mean": d["rand_med"].mean(),
        "years_beat_ew": int((d["basket"] > d["ew"]).sum()), "years_beat_rand": int((d["basket"] > d["rand_med"]).sum()),
        "worst_pot": d["pot"].min(), "best_pot": d["pot"].max(), "best_pot_4pct": d["pot_4pct"].max(),
        "best_ceiling_pot_4pct": d["ceiling_pot_4pct"].max(), "needed_5x_at_4pct": multiple_needed(0.04, 5),
        "needed_10x_at_4pct": multiple_needed(0.04, 10), "company_years": len(ret),
        "share_doubled": float((ret >= 1).mean()), "share_5x": float((ret >= 4).mean()),
        "share_10x": float((ret >= WIDE_CAP).mean())}}


def main() -> None:
    from . import db

    policy.CAP = WIDE_CAP  # keep the tail; basket_return applies the +300% cap for the test itself
    conn = db.connect()
    conn.read_only = True
    panel, tb, comp, _, _ = policy.load(conn, LAST_DECISION)
    if (panel["as_of"] > LAST_DECISION).any():
        raise AssertionError("holdout decisions must not be loaded")
    res = study(panel, tb, comp)
    for y in res["years"]:
        print("BB_YEAR " + json.dumps(y, default=float))
    for h in res["holds"]:
        print("BB_HOLD " + json.dumps(h, default=float))
    print("BB_SUMMARY " + json.dumps(res["summary"], default=float))


if __name__ == "__main__":
    main()
