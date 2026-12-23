"""Where policy try 1 lost money: development decisions only. See docs/EXPERIMENTS.md."""

from __future__ import annotations

import json

import pandas as pd

from . import policy

LAST_DECISION = pd.Timestamp("2020-06-30")  # outcomes end June 2021, before the locked holdout


def study(scored: pd.DataFrame, picks: pd.DataFrame) -> dict:
    if (scored["as_of"] > LAST_DECISION).any() or (picks["as_of"] > LAST_DECISION).any():
        raise AssertionError("holdout decisions must not reach the diagnosis")
    s = scored.assign(rel=scored["ret"] - scored.groupby("as_of")["ret"].transform("mean"))
    s["decile"] = s.groupby("as_of")["score"].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
    p = picks.merge(s[["cik", "as_of", "rel"]], on=["cik", "as_of"])
    third = p["rel"].rank(pct=True)
    worst, best = p[third <= 1 / 3], p[third > 2 / 3]
    out = {"decile_rel": s.groupby("decile")["rel"].mean().round(4).tolist(),
           "decile_severe": s.assign(b=s["ret"] <= -0.3).groupby("decile")["b"].mean().round(4).tolist(),
           "rank_ic_by_year": {str(t.year): round(g["score"].corr(g["ret"], method="spearman"), 3)
                               for t, g in s.groupby("as_of")},
           "sleeve_rel": p.groupby("sleeve")["rel"].mean().round(4).to_dict(), "features": {}, "univariate": {}}
    for f in policy.FEATS:
        out["features"][f] = [round(float(x[f].median()), 4) for x in (worst, best, s)]
        q = s.groupby("as_of")[f].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
        out["univariate"][f] = s.groupby(q)["rel"].mean().round(4).tolist()
    return out


def main() -> None:
    from . import db

    conn = db.connect()
    conn.read_only = True
    scored, picks = [], []
    real_pick = policy.pick

    def spy(cohort, train):
        h = real_pick(cohort, train)
        if cohort["as_of"].iloc[0] <= LAST_DECISION:
            m = policy.fit(train)
            scored.append(cohort.assign(score=m.predict(cohort[policy.FEATS])))
            picks.append(h)
        return h

    policy.pick = spy
    policy.run(conn)
    print("POLICY_DIAG " + json.dumps(study(pd.concat(scored), pd.concat(picks))))


if __name__ == "__main__":
    main()
