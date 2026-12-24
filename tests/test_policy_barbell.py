import numpy as np
import pandas as pd
import pytest

from invest_ml import policy
from invest_ml import policy_barbell as bb


def frame(n, t, known, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, len(policy.FEATS))), columns=policy.FEATS)
    return d.assign(cik=range(n), as_of=pd.Timestamp(t), known_on=pd.Timestamp(known), fcf=1.0, div_ret=0.0,
                    ret=rng.normal(0.1, 0.8, size=n).clip(-1, 9), kind="float")


def test_total_loss_leaves_the_pot_flat():
    for y in (0.0, 0.01, 0.04, 0.05):
        assert bb.pot(y, -1.0) == pytest.approx(0.0)
    assert bb.pot(0.04, bb.multiple_needed(0.04, 5) - 1) == pytest.approx(4.0)


def test_scores_ignore_outcomes_and_refuse_look_ahead_and_holdout():
    c, tr = frame(200, "2015-06-30", "2017-02-01"), frame(600, "2013-06-30", "2015-02-01", 1)
    assert bb.score(c, tr).equals(bb.score(c.assign(ret=9.0), tr))
    with pytest.raises(AssertionError):
        bb.score(c, tr.assign(known_on=pd.Timestamp("2015-07-01")))
    with pytest.raises(AssertionError):
        bb.score(frame(200, "2021-06-30", "2023-02-01"), tr)


def test_study_runs_and_never_loses_money():
    panel = pd.concat([frame(700, f"{y}-06-30", f"{y + 2}-02-01", y) for y in range(2010, 2017)], ignore_index=True)
    tb = pd.Series([2.0], index=[pd.Timestamp("2009-01-01")])
    r = bb.study(panel, tb, pd.DataFrame({"name": []}))
    assert r["summary"]["worst_pot"] >= 0 and len(r["years"]) >= 4
