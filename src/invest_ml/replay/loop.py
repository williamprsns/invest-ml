"""The time-machine replay loop (docs/REPLAY.md, stage c).

One pass steps month by month from the first decision date. At each month-end D it reads data only
through `asof` (so nothing dated after D reaches a decision), retrains at quarter-ends on examples
whose outcome was known by D, scores the universe, applies the fixed portfolio rules and writes the
decision journal before stepping forward. Pure Python on in-memory frames: the database is read and
written only by `invest-ml replay` in cli.py, never from here, and nothing here reads earlier replay
results to set a rule (all rules come from the frozen `asof.RULES` block).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import model as mdl
from . import asof
from .asof import RULES, LeakError, ReplayRules

RANKERS = ("model", "baseline", "random")


@dataclass
class ReplayInputs:
    """Everything a replay may read. Each frame is filtered to D by the asof functions at every step."""

    fund: pd.DataFrame               # invest_ml.fundamentals rows (cik, fiscal_year, filed_on, ...)
    public_float: pd.DataFrame       # cik, float_date, value_usd, filed_on
    delistings: pd.DataFrame         # cik, delisted_on, distress (True/False/None), optional revealed_on
    panel: pd.DataFrame              # training examples: cik, as_of, features..., severe_fall, label_source
    prices: pd.DataFrame             # cik, month_end, close_adj
    market: pd.DataFrame             # series (DTB3, SPY), value_date, value
    features: list[str]              # main's feature list at the time of the run (fixed for the replay)


@dataclass
class ReplayResult:
    decisions: pd.DataFrame
    monthly: pd.DataFrame
    positions: pd.DataFrame
    reviews: pd.DataFrame
    summary: dict = field(default_factory=dict)


@dataclass
class _Fitted:
    trained_on: pd.Timestamp
    features: list[str]
    model: object
    baseline: object | None
    base_feats: list[str]
    medians: pd.Series
    n: int
    positives: int


def cik_hash(cik: int) -> str:
    """Fixed tie-break order (REPLAY.md 3.5)."""
    return hashlib.md5(str(int(cik)).encode()).hexdigest()


def _check_features(features: list[str]) -> None:
    bad = asof.FUTURE_COLUMNS & set(features)
    if bad:
        raise LeakError(f"future outcome columns used as features: {sorted(bad)}")


def training_pool(d, panel: pd.DataFrame, journal_examples: pd.DataFrame, delistings: pd.DataFrame,
                  rules: ReplayRules = RULES) -> pd.DataFrame:
    """Examples known by d: panel rows through asof.known_examples, plus journal outcomes whose window had
    closed by d, at most one row per company per calendar quarter (the panel row wins). REPLAY.md 4.3."""
    known = asof.known_examples(d, panel, delistings, rules)
    known = known.dropna(subset=["severe_fall"])
    if journal_examples is None or journal_examples.empty:
        return known
    j = journal_examples[pd.to_datetime(journal_examples["outcome_known_on"]) <= asof._ts(d)].copy()
    if j.empty:
        return known
    j["as_of"] = pd.to_datetime(j["as_of"])
    j = j[j["as_of"] + pd.DateOffset(months=rules.horizon_months) <= asof._ts(d)]
    have = set(zip(known["cik"].astype(int), pd.to_datetime(known["as_of"]).dt.to_period("Q"), strict=True))
    key = list(zip(j["cik"].astype(int), j["as_of"].dt.to_period("Q"), strict=True))
    j = j[[k not in have for k in key]]
    j = j.drop_duplicates(subset=["cik", "as_of"])
    j["label_source"] = "journal"
    return pd.concat([known, j.drop(columns=["outcome_known_on", "model_trained_on"], errors="ignore")],
                     ignore_index=True)


def _fit(d, pool: pd.DataFrame, features: list[str], rules: ReplayRules,
         model_factory: Callable[[], object]) -> _Fitted | None:
    y = pool["severe_fall"].astype(int)
    if len(pool) < rules.warmup_min_examples or y.sum() < rules.warmup_min_positives or y.nunique() < 2:
        return None
    X = pool[features]
    m = model_factory().fit(X, y)
    base_feats = [f for f in mdl.BASELINE_FEATURES if f in features]
    base = mdl.make_baseline().fit(pool[base_feats], y) if base_feats else None
    return _Fitted(asof._ts(d), list(features), m, base, base_feats, X.median(), len(pool), int(y.sum()))


def contributions(fitted: _Fitted, row: pd.DataFrame) -> dict[str, float]:
    """How much the predicted risk changes when each feature is set to its training median (REPLAY.md 4.1):
    risk(actual) - risk(median). Negative means the feature's value pushed the risk down."""
    X = row[fitted.features]
    base = float(fitted.model.predict_proba(X)[:, 1][0])
    out = {}
    for f in fitted.features:
        alt = X.copy()
        alt[f] = fitted.medians[f]
        out[f] = round(base - float(fitted.model.predict_proba(alt)[:, 1][0]), 6)
    return out


def _score(fitted: _Fitted, feats: pd.DataFrame, ranker: str, d, seed: int | None) -> np.ndarray:
    if ranker == "model":
        return fitted.model.predict_proba(feats[fitted.features])[:, 1]
    if ranker == "baseline":
        return fitted.baseline.predict_proba(feats[fitted.base_feats])[:, 1]
    rng = np.random.default_rng([int(seed or 0), int(asof._ts(d).strftime("%Y%m%d"))])
    return rng.random(len(feats))


def _months_to_review(d, rules: ReplayRules) -> int:
    d = asof._ts(d)
    m = (rules.review_month - d.month) % 12
    return m if m else 12


def _outcome(cik: int, d0: pd.Timestamp, prices: pd.DataFrame, delistings: pd.DataFrame,
             panel_label: float | None, rules: ReplayRules) -> tuple[float | None, bool | None]:
    """12-month return and severe fall for a decision at d0, using prices up to d0 + 12 months only."""
    end = d0 + pd.DateOffset(months=rules.horizon_months)
    p = prices[(prices["cik"] == cik) & (prices["month_end"] >= d0) & (prices["month_end"] <= end)]
    p = p.sort_values("month_end")
    dl = delistings[(delistings["cik"] == cik) & (pd.to_datetime(delistings["delisted_on"]) > d0)
                    & (pd.to_datetime(delistings["delisted_on"]) <= end)]
    distress_exit = (not dl.empty) and dl["distress"].iloc[0] is not False
    ret = None
    if distress_exit:
        ret = -1.0
    elif len(p) >= 2 and p["month_end"].iloc[0] == d0:
        ret = float(p["close_adj"].iloc[-1] / p["close_adj"].iloc[0] - 1)
    if panel_label is not None and not pd.isna(panel_label):
        severe = bool(panel_label)
    elif distress_exit:
        severe = True
    elif len(p) >= 2 and p["month_end"].iloc[0] == d0:
        path = p["close_adj"].to_numpy(dtype=float)
        severe = bool((path / np.maximum.accumulate(path) - 1).min() <= -0.30)
    else:
        severe = None
    return ret, severe


def permutation_importance(frames: pd.DataFrame, models: dict, feature: str, seed: int = 0,
                           n_boot: int = 200) -> tuple[float, float, float] | None:
    """AUC drop when `feature` is shuffled, each decision re-scored by the model that made it
    (out of sample for that model). 95% interval by bootstrap over companies."""
    y = frames["severe_fall"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return None
    rng = np.random.default_rng(seed)
    shuffled = frames[feature].to_numpy()[rng.permutation(len(frames))]
    p0 = np.empty(len(frames))
    p1 = np.empty(len(frames))
    for trained_on, idx in frames.groupby("model_trained_on").indices.items():
        f = models[pd.Timestamp(trained_on)]
        if feature not in f.features:
            return None
        X = frames.iloc[idx][f.features].copy()
        p0[idx] = f.model.predict_proba(X)[:, 1]
        X[feature] = shuffled[idx]
        p1[idx] = f.model.predict_proba(X)[:, 1]
    imp = roc_auc_score(y, p0) - roc_auc_score(y, p1)
    ciks = frames["cik"].to_numpy()
    uniq = np.unique(ciks)
    pos = {c: np.flatnonzero(ciks == c) for c in uniq}
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([pos[c] for c in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[take])) < 2:
            continue
        boots.append(roc_auc_score(y[take], p0[take]) - roc_auc_score(y[take], p1[take]))
    if not boots:
        return float(imp), float("nan"), float("nan")
    return float(imp), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def feature_review(d, journal_rows: pd.DataFrame, models: dict, active: list[str], dropped: dict,
                   history: dict, pool: pd.DataFrame, rules: ReplayRules = RULES,
                   model_factory: Callable[[], object] = mdl.make_model) -> list[dict]:
    """Rules E2 and E3 at 31 December of year Y. Uses only journal outcomes known by d
    (outcome_known_on <= d) in the previous 36 months. Mutates active, dropped and history."""
    d = asof._ts(d)
    if journal_rows.empty:
        return []
    known = pd.to_datetime(journal_rows["outcome_known_on"])
    win = journal_rows[known.notna() & (known <= d)
                       & (known > d - pd.DateOffset(months=rules.review_window_months))]
    win = win.dropna(subset=["severe_fall"]).reset_index(drop=True)
    out = []
    if win.empty or win["severe_fall"].astype(int).nunique() < 2:
        return out
    scored = {}
    for f in active:
        r = permutation_importance(win, models, f)
        if r is None:
            continue
        scored[f] = r
        history.setdefault(f, []).append(r[0])
    harmful = [f for f, (imp, _lo, hi) in scored.items()
               if len(history[f]) >= rules.review_consecutive
               and all(v < 0 for v in history[f][-rules.review_consecutive:]) and hi < 0]
    harmful.sort(key=lambda f: scored[f][0])
    drop = harmful[:rules.max_drops_per_year] if len(active) - 1 >= rules.min_features_kept else []
    for f, (imp, lo, hi) in scored.items():
        out.append({"review_on": d, "feature": f, "importance": imp, "ci_low": lo, "ci_high": hi,
                    "decision": "drop" if f in drop else "keep"})
    for f in drop:
        active.remove(f)
        dropped[f] = {"on": d, "history": []}
    # return test for features out at least three years: a shadow model trained with the feature on examples
    # known before the window, scored on the window (out of sample).
    cutoff = d - pd.DateOffset(months=rules.review_window_months)
    train = pool[pd.to_datetime(pool["as_of"]) + pd.DateOffset(months=rules.horizon_months) <= cutoff] \
        if pool is not None and not pool.empty else pd.DataFrame()
    for f, info in list(dropped.items()):
        if f in drop:
            continue
        if d < info["on"] + pd.DateOffset(years=rules.dropped_min_years_out):
            out.append({"review_on": d, "feature": f, "importance": None, "ci_low": None, "ci_high": None,
                        "decision": "stay_out"})
            continue
        feats = active + [f]
        y = train["severe_fall"].astype(int) if not train.empty else pd.Series(dtype=int)
        if train.empty or y.nunique() < 2:
            continue
        shadow = _Fitted(cutoff, feats, model_factory().fit(train[feats], y), None, [], train[feats].median(),
                         len(train), int(y.sum()))
        w = win.copy()
        w["model_trained_on"] = cutoff
        r = permutation_importance(w, {cutoff: shadow}, f)
        if r is None:
            continue
        info["history"].append(r)
        last = info["history"][-rules.review_consecutive:]
        back = len(last) == rules.review_consecutive and all(v[0] > 0 for v in last) and r[1] > 0
        out.append({"review_on": d, "feature": f, "importance": r[0], "ci_low": r[1], "ci_high": r[2],
                    "decision": "return" if back else "stay_out"})
        if back:
            active.append(f)
            del dropped[f]
    return out


def run(inputs: ReplayInputs, start: str | None = None, end: str | None = None, rules: ReplayRules = RULES,
        ranker: str = "model", seed: int | None = None,
        model_factory: Callable[[], object] = mdl.make_model) -> ReplayResult:
    """Run one replay from `start` (default rules.first_decision) to `end` (last complete month)."""
    if ranker not in RANKERS:
        raise ValueError(ranker)
    if not isinstance(rules, ReplayRules):
        raise TypeError("rules must be the frozen ReplayRules block")
    _check_features(inputs.features)
    start = start or rules.first_decision
    end = end or (pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")

    prices = inputs.prices.copy()
    prices["month_end"] = pd.to_datetime(prices["month_end"])
    prices["cik"] = prices["cik"].astype(int)
    dl = inputs.delistings.copy()
    if not dl.empty:
        dl["cik"] = dl["cik"].astype(int)
    panel = inputs.panel.copy()
    panel["as_of"] = pd.to_datetime(panel["as_of"])
    # A sec_float label is public long after its year ends, so the journal, which fills in outcomes on the day the year
    # ends, never uses one. It trains the model once it is known (asof.known_examples).
    own = panel[panel["label_source"] != "sec_float"]
    panel_label = {(int(c), a): s for c, a, s in zip(own["cik"], own["as_of"], own["severe_fall"], strict=True)}

    active = list(inputs.features)
    dropped: dict = {}
    history: dict = {}
    models: dict[pd.Timestamp, _Fitted] = {}
    fitted: _Fitted | None = None
    floor = rules.start_value_usd * rules.floor_fraction
    safe = rules.start_value_usd
    units: dict[int, float] = {}
    decisions: list[dict] = []
    decision_feats: list[dict] = []
    monthly, positions, reviews = [], [], []
    trades_total = 0
    last_yield = None

    for d in asof.month_ends(start, end):
        costs = 0.0
        # 1. step forward: interest at last month's known yield, then delistings of holdings
        if last_yield is not None:
            safe *= 1 + last_yield / 100 / 12
        px_now = asof.prices_at(d, prices)
        asof.check_no_leak(px_now, d)
        price = dict(zip(px_now["cik"].astype(int), px_now["close_adj"].astype(float), strict=True))
        gone = dl[pd.to_datetime(dl["delisted_on"]) <= d] if not dl.empty else dl
        for cik in [c for c in units if not gone.empty and c in set(gone["cik"])]:
            takeover = gone[gone["cik"] == cik]["distress"].iloc[0] is False
            safe += units[cik] * price.get(cik, 0.0) if takeover else 0.0
            decisions.append({"decided_on": d, "cik": cik, "action": "sell", "reason": "3.6c delisted",
                              "predicted_risk": None, "risk_rank": None,
                              "model_trained_on": fitted.trained_on if fitted else None, "contributions": None})
            decision_feats.append({})
            del units[cik]
        risky = sum(u * price.get(c, 0.0) for c, u in units.items())
        value = safe + risky
        y_now = asof.series_at(d, inputs.market, "DTB3") if not inputs.market.empty else None
        last_yield = y_now if y_now is not None else 0.0

        # 2. fill in journal outcomes whose 12-month window closed by d
        for r in decisions:
            if "outcome_known_on" in r or r["predicted_risk"] is None:
                continue
            d0 = r["decided_on"]
            if d0 + pd.DateOffset(months=rules.horizon_months) <= d:
                ret, severe = _outcome(r["cik"], d0, prices[prices["month_end"] <= d], dl,
                                       panel_label.get((r["cik"], d0)), rules)
                r["outcome_known_on"] = d0 + pd.DateOffset(months=rules.horizon_months)
                r["return_12m"], r["severe_fall"] = ret, severe
                if severe and r["action"] in ("buy", "hold") and r["contributions"]:
                    r["misleading_feature"] = min(r["contributions"], key=r["contributions"].get)

        # journal decisions with a known outcome, with the features the deciding model saw (data known by d)
        jrows = pd.DataFrame([{**f, "cik": r["cik"], "as_of": r["decided_on"],
                               "outcome_known_on": r["outcome_known_on"], "severe_fall": r["severe_fall"],
                               "model_trained_on": r["model_trained_on"]}
                              for r, f in zip(decisions, decision_feats, strict=True)
                              if f and r.get("outcome_known_on") is not None and r.get("severe_fall") is not None])

        # 3. floor review, feature review, quarterly retrain
        if d.month == rules.review_month:
            floor = max(floor, rules.floor_fraction * value)
        pool = None
        if asof.is_quarter_end(d):
            pool = training_pool(d, panel, jrows if not jrows.empty else None, dl, rules)
            if d.month == 12 and d.year >= rules.review_first_year and not jrows.empty:
                for rv in feature_review(d, jrows, models, active, dropped, history, pool, rules, model_factory):
                    reviews.append(rv)
            fitted = _fit(d, pool, active, rules, model_factory)
            if fitted is not None:
                models[fitted.trained_on] = fitted
        warm_up = fitted is None

        interest = safe * (last_yield / 100) * _months_to_review(d, rules) / 12
        budget = (value - floor) + rules.interest_credit * interest

        # 4. sell to budget at any month-end (3.6b)
        if risky > budget and risky > 0:
            keep = max(budget, 0.0) / risky
            for cik in list(units):
                sold = units[cik] * (1 - keep) * price.get(cik, 0.0)
                cost = rules.commission_usd + rules.cost_fraction * sold if sold > 0 else 0.0
                safe += sold - cost
                costs += cost
                trades_total += 1
                units[cik] *= keep
                decisions.append({"decided_on": d, "cik": cik, "action": "sell", "reason": "3.6b over budget",
                                  "predicted_risk": None, "risk_rank": None,
                                  "model_trained_on": fitted.trained_on if fitted else None, "contributions": None})
                decision_feats.append({})
                if units[cik] <= 0:
                    del units[cik]
            risky = sum(u * price.get(c, 0.0) for c, u in units.items())

        # 5. quarter-end decisions
        if asof.is_quarter_end(d) and not warm_up:
            uni = asof.universe_at(d, inputs.public_float, dl, rules)
            feats = asof.features_at(d, inputs.fund, uni)
            if not feats.empty:
                for f in fitted.features:
                    if f not in feats:
                        feats[f] = np.nan
                feats = feats.reset_index(drop=True)
                feats["risk"] = _score(fitted, feats, ranker, d, seed)
                feats["tie"] = feats["cik"].map(cik_hash)
                feats = feats.sort_values(["risk", "tie"]).reset_index(drop=True)
                feats["rank"] = np.arange(1, len(feats) + 1)
                top_n = int(np.ceil(rules.sell_outside_top_fraction * len(feats)))
                allowed = set(feats["cik"].iloc[:top_n].astype(int))

                def journal(row, action, reason, feats=feats, d=d, fitted=fitted):
                    frow = feats[feats["cik"] == row].iloc[[0]] if row in set(feats["cik"]) else None
                    decisions.append({
                        "decided_on": d, "cik": int(row), "action": action, "reason": reason,
                        "predicted_risk": None if frow is None else float(frow["risk"].iloc[0]),
                        "risk_rank": None if frow is None else int(frow["rank"].iloc[0]),
                        "model_trained_on": fitted.trained_on,
                        "contributions": None if frow is None else contributions(fitted, frow)})
                    decision_feats.append({} if frow is None else
                                          {f: frow[f].iloc[0] for f in fitted.features})

                sells = [c for c in units if c not in allowed][:rules.max_trades_each_way_per_quarter]
                for cik in sells:
                    sold = units.pop(cik) * price.get(cik, 0.0)
                    cost = rules.commission_usd + rules.cost_fraction * sold
                    safe += sold - cost
                    costs += cost
                    trades_total += 1
                    journal(cik, "sell", "3.6a outside lowest-risk 30%")
                for cik in units:
                    journal(cik, "hold", "3.5 still in lowest-risk 30%")
                risky = sum(u * price.get(c, 0.0) for c, u in units.items())
                value = safe + risky
                budget = (value - floor) + rules.interest_credit * safe * (last_yield / 100) \
                    * _months_to_review(d, rules) / 12
                room = budget - risky
                n_target = int(min(rules.max_positions, max(budget, 0) // rules.min_position_usd))
                slots = min(n_target - len(units), rules.max_trades_each_way_per_quarter)
                size = budget / n_target if n_target else 0.0
                bought, skipped = 0, []
                for cik in feats["cik"].astype(int):
                    if bought >= slots:
                        break
                    if cik in units:
                        continue
                    p = price.get(cik)
                    spend = min(size, room - rules.commission_usd) / (1 + rules.cost_fraction)
                    if p is None or p <= 0 or spend < rules.min_position_usd:
                        skipped.append((cik, "3.5 no price at D" if p is None or p <= 0 else "3.5 budget"))
                        if p is not None and p > 0:
                            break
                        continue
                    cost = rules.commission_usd + rules.cost_fraction * spend
                    units[cik] = spend / p
                    safe -= spend + cost
                    room -= spend + cost
                    costs += cost
                    trades_total += 1
                    bought += 1
                    journal(cik, "buy", "3.5 lowest predicted risk")
                rest = [c for c in feats["cik"].astype(int) if c not in units and c not in sells]
                noted = {c for c, _ in skipped}
                for cik, why in skipped[:5]:
                    journal(cik, "not_bought", why)
                for cik in [c for c in rest if c not in noted][:max(0, 5 - len(skipped))]:
                    journal(cik, "not_bought", "3.5 budget or position limit")
                risky = sum(u * price.get(c, 0.0) for c, u in units.items())

        value = safe + risky
        monthly.append({"month_end": d, "value_usd": value, "safe_usd": safe, "risky_usd": risky,
                        "floor_usd": floor, "risk_budget": budget, "costs_usd": costs, "warm_up": warm_up,
                        "below_floor": value < floor})
        for cik, u in units.items():
            positions.append({"month_end": d, "cik": cik, "units": u, "value_usd": u * price.get(cik, 0.0)})

    dec = pd.DataFrame(decisions)
    mon = pd.DataFrame(monthly)
    summary = {"ranker": ranker, "seed": seed, "months": len(mon), "trades": trades_total,
               "final_value": float(mon["value_usd"].iloc[-1]) if not mon.empty else None,
               "months_below_floor": int(mon["below_floor"].sum()) if not mon.empty else 0,
               "warm_up_months": int(mon["warm_up"].sum()) if not mon.empty else 0,
               "features_final": active, "features_dropped": sorted(dropped)}
    return ReplayResult(dec, mon, pd.DataFrame(positions), pd.DataFrame(reviews), summary)
