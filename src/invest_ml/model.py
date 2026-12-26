"""Walk-forward training and evaluation, always against a simple baseline.

Rules that guard against fooling ourselves:
1. Train only on examples whose 12-month outcome was fully known before the test period began
   (an embargo of HORIZON_MONTHS), so no future information leaks into training.
2. Test year by year on years the model has never seen.
3. The model is accepted only if, on all out-of-sample predictions pooled, it beats the baseline AUC
   by MIN_AUC_GAIN AND the 95% lower bound of that gain (bootstrap, resampling whole companies) is
   above zero. Year-by-year results are reported, but single test years are too small to judge on.
4. Locked holdout (stricter, 11 Dec 2026): the same rule must also hold on the development years
   alone (test years up to config.DEV_LAST_TEST_YEAR), and on the locked holdout (test years from
   config.HOLDOUT_FIRST_YEAR) the 95% lower bound of the gain must be above zero. A run with no
   holdout years is not accepted. The holdout never feeds any choice; it is only scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

BASELINE_FEATURES = ["op_margin", "rev_growth", "net_debt_to_op", "share_growth"]


# Main's model setting. Tuning (tune.py) may propose another, which a nightly session then judges
# as a normal one-change experiment; nothing changes this value automatically.
DEFAULT_PARAMS = {"max_depth": 4, "learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 50,
                  "l2_regularization": 1.0}


def make_model(params: dict | None = None):
    return HistGradientBoostingClassifier(**{**DEFAULT_PARAMS, **(params or {})},
                                          class_weight="balanced", random_state=0)


def make_baseline():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def top_decile_precision(y: np.ndarray, p: np.ndarray) -> float:
    k = max(int(len(p) * 0.1), 1)
    idx = np.argsort(-p)[:k]
    return float(np.mean(y[idx]))


def _metrics(y, p) -> dict:
    if len(np.unique(y)) < 2:
        return {"n": len(y), "auc": None, "brier": None, "top_decile_precision": None,
                "base_rate": float(np.mean(y))}
    return {
        "n": len(y),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "top_decile_precision": top_decile_precision(np.asarray(y), np.asarray(p)),
        "base_rate": float(np.mean(y)),
    }


@dataclass
class WalkForwardResult:
    by_year: list[dict] = field(default_factory=list)
    accepted: bool = False
    mean_auc_gain: float | None = None
    years_won: int = 0
    pooled: dict = field(default_factory=dict)
    development: dict = field(default_factory=dict)
    holdout: dict = field(default_factory=dict)
    acceptance: dict = field(default_factory=dict)
    feature_importance: dict = field(default_factory=dict)
    importance_year: int | None = None
    calibration: dict = field(default_factory=dict)
    calibrator: IsotonicRegression | None = None

    def summary(self) -> dict:
        return {"by_year": self.by_year, "pooled": self.pooled, "development": self.development,
                "holdout": self.holdout, "acceptance": self.acceptance, "accepted": self.accepted,
                "mean_auc_gain": self.mean_auc_gain, "years_won": self.years_won,
                "calibration": self.calibration}


def cluster_bootstrap_gain(y, p_m, p_b, groups, n_boot: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """AUC(model) - AUC(baseline) with a 95% interval, resampling whole companies."""
    y, p_m, p_b, groups = map(np.asarray, (y, p_m, p_b, groups))
    point = roc_auc_score(y, p_m) - roc_auc_score(y, p_b)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y[pick])) < 2:
            continue
        gains.append(roc_auc_score(y[pick], p_m[pick]) - roc_auc_score(y[pick], p_b[pick]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _pooled_summary(pool: pd.DataFrame) -> dict:
    """Pooled AUC gain over the baseline with a company-bootstrap interval, split by label source."""
    if pool.empty or pool["y"].nunique() < 2:
        return {"n": len(pool)}
    gain, lo, hi = cluster_bootstrap_gain(pool["y"], pool["pm"], pool["pb"], pool["g"])
    out = {"n": len(pool), "years": sorted(int(y) for y in pool["year"].unique()),
           "auc_model": float(roc_auc_score(pool["y"], pool["pm"])),
           "auc_baseline": float(roc_auc_score(pool["y"], pool["pb"])),
           "auc_gain": gain, "gain_ci95": [lo, hi]}
    out["by_label_source"] = {
        str(src): {**_metrics(g["y"].values, g["pm"].values),
                   "baseline_auc": _metrics(g["y"].values, g["pb"].values)["auc"]}
        for src, g in pool.groupby("src")}
    return out


def decile_table(y, p_raw, p_cal) -> list[dict]:
    """Calibration by decile of the raw probability: mean raw, mean calibrated, observed rate, n."""
    d = pd.DataFrame({"y": np.asarray(y, float), "raw": np.asarray(p_raw, float), "cal": np.asarray(p_cal, float)})
    d["decile"] = pd.qcut(d["raw"].rank(method="first"), 10, labels=False)
    return [{"decile": int(k) + 1, "n": len(g), "mean_raw": float(g["raw"].mean()),
             "mean_calibrated": float(g["cal"].mean()), "observed": float(g["y"].mean())}
            for k, g in d.groupby("decile")]


def fit_calibration(pool: pd.DataFrame) -> tuple[IsotonicRegression | None, dict]:
    """Isotonic map from out-of-sample model probability to observed rate, fitted on the
    development test years only; judged on the locked holdout, which it never sees."""
    dev = pool[pool["year"] <= config.DEV_LAST_TEST_YEAR]
    hold = pool[pool["year"] >= config.HOLDOUT_FIRST_YEAR]
    if len(dev) < 100 or dev["y"].nunique() < 2:
        return None, {}
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(dev["pm"], dev["y"])
    report = {"fitted_on": "development test years", "blocks": {}}
    for name, blk in (("development", dev), ("holdout", hold)):
        if len(blk) < 10:
            continue
        cal = iso.predict(blk["pm"])
        report["blocks"][name] = {
            "n": len(blk), "observed_rate": float(blk["y"].mean()),
            "mean_raw": float(blk["pm"].mean()), "mean_calibrated": float(cal.mean()),
            "brier_raw": float(brier_score_loss(blk["y"], blk["pm"])),
            "brier_calibrated": float(brier_score_loss(blk["y"], cal)),
            "deciles": decile_table(blk["y"], blk["pm"], cal)}
    return iso, report


def _passes(summary: dict) -> bool:
    return ("auc_gain" in summary and summary["auc_gain"] >= config.MIN_AUC_GAIN
            and summary["gain_ci95"][0] > 0)


def walk_forward(panel: pd.DataFrame, features: list[str], target: str = "severe_fall",
                 first_test_year: int = 2012, last_test_year: int | None = None,
                 min_train_rows: int = 500, params: dict | None = None) -> WalkForwardResult:
    """panel: one row per (cik, as_of) with feature columns and a boolean target."""
    df = panel.dropna(subset=[target]).copy()
    df["as_of"] = pd.to_datetime(df["as_of"])
    df[target] = df[target].astype(int)
    last_test_year = last_test_year or int(df["as_of"].dt.year.max())
    base_feats = [f for f in BASELINE_FEATURES if f in features]

    res = WalkForwardResult()
    gains = []
    pooled_parts = []
    last_fit = None
    for year in range(first_test_year, last_test_year + 1):
        test_start = pd.Timestamp(year=year, month=1, day=1)
        test_end = pd.Timestamp(year=year, month=12, day=31)
        embargo = test_start - pd.DateOffset(months=config.HORIZON_MONTHS)
        train = df[df["as_of"] <= embargo]
        if "outcome_known_on" in train:  # labels whose outcome is published later (sec_float)
            known = pd.to_datetime(train["outcome_known_on"])
            train = train[known.isna() | (known < test_start)]
        test = df[(df["as_of"] >= test_start) & (df["as_of"] <= test_end)]
        if len(train) < min_train_rows or test.empty or train[target].nunique() < 2:
            continue
        model = (make_model(params) if params else make_model()).fit(train[features], train[target])
        base = make_baseline().fit(train[base_feats], train[target])
        p_m = model.predict_proba(test[features])[:, 1]
        p_b = base.predict_proba(test[base_feats])[:, 1]
        m, b = _metrics(test[target].values, p_m), _metrics(test[target].values, p_b)
        row = {"year": year, "train_rows": len(train), "model": m, "baseline": b,
               "train_last_as_of": train["as_of"].max().strftime("%Y-%m-%d")}
        if m["auc"] is not None and b["auc"] is not None:
            gains.append(m["auc"] - b["auc"])
            res.years_won += int(m["auc"] > b["auc"])
        res.by_year.append(row)
        pooled_parts.append(pd.DataFrame({"year": year, "y": test[target].values, "pm": p_m, "pb": p_b,
                                          "g": test["cik"].values,
                                          "src": test["label_source"].values if "label_source" in test
                                          else "unknown"}))
        if year <= config.DEV_LAST_TEST_YEAR:  # importance never looks at the locked holdout
            last_fit = (model, test)
            res.importance_year = year

    if gains:
        res.mean_auc_gain = float(np.mean(gains))
    if pooled_parts:
        pool = pd.concat(pooled_parts)
        res.pooled = _pooled_summary(pool)
        res.development = _pooled_summary(pool[pool["year"] <= config.DEV_LAST_TEST_YEAR])
        res.holdout = _pooled_summary(pool[pool["year"] >= config.HOLDOUT_FIRST_YEAR])
        res.acceptance = {
            "all_years": _passes(res.pooled),
            "development": _passes(res.development),
            "holdout_ci_above_zero": "gain_ci95" in res.holdout and res.holdout["gain_ci95"][0] > 0,
        }
        res.accepted = all(res.acceptance.values())
        res.calibrator, res.calibration = fit_calibration(pool)
    if last_fit is not None:
        model, test = last_fit
        if test[target].nunique() == 2:
            pi = permutation_importance(model, test[features], test[target], scoring="roc_auc",
                                        n_repeats=5, random_state=0)
            res.feature_importance = dict(sorted(
                zip(features, map(float, pi.importances_mean), strict=True), key=lambda kv: -kv[1]))
    return res


def fit_final(panel: pd.DataFrame, features: list[str], target: str = "severe_fall"):
    df = panel.dropna(subset=[target])
    return make_model().fit(df[features], df[target].astype(int))


def top_drivers(model, row: pd.DataFrame, features: list[str], reference: pd.DataFrame, k: int = 3) -> list[dict]:
    """Rough per-company explanation: how much the score moves if each feature is set to the median."""
    base = float(model.predict_proba(row[features])[:, 1][0])
    med = reference[features].median()
    effects = []
    for f in features:
        alt = row[features].copy()
        alt[f] = med[f]
        effects.append((f, base - float(model.predict_proba(alt)[:, 1][0])))
    effects.sort(key=lambda kv: -abs(kv[1]))
    return [{"feature": f, "effect": round(e, 4), "value": None if pd.isna(row[f].iloc[0]) else float(row[f].iloc[0])}
            for f, e in effects[:k]]
