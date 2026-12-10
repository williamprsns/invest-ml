"""Command line entry point used by the GitHub Actions workflows.

    invest-ml companies            refresh the company list from the SEC
    invest-ml fundamentals [--limit N]
    invest-ml attention [--since YYYY-MM-DD]
    invest-ml filings [--limit N]  text signals from the latest 10-Ks
    invest-ml train                walk-forward test; scores only if the model is accepted
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta

import pandas as pd

from . import config, dataset, db, model
from .features import text as text_features
from .sources import gdelt, sec

S = config.SCHEMA


def cmd_companies(conn, args) -> None:
    with db.job_log(conn, "companies") as log:
        log["rows"] = db.upsert(conn, "companies", sec.fetch_company_list(), key=["cik"])


def _ciks(conn, limit: int | None, order: str = "random()") -> list[int]:
    with conn.cursor() as cur:
        cur.execute(f"select cik from {S}.companies order by {order}" + (f" limit {int(limit)}" if limit else ""))
        return [r[0] for r in cur.fetchall()]


def cmd_fundamentals(conn, args) -> None:
    with db.job_log(conn, "fundamentals") as log:
        for cik in _ciks(conn, args.limit):
            try:
                rows = sec.parse_annual_fundamentals(sec.fetch_company_facts(cik))
            except Exception as exc:  # one bad company shouldn't stop the run
                print(f"skip {cik}: {exc}", file=sys.stderr)
                continue
            log["rows"] += db.upsert(conn, "fundamentals", rows, key=["cik", "fiscal_year"])
            conn.commit()


def cmd_attention(conn, args) -> None:
    """Fetch theme attention. Resumable: each theme restarts two weeks before its latest stored week,
    and a theme GDELT refuses is skipped and picked up on the next run."""
    default_since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=21)
    with conn.cursor() as cur:
        cur.execute(
            f"select t.id, t.slug, t.gdelt_query, max(a.week_start) from {S}.themes t "
            f"left join {S}.theme_attention a on a.theme_id = t.id and a.source = 'gdelt' "
            f"where t.active group by t.id order by max(a.week_start) nulls first, t.id")
        themes = cur.fetchall()
    skipped = []
    with db.job_log(conn, "attention") as log:
        for tid, slug, query, latest in themes:
            since = default_since
            if latest and args.since and latest - timedelta(days=14) > since:
                since = latest - timedelta(days=14)
            try:
                weeks = gdelt.fetch_theme_weeks(query, since, date.today())
            except gdelt.GdeltUnavailable as exc:
                print(f"skip {slug}: {exc}", file=sys.stderr)
                skipped.append(slug)
                continue
            rows = [{"theme_id": tid, "source": "gdelt", **w} for w in weeks]
            log["rows"] += db.upsert(conn, "theme_attention", rows, key=["theme_id", "week_start", "source"])
            conn.commit()
        if skipped and len(skipped) == len(themes):
            raise RuntimeError(f"GDELT refused every theme: {', '.join(skipped)}")
        if skipped:
            print(f"Skipped (will retry next run): {', '.join(skipped)}")


def cmd_filings(conn, args) -> None:
    with conn.cursor() as cur:
        cur.execute(f"select slug, filing_terms from {S}.themes where active")
        terms = dict(cur.fetchall())
    with db.job_log(conn, "filings") as log:
        for cik in _ciks(conn, args.limit):
            try:
                reports = sorted(sec.latest_annual_reports(sec.fetch_submissions(cik)), key=lambda r: r["filed_on"])
            except Exception as exc:
                print(f"skip {cik}: {exc}", file=sys.stderr)
                continue
            with conn.cursor() as cur:
                cur.execute(f"select accession from {S}.filings_text where cik = %s", [cik])
                done = {r[0] for r in cur.fetchall()}
            prev_text = None
            for rep in reports[-3:]:
                text = sec.fetch_document_text(rep["url"])
                if rep["accession"] not in done:
                    sig = text_features.filing_signals(text, prev_text, terms)
                    log["rows"] += db.upsert(conn, "filings_text", [{
                        "accession": rep["accession"], "cik": cik, "form": rep["form"],
                        "filed_on": rep["filed_on"], "fiscal_year": rep["filed_on"].year - 1, **sig,
                    }], key=["accession"])
                prev_text = text
            conn.commit()


def cmd_train(conn, args) -> None:
    panel = dataset.build_panel(conn)
    if panel.empty or "severe_fall" not in panel or panel["severe_fall"].notna().sum() == 0:
        print("No labelled data yet (labels need a price provider). Nothing to train.")
        return
    feats = dataset.feature_columns(panel)
    with conn.cursor() as cur:
        cur.execute(f"insert into {S}.model_runs (git_sha, target) values (%s, 'severe_fall') returning id",
                    [os.environ.get("GITHUB_SHA")])
        run_id = cur.fetchone()[0]
    conn.commit()
    try:
        res = model.walk_forward(panel, feats)
        status = "succeeded" if res.accepted else "rejected"
        with conn.cursor() as cur:
            cur.execute(
                f"update {S}.model_runs set finished_at = now(), status = %s, metrics = %s, "
                f"feature_importance = %s, test_from = %s, test_to = %s, notes = %s where id = %s",
                [status, json.dumps(res.summary()), json.dumps(res.feature_importance),
                 f"{res.by_year[0]['year']}-01-01" if res.by_year else None,
                 f"{res.by_year[-1]['year']}-12-31" if res.by_year else None,
                 f"features: {', '.join(feats)}", run_id])
        conn.commit()
        print(json.dumps(res.summary(), indent=2))
        if not res.accepted:
            print("Model did not beat the baseline on unseen years. No scores written.")
            return
        final = model.fit_final(panel, feats)
        latest = panel[panel["as_of"] == panel["as_of"].max()]
        rows = []
        for _, r in latest.iterrows():
            one = pd.DataFrame([r])
            rows.append({
                "cik": int(r["cik"]), "as_of": r["as_of"].date(), "model_run_id": run_id,
                "p_severe_fall": float(final.predict_proba(one[feats])[:, 1][0]),
                "top_drivers": model.top_drivers(final, one, feats, panel),
            })
        db.upsert(conn, "scores", rows, key=["cik", "as_of", "model_run_id"])
        conn.commit()
    except Exception as exc:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(f"update {S}.model_runs set finished_at = now(), status = 'failed', notes = %s where id = %s",
                        [repr(exc)[:2000], run_id])
        conn.commit()
        raise


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="invest-ml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("companies")
    f = sub.add_parser("fundamentals")
    f.add_argument("--limit", type=int)
    a = sub.add_parser("attention")
    a.add_argument("--since")
    fl = sub.add_parser("filings")
    fl.add_argument("--limit", type=int)
    sub.add_parser("train")
    args = p.parse_args(argv)
    with db.connect() as conn:
        {"companies": cmd_companies, "fundamentals": cmd_fundamentals, "attention": cmd_attention,
         "filings": cmd_filings, "train": cmd_train}[args.cmd](conn, args)


if __name__ == "__main__":
    main()
