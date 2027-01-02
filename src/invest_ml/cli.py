"""Command line entry point used by the GitHub Actions workflows.

    invest-ml companies            refresh the company list from the SEC
    invest-ml fundamentals [--limit N]
    invest-ml attention [--since YYYY-MM-DD]
    invest-ml filings [--limit N]  text signals from the latest 10-Ks
    invest-ml train                walk-forward test; scores only if the model is accepted
    invest-ml public-float         10-K cover public float, for the replay universe
    invest-ml market-series        T-bill yield (FRED DTB3) and SPY, for the replay
    invest-ml replay [--ranker model|baseline|random] [--seed N] [--end YYYY-MM-DD]
                                   time-machine replay from 2010 (docs/REPLAY.md); paper only
    invest-ml tune                 fixed grid of settings on development years only; logs, never merges
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from . import audit, config, dataset, db, model
from .features import text as text_features
from .sources import gdelt, sec, sec_delistings, wikipedia
from .sources import prices as px

S = config.SCHEMA


def cmd_companies(conn, args) -> None:
    with db.job_log(conn, "companies") as log:
        log["rows"] = db.upsert(conn, "companies", sec.fetch_company_list(), key=["cik"])


def _ciks(conn, limit: int | None, order: str = "random()") -> list[int]:
    with conn.cursor() as cur:
        cur.execute(f"select cik from {S}.companies order by {order}" + (f" limit {int(limit)}" if limit else ""))
        return [r[0] for r in cur.fetchall()]


def _store_accounts(conn, rows: list[dict]) -> int:
    """Save each company's yearly accounts and drop any year its own reports no longer show, so a row written by an
    older parser can't linger. Only touches companies in rows; one with nothing parsed keeps what it had."""
    n = db.upsert(conn, "fundamentals", rows, key=["cik", "fiscal_year"])
    if rows:
        ciks, years = [r["cik"] for r in rows], [r["fiscal_year"] for r in rows]
        with conn.cursor() as cur:
            cur.execute(f"""delete from {S}.fundamentals f where f.cik = any(%s) and not exists (
                select 1 from unnest(%s::int[], %s::int[]) k(cik, y) where k.cik = f.cik and k.y = f.fiscal_year)""",
                        [sorted(set(ciks)), ciks, years])
            if cur.rowcount > 0:
                print(f"Dropped {cur.rowcount} years no longer in a company's own reports")
    return n


def cmd_fundamentals_bulk(conn) -> None:
    """Every company's accounts from the SEC's one bulk file (minutes, not hours)."""
    import json
    import tempfile
    import zipfile

    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    with conn.cursor() as cur:
        cur.execute(f"select cik from {S}.companies")
        wanted = {r[0] for r in cur.fetchall()}
    with db.job_log(conn, "fundamentals_bulk") as log, tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(sec.BULK_FACTS_URL, headers={"User-Agent": ua}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        zf = zipfile.ZipFile(tmp.name)
        batch, done = [], 0
        for name in zf.namelist():
            try:
                cik = int(name.replace("CIK", "").replace(".json", ""))
            except ValueError:
                continue
            if cik not in wanted:
                continue
            try:
                rows = sec.parse_annual_fundamentals(json.loads(zf.read(name)))
            except (KeyError, ValueError):
                continue
            batch.extend(rows)
            done += 1
            if len(batch) >= 5000:
                log["rows"] += _store_accounts(conn, batch)
                conn.commit()
                batch = []
        log["rows"] += _store_accounts(conn, batch)
        print(f"Accounts parsed for {done} of {len(wanted)} companies")


def cmd_fundamentals(conn, args) -> None:
    if getattr(args, "bulk", False):
        return cmd_fundamentals_bulk(conn)
    """Oldest-fetched first, so repeated runs cycle through everyone. Delisted companies are fetched once."""
    todo = dataset._read(conn, f"""
        select c.cik from {S}.companies c
        left join {S}.source_fetches f on f.source = 'sec_facts' and f.key = c.cik::text
        where c.is_active or f.key is null
        order by f.fetched_at nulls first limit {int(args.limit or 6000)}""")
    with db.job_log(conn, "fundamentals") as log:
        for cik in todo["cik"]:
            try:
                rows = sec.parse_annual_fundamentals(sec.fetch_company_facts(int(cik)))
                status = "ok" if rows else "empty"
            except Exception as exc:  # one bad company shouldn't stop the run
                print(f"skip {cik}: {exc}", file=sys.stderr)
                rows, status = [], "failed"
            log["rows"] += db.upsert(conn, "fundamentals", rows, key=["cik", "fiscal_year"])
            _record_fetch(conn, "sec_facts", str(int(cik)), status)
            conn.commit()


def cmd_attention_wikipedia(conn, args) -> None:
    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")  # Wikimedia also asks for a contact
    since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=35)
    with conn.cursor() as cur:
        cur.execute(f"select id, slug, wiki_articles from {S}.themes where active and wiki_articles is not null")
        themes = cur.fetchall()
    with db.job_log(conn, "attention_wikipedia") as log:
        for tid, _slug, arts in themes:
            weeks = wikipedia.fetch_theme_weeks(list(arts), since, date.today(), f"invest-ml research ({ua})")
            rows = [{"theme_id": tid, "source": "wikipedia", **w} for w in weeks]
            log["rows"] += db.upsert(conn, "theme_attention", rows, key=["theme_id", "week_start", "source"])
            conn.commit()


def cmd_attention(conn, args) -> None:
    if getattr(args, "source", "gdelt") == "wikipedia":
        return cmd_attention_wikipedia(conn, args)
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
                try:
                    text = sec.fetch_document_text(rep["url"])
                except sec.DocumentGone as exc:
                    # A filing the SEC no longer serves (old 0001.txt documents give 404) is skipped,
                    # and the next year is not compared with an older one in its place.
                    print(f"skip {rep['accession']}: {exc}", file=sys.stderr)
                    prev_text = None
                    continue
                except sec.DocumentUnavailable as exc:
                    # The SEC is briefly failing (502 and the like): leave this company's remaining
                    # filings for the next run rather than write any of them without their comparison.
                    print(f"skip {cik} for now: {exc}", file=sys.stderr)
                    break
                if rep["accession"] not in done:
                    sig = text_features.filing_signals(text, prev_text, terms)
                    log["rows"] += db.upsert(conn, "filings_text", [{
                        "accession": rep["accession"], "cik": cik, "form": rep["form"],
                        "filed_on": rep["filed_on"], "fiscal_year": rep["filed_on"].year - 1, **sig,
                    }], key=["accession"])
                prev_text = text
            conn.commit()


def cmd_delistings(conn, args) -> None:
    """Add every company that left the market since 2009, with the reason, from the SEC bulk file."""
    import tempfile

    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    with conn.cursor() as cur:
        cur.execute(f"select cik from {S}.companies where is_active")
        active = {r[0] for r in cur.fetchall()}
    with db.job_log(conn, "delistings") as log, tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(sec_delistings.BULK_URL, headers={"User-Agent": ua}, stream=True, timeout=600) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        rows = [r for r in sec_delistings.iter_bulk(tmp.name, active) if r["delisted_on"] >= date(2008, 1, 1)]
        for i in range(0, len(rows), 1000):
            batch = rows[i:i + 1000]
            db.upsert(conn, "companies", sec_delistings.company_rows(batch), key=["cik"])
            log["rows"] += db.upsert(conn, "delistings", sec_delistings.delisting_rows(batch), key=["cik"])
            conn.commit()
        counts = pd.Series([r["reason"] for r in rows]).value_counts().to_dict()
        print(f"Delisted companies since 2008: {len(rows)} by reason: {counts}")


def _record_fetch(conn, source: str, key: str, status: str) -> None:
    db.upsert(conn, "source_fetches", [{"source": source, "key": key, "fetched_at": datetime.now(UTC), "status": status}],
              key=["source", "key"])


def _store_prices(conn, cik: int, ticker: str, source: str, monthly: pd.DataFrame, method: str, confidence: float) -> int:
    if monthly.empty:
        return 0
    rows = [{"cik": cik, "month_end": m, "close_adj": float(c), "source": source, "ticker": ticker}
            for m, c in zip(monthly["month_end"], monthly["close_adj"], strict=True)]
    n = db.upsert(conn, "prices_monthly", rows, key=["cik", "month_end"])
    db.upsert(conn, "price_ticker_map", [{
        "source": source, "ticker": ticker, "cik": cik, "first_date": monthly["month_end"].min(),
        "last_date": monthly["month_end"].max(), "method": method, "confidence": confidence}],
        key=["source", "ticker", "cik"])
    return n


def _delisted_frame(conn) -> pd.DataFrame:
    df = dataset._read(conn, f"select c.cik, c.name, c.aliases, c.ticker, d.delisted_on, d.distress, d.reason "
                             f"from {S}.companies c join {S}.delistings d using (cik)")
    if not df.empty:
        df["delisted_on"] = pd.to_datetime(df["delisted_on"]).dt.date
    return df


HELD_LIST = "docs/price-list.csv"  # past holdings no real price has checked, most used first, chosen without their returns
LAB_PRICES_END = date(2021, 6, 30)  # nothing later is stored: strategies never see the years after it


def _tiingo_budget(conn, limit: int | None) -> int:
    """Symbols left this month. Every Tiingo job draws on the same free allowance."""
    with conn.cursor() as cur:
        cur.execute(f"select count(*) from {S}.source_fetches where source = 'tiingo' "
                    f"and fetched_at >= date_trunc('month', now())")
        return int(limit or 450) - cur.fetchone()[0]


def held_symbols(c, supported: pd.DataFrame) -> list[str]:
    """Tiingo symbols to ask for a past holding: its own if it is still listed and Tiingo has it from before June 2021,
    otherwise up to two that ended when it left the market and fit its name. None means nothing is spent on it."""
    if pd.isna(c.delisted_on):
        t = str(c.ticker).lower() if isinstance(c.ticker, str) and c.ticker else ""
        s = supported[supported["ticker"].astype(str).str.lower() == t]
        return [t] if t and (s["startDate"].dropna() < LAB_PRICES_END).any() else []
    d = pd.to_datetime(c.delisted_on).date()
    return px.tiingo_candidates(supported, d, c.ticker, names=[c.name, *(c.aliases or [])])[:2]


def cmd_held_prices(conn, args) -> None:
    """Real prices for companies the strategies held, for checking their results only. They go to lab_prices, a table no
    label and no model reads, so the risk model can't change because of which companies a strategy happened to pick."""
    token = config.require(os.environ.get("TIINGO_API_KEY"), "TIINGO_API_KEY")
    budget = _tiingo_budget(conn, args.limit)
    if budget <= 0:
        print("Tiingo budget for this month already used.")
        return
    supported = px.tiingo_supported()
    held = pd.read_csv(HELD_LIST)[["cik"]]
    comp = dataset._read(conn, f"select c.cik, c.name, c.aliases, c.ticker, d.delisted_on from {S}.companies c "
                               f"left join {S}.delistings d using (cik)")
    asked = set(dataset._read(conn, f"select key from {S}.source_fetches where source = 'tiingo' and key like 'held:%'")
                .get("key", pd.Series(dtype=str)))
    found = 0
    with db.job_log(conn, "prices_held") as log:
        for c in held.merge(comp, on="cik").itertuples(index=False):
            for t in [t for t in held_symbols(c, supported) if f"held:{c.cik}:{t}" not in asked]:
                if budget <= 0:
                    return
                budget -= 1
                try:
                    if pd.notna(c.delisted_on):  # a symbol found by date and letters must also carry the company's name
                        meta = px.tiingo_meta(t, token)
                        names = [n for n in [c.name, *(c.aliases or [])] if isinstance(n, str) and n]
                        if not meta or max((px.name_score(meta.get("name"), n) for n in names), default=0) < px.MIN_NAME_SCORE:
                            _record_fetch(conn, "tiingo", f"held:{c.cik}:{t}", "empty")
                            conn.commit()
                            continue
                    m = px.tiingo_monthly(t, token)
                except px.SourceRefused as exc:
                    print(f"Stopping: {exc}. The rest resume next run. Found so far: {found}")
                    return
                m = m[pd.to_datetime(m["month_end"]).dt.date <= LAB_PRICES_END]
                log["rows"] += db.upsert(conn, "lab_prices", [
                    {"cik": int(c.cik), "month_end": d, "close_adj": float(v), "source": "tiingo", "ticker": t}
                    for d, v in zip(m["month_end"], m["close_adj"], strict=True)], key=["cik", "month_end", "source"])
                _record_fetch(conn, "tiingo", f"held:{c.cik}:{t}", "empty" if m.empty else "ok")
                conn.commit()
                found += not m.empty
                if not m.empty:
                    break
        print(f"Past holdings given real prices this run: {found}")


def cmd_prices(conn, args) -> None:
    import time

    import requests

    if args.source == "held":
        return cmd_held_prices(conn, args)
    if args.source == "stooq":
        tickers = dataset._read(conn, f"""
            select c.cik, c.ticker from {S}.companies c
            left join {S}.source_fetches f on f.source = 'stooq' and f.key = c.ticker
            where c.is_active and c.ticker is not null
            order by f.fetched_at nulls first limit {int(args.limit or 3000)}""")
        session = requests.Session()
        with db.job_log(conn, "prices_stooq") as log:
            for cik, ticker in tickers.itertuples(index=False):
                try:
                    m = px.stooq_monthly(ticker, session)
                except px.SourceRefused as exc:
                    print(f"Stopping: {exc}. The rest resume next run.")
                    break
                except requests.RequestException as exc:
                    print(f"skip {ticker}: {exc}", file=sys.stderr)
                    continue
                log["rows"] += _store_prices(conn, int(cik), ticker, "stooq", m, "sec_ticker", 1.0)
                _record_fetch(conn, "stooq", ticker, "ok" if not m.empty else "empty")
                conn.commit()
                time.sleep(1.0)

    elif args.source == "wiki":
        key = config.require(os.environ.get("NASDAQ_DATA_LINK_API_KEY"), "NASDAQ_DATA_LINK_API_KEY")
        delisted = _delisted_frame(conn)
        active = dataset._read(
            conn, f"select cik, ticker, name, aliases from {S}.companies where is_active and ticker is not null")
        by_ticker = {str(t).upper(): (int(c), n, a) for c, t, n, a in active.itertuples(index=False)}
        with db.job_log(conn, "prices_wiki") as log:
            names = px.wiki_names(key)
            print(f"WIKI company names available: {len(names)}")
            series = px.wiki_monthly(px.wiki_download(key))
            matched = unmatched = 0
            for ticker, m in series.items():
                last = m["month_end"].max()
                wiki_name = names.get(ticker, "")
                if last >= date(2018, 3, 1):
                    # still trading at the freeze: same ticker today, and the name must agree (tickers get reused)
                    hit = by_ticker.get(ticker.upper().replace("_", "-"))
                    if hit and not names:
                        score = 0.7  # no WIKI names available: same ticker then and now, lower confidence
                    else:
                        score = max((px.name_score(wiki_name, n) for n in [hit[1], *(hit[2] or [])] if n),
                                    default=0) if hit else 0
                    if hit and score >= px.MIN_NAME_SCORE:
                        matched += 1
                        log["rows"] += _store_prices(conn, hit[0], ticker, "wiki", m, "sec_ticker", round(score, 3))
                        conn.commit()
                    else:
                        unmatched += 1
                    continue
                hit = px.match_ended_series(ticker, wiki_name, last, delisted)
                if not hit:
                    unmatched += 1
                    continue
                matched += 1
                log["rows"] += _store_prices(conn, hit["cik"], ticker, "wiki", m, "name_and_date", hit["confidence"])
                conn.commit()
            print(f"WIKI series: matched {matched}, unmatched {unmatched}")

    elif args.source == "tiingo":
        token = config.require(os.environ.get("TIINGO_API_KEY"), "TIINGO_API_KEY")
        budget = _tiingo_budget(conn, args.limit)
        if budget <= 0:
            print("Tiingo budget for this month already used.")
            return
        supported = px.tiingo_supported()
        todo = dataset._read(conn, f"""
            select c.cik, c.name, c.aliases, c.ticker, d.delisted_on, d.distress
            from {S}.companies c join {S}.delistings d using (cik)
            where not exists (select 1 from {S}.prices_monthly p where p.cik = c.cik)
              and d.delisted_on >= '2017-06-01'
            order by (d.distress is null) desc, d.distress desc nulls first, md5(c.cik::text)""")
        tried = set(dataset._read(conn, f"select key from {S}.source_fetches where source = 'tiingo'")
                    .get("key", pd.Series(dtype=str)))
        extend = dataset._read(conn, f"""
            select c.cik, c.ticker, c.name, c.aliases from {S}.companies c
            where c.is_active and c.ticker is not null
              and not exists (select 1 from {S}.price_ticker_map m where m.cik = c.cik and m.source = 'tiingo')
            order by exists (select 1 from {S}.price_ticker_map w where w.cik = c.cik and w.source = 'wiki') desc,
                     md5(c.cik::text)""")
        with db.job_log(conn, "prices_tiingo") as log:
            for c in todo.itertuples(index=False):
                if budget <= 0:
                    break
                d = pd.to_datetime(c.delisted_on).date()
                names = [c.name, *(c.aliases or [])]
                cands = px.tiingo_candidates(supported, d, c.ticker, names=names)
                for t in [t for t in cands if t not in tried][:2]:
                    try:
                        meta = px.tiingo_meta(t, token)
                    except px.SourceRefused as exc:
                        print(f"Stopping: {exc}")
                        budget = 0
                        break
                    budget -= 1
                    tried.add(t)
                    score = max((px.name_score(meta.get("name"), n) for n in names if isinstance(n, str) and n),
                                default=0.0) if meta else 0
                    if score < px.MIN_NAME_SCORE:
                        _record_fetch(conn, "tiingo", t, "empty")
                        conn.commit()
                        continue
                    m = px.tiingo_monthly(t, token)
                    log["rows"] += _store_prices(conn, int(c.cik), t, "tiingo", m, "name_and_date", round(score, 3))
                    _record_fetch(conn, "tiingo", t, "ok")
                    conn.commit()
                    break
            # then listed companies: WIKI ones first (extends 2009-2018 to today), then a fixed random order
            for c in extend.itertuples(index=False):
                if budget <= 0:
                    break
                t = str(c.ticker).lower()
                if t in tried:
                    continue
                try:
                    m = px.tiingo_monthly(t, token)
                except px.SourceRefused as exc:
                    print(f"Stopping: {exc}")
                    break
                budget -= 1
                tried.add(t)
                log["rows"] += _store_prices(conn, int(c.cik), t, "tiingo", m, "sec_ticker", 1.0)
                _record_fetch(conn, "tiingo", t, "ok" if not m.empty else "empty")
                conn.commit()


def cmd_public_float(conn, args) -> None:
    """Public float from 10-K covers (dei:EntityPublicFloat) for every company, from the SEC bulk file.
    Defines the replay universe without prices (docs/REPLAY.md 2.2). Needs migration 20261215030000."""
    import json
    import tempfile
    import zipfile

    import requests

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    with conn.cursor() as cur:
        cur.execute(f"select cik from {S}.companies")
        wanted = {r[0] for r in cur.fetchall()}
    with db.job_log(conn, "public_float") as log, tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(sec.BULK_FACTS_URL, headers={"User-Agent": ua}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        zf = zipfile.ZipFile(tmp.name)
        batch = []
        for name in zf.namelist():
            try:
                cik = int(name.replace("CIK", "").replace(".json", ""))
            except ValueError:
                continue
            if cik not in wanted:
                continue
            try:
                batch.extend(sec.parse_public_float(json.loads(zf.read(name))))
            except (KeyError, ValueError):
                continue
            if len(batch) >= 5000:
                log["rows"] += db.upsert(conn, "public_float", batch, key=["cik", "float_date"])
                conn.commit()
                batch = []
        log["rows"] += db.upsert(conn, "public_float", batch, key=["cik", "float_date"])


def cmd_market_series(conn, args) -> None:
    """3-month T-bill yield (FRED DTB3, free) and SPY month-end closes (one Tiingo symbol) for the replay.
    Needs migration 20261215030000."""
    with db.job_log(conn, "market_series") as log:
        bills = px.fred_monthly("DTB3")
        log["rows"] += db.upsert(conn, "market_series",
                                 [{"series": "DTB3", "value_date": r.value_date, "value": float(r.value), "source": "fred"}
                                  for r in bills.itertuples(index=False)], key=["series", "value_date"])
        conn.commit()
        token = os.environ.get("TIINGO_API_KEY")
        if not token:
            print("TIINGO_API_KEY not set: SPY skipped")
            return
        spy = px.tiingo_monthly("spy", token)
        log["rows"] += db.upsert(conn, "market_series",
                                 [{"series": "SPY", "value_date": r.month_end, "value": float(r.close_adj),
                                   "source": "tiingo"} for r in spy.itertuples(index=False)],
                                 key=["series", "value_date"])
        _record_fetch(conn, "tiingo", "SPY", "ok" if not spy.empty else "empty")
        conn.commit()


def cmd_labels(conn, args) -> None:
    from . import labels as lab

    dates = dataset.quarter_ends("2009-03-31", date.today().isoformat())
    prices = dataset._read(conn, f"select cik, month_end, close_adj from {S}.prices_monthly")
    dl = dataset._read(conn, f"select cik, delisted_on, distress from {S}.delistings")
    ciks = set(prices["cik"]) | set(dl["cik"]) if not prices.empty or not dl.empty else set()
    by_cik = {k: g for k, g in prices.groupby("cik")} if not prices.empty else {}
    dl_by = {int(r.cik): r for r in dl.itertuples(index=False)} if not dl.empty else {}
    counts: dict[str, int] = {}
    with db.job_log(conn, "labels") as log:
        batch = []
        for cik in ciks:
            p = by_cik.get(cik)
            if p is not None:
                p = p.assign(month_end=pd.to_datetime(p["month_end"]))
            d = dl_by.get(int(cik))
            out = lab.combined_labels(p, dates, pd.Timestamp(d.delisted_on) if d else None,
                                      None if d is None or pd.isna(d.distress) else bool(d.distress))
            for r in out.itertuples(index=False):
                counts[r.source] = counts.get(r.source, 0) + 1
                batch.append({"cik": int(cik), "as_of": r.as_of.date(), "severe_fall": bool(r.severe_fall),
                              "max_drawdown_12m": None if pd.isna(r.max_drawdown_12m) else float(r.max_drawdown_12m),
                              "label_source": r.source})
            if len(batch) >= 5000:
                log["rows"] += db.upsert(conn, "labels", batch, key=["cik", "as_of"])
                conn.commit()
                batch = []
        log["rows"] += db.upsert(conn, "labels", batch, key=["cik", "as_of"])
        print(f"Labels by source: {counts}")


def _float_labels_from_bulk(conn) -> pd.DataFrame:
    """sec_float labels for every company, from the SEC bulk companyfacts file (in memory only)."""
    import json
    import tempfile
    import zipfile

    import requests

    from . import labels as lab

    ua = config.require(config.load().sec_user_agent, "SEC_USER_AGENT")
    with conn.cursor() as cur:
        cur.execute(f"select cik from {S}.companies")
        wanted = {r[0] for r in cur.fetchall()}
    dates = dataset.quarter_ends("2009-03-31", date.today().isoformat())
    parts = []
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with requests.get(sec.BULK_FACTS_URL, headers={"User-Agent": ua}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8 << 20):
                tmp.write(chunk)
        tmp.flush()
        zf = zipfile.ZipFile(tmp.name)
        for name in zf.namelist():
            try:
                cik = int(name.replace("CIK", "").replace(".json", ""))
            except ValueError:
                continue
            if cik not in wanted:
                continue
            try:
                pts = sec.parse_float_per_share(json.loads(zf.read(name)))
            except (KeyError, ValueError):
                continue
            if len(pts) < 2:
                continue
            out = lab.float_labels(pd.DataFrame(pts), dates)
            if not out.empty:
                parts.append(out.assign(cik=cik))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def cmd_train(conn, args) -> None:
    panel = dataset.build_panel(conn)
    float_lab = _float_labels_from_bulk(conn)
    labels_df = dataset._read(conn, f"select cik, as_of, severe_fall, label_source from {S}.labels")
    float_check = dataset.float_label_check(labels_df, float_lab) if not float_lab.empty else {"n_overlap": 0}
    print(f"sec_float labels: {len(float_lab)}; check: {float_check}")
    panel = dataset.add_float_labels(panel, float_lab)
    if panel.empty or "severe_fall" not in panel or panel["severe_fall"].notna().sum() == 0:
        print("No labelled data yet (labels need a price provider). Nothing to train.")
        return
    choice_before = pd.Timestamp("2012-01-01")  # first test year
    feats = dataset.feature_columns(panel, before=choice_before)
    with conn.cursor() as cur:
        cur.execute(f"insert into {S}.model_runs (git_sha, target) values (%s, 'severe_fall') returning id",
                    [os.environ.get("GITHUB_SHA")])
        run_id = cur.fetchone()[0]
    conn.commit()
    try:
        res = model.walk_forward(panel, feats)
        auto_audit = audit.run(panel, feats, res, choice_before)
        print("auto_audit:", json.dumps(auto_audit))
        status = "succeeded" if res.accepted else "rejected"
        with conn.cursor() as cur:
            cur.execute(
                f"update {S}.model_runs set finished_at = now(), status = %s, metrics = %s, "
                f"feature_importance = %s, test_from = %s, test_to = %s, notes = %s where id = %s",
                [status, json.dumps({**res.summary(), "float_label_check": float_check,
                                     "auto_audit": auto_audit}),
                 json.dumps(res.feature_importance),
                 f"{res.by_year[0]['year']}-01-01" if res.by_year else None,
                 f"{res.by_year[-1]['year']}-12-31" if res.by_year else None,
                 f"branch: {os.environ.get('GITHUB_REF_NAME', 'local')}; "
                 f"development test years to {config.DEV_LAST_TEST_YEAR}, locked holdout from "
                 f"{config.HOLDOUT_FIRST_YEAR}; features: {', '.join(feats)}", run_id])
        conn.commit()
        print(json.dumps(res.summary(), indent=2))
        if not res.accepted:
            print("Model did not beat the baseline on unseen years. No scores written.")
            return
        branch = os.environ.get("GITHUB_REF_NAME", "local")
        if branch != "main":
            print(f"Experiment on branch {branch}: accepted, but scores are only written from main.")
            return
        final = model.fit_final(panel, feats)
        latest = panel[panel["as_of"] == panel["as_of"].max()]
        rows = []
        for _, r in latest.iterrows():
            one = pd.DataFrame([r])
            rows.append({
                "cik": int(r["cik"]), "as_of": r["as_of"].date(), "model_run_id": run_id,
                "p_severe_fall": float(res.calibrator.predict(final.predict_proba(one[feats])[:, 1])[0]
                                       if res.calibrator is not None
                                       else final.predict_proba(one[feats])[:, 1][0]),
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


def cmd_replay(conn, args) -> None:
    """Run one replay (docs/REPLAY.md) and write it to the replay tables. Paper only: no orders, and no
    personal data. Reads every input once; the loop then filters each to the decision date."""
    from .features import fundamentals as fmod
    from .replay import asof, loop

    panel = dataset.add_float_labels(dataset.build_panel(conn), _float_labels_from_bulk(conn))  # same labels as main
    fund = dataset._read(conn, f"select * from {S}.fundamentals")
    probe = fmod.annual_features(fund[fund["cik"] == fund["cik"].iloc[0]]) if not fund.empty else pd.DataFrame()
    fund_cols = set(probe.columns)
    feats = [f for f in dataset.feature_columns(panel, before=pd.Timestamp("2012-01-01")) if f in fund_cols]
    inputs = loop.ReplayInputs(
        fund=fund,
        public_float=dataset._read(conn, f"select cik, float_date, value_usd, filed_on from {S}.public_float"),
        delistings=dataset._read(conn, f"select cik, delisted_on, distress from {S}.delistings"),
        panel=panel[["cik", "as_of", *feats, "severe_fall", "label_source", "outcome_known_on"]],
        prices=dataset._read(conn, f"select cik, month_end, close_adj from {S}.prices_monthly"),
        market=dataset._read(conn, f"select series, value_date, value from {S}.market_series"),
        features=feats)
    kind = {"model": "replay", "baseline": "yardstick_baseline", "random": "yardstick_random"}[args.ranker]
    with conn.cursor() as cur:
        cur.execute(f"insert into {S}.replay_runs (git_sha, rules, kind, seed) values (%s, %s, %s, %s) returning id",
                    [os.environ.get("GITHUB_SHA", "local"), json.dumps(asof.rules_dict()), kind, args.seed])
        run_id = cur.fetchone()[0]
    conn.commit()
    try:
        res = loop.run(inputs, end=args.end, ranker=args.ranker, seed=args.seed)

        def rows(frame, cols):
            out = []
            for r in frame.to_dict("records"):
                rec = {"run_id": run_id}
                for c in cols:
                    v = r.get(c)
                    if isinstance(v, pd.Timestamp):
                        v = v.date()
                    elif isinstance(v, dict):
                        v = json.dumps(v)
                    elif v is not None and not isinstance(v, str) and pd.isna(v):
                        v = None
                    rec[c] = v
                out.append(rec)
            return out

        dec = res.decisions.drop_duplicates(subset=["decided_on", "cik"], keep="last")
        db.upsert(conn, "replay_decisions", rows(dec, ["decided_on", "cik", "action", "reason", "predicted_risk",
                                                        "risk_rank", "model_trained_on", "contributions",
                                                        "outcome_known_on", "return_12m", "severe_fall",
                                                        "misleading_feature"]), key=["run_id", "decided_on", "cik"])
        db.upsert(conn, "replay_monthly", rows(res.monthly, ["month_end", "value_usd", "safe_usd", "risky_usd",
                                                             "floor_usd", "risk_budget", "costs_usd", "warm_up",
                                                             "below_floor"]), key=["run_id", "month_end"])
        if not res.positions.empty:
            db.upsert(conn, "replay_positions", rows(res.positions, ["month_end", "cik", "units", "value_usd"]),
                      key=["run_id", "month_end", "cik"])
        if not res.reviews.empty:
            db.upsert(conn, "replay_feature_reviews", rows(res.reviews, ["review_on", "feature", "importance",
                                                                         "ci_low", "ci_high", "decision"]),
                      key=["run_id", "review_on", "feature"])
        with conn.cursor() as cur:
            cur.execute(f"update {S}.replay_runs set finished_at = now(), status = 'succeeded', summary = %s "
                        f"where id = %s", [json.dumps(res.summary, default=str), run_id])
        conn.commit()
        print(json.dumps(res.summary, indent=2, default=str))
    except Exception as exc:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(f"update {S}.replay_runs set finished_at = now(), status = 'failed', notes = %s "
                        f"where id = %s", [repr(exc)[:2000], run_id])
        conn.commit()
        raise


def cmd_tune(conn, args) -> None:
    """Score a fixed grid of model settings on the development years only (tune.py). Logs every setting
    to model_runs with target 'severe_fall:tune'. Never writes scores, never merges, never sees 2022+."""
    from . import tune

    panel = dataset.build_panel(conn)
    panel = dataset.add_float_labels(panel, _float_labels_from_bulk(conn))  # same labels as main
    if panel.empty or "severe_fall" not in panel or panel["severe_fall"].notna().sum() == 0:
        print("No labelled data yet. Nothing to tune.")
        return
    feats = dataset.feature_columns(panel, before=pd.Timestamp("2012-01-01"))
    branch = os.environ.get("GITHUB_REF_NAME", "local")

    def log(r: dict) -> None:
        dev = r["development"]
        status = "succeeded" if r["auc_gain"] is not None else "failed"
        with conn.cursor() as cur:
            cur.execute(
                f"insert into {S}.model_runs (git_sha, target, finished_at, status, metrics, test_from, test_to, notes) "
                f"values (%s, 'severe_fall:tune', now(), %s, %s, %s, %s, %s)",
                [os.environ.get("GITHUB_SHA"), status,
                 json.dumps({"params": r["params"], "development": dev, "by_year": r["by_year"],
                             "accepted": False}),
                 f"{r['years'][0]}-01-01" if r["years"] else None,
                 f"{r['years'][-1]}-12-31" if r["years"] else None,
                 f"tune; branch: {branch}; development years only (to {config.DEV_LAST_TEST_YEAR}), holdout rows "
                 f"dropped; setting: {json.dumps(r['params'], sort_keys=True)}; features: {', '.join(feats)}"])
        conn.commit()
        print(json.dumps({"params": r["params"], "auc_gain": r["auc_gain"], "gain_ci95": r["gain_ci95"]}))

    out = tune.tune(panel, feats, on_result=log)
    cand = out["candidate"]
    print("Candidate for a nightly experiment:" if cand else "No candidate: main's setting stays.",
          json.dumps(cand["params"]) if cand else "")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="invest-ml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("companies")
    f = sub.add_parser("fundamentals")
    f.add_argument("--limit", type=int)
    f.add_argument("--bulk", action="store_true")
    a = sub.add_parser("attention")
    a.add_argument("--since")
    a.add_argument("--source", choices=["gdelt", "wikipedia"], default="gdelt")
    fl = sub.add_parser("filings")
    fl.add_argument("--limit", type=int)
    sub.add_parser("train")
    sub.add_parser("tune")
    sub.add_parser("delistings")
    pr = sub.add_parser("prices")
    pr.add_argument("--source", choices=["wiki", "tiingo", "held"], required=True)
    pr.add_argument("--limit", type=int)
    sub.add_parser("labels")
    sub.add_parser("public-float")
    sub.add_parser("market-series")
    rp = sub.add_parser("replay")
    rp.add_argument("--ranker", choices=["model", "baseline", "random"], default="model")
    rp.add_argument("--seed", type=int)
    rp.add_argument("--end")
    args = p.parse_args(argv)
    with db.connect() as conn:
        {"companies": cmd_companies, "fundamentals": cmd_fundamentals, "attention": cmd_attention,
         "filings": cmd_filings, "train": cmd_train, "tune": cmd_tune, "delistings": cmd_delistings,
         "prices": cmd_prices, "labels": cmd_labels,
         "public-float": cmd_public_float, "market-series": cmd_market_series,
         "replay": cmd_replay}[args.cmd](conn, args)


if __name__ == "__main__":
    main()
