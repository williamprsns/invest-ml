"""Small Postgres helpers: connect, upsert rows, and log each job."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from . import config

POOLER_CLUSTERS = ("aws-0", "aws-1")


def connect():
    """Connect with DATABASE_URL if set, else via the Supabase session pooler.

    Pooler mode needs SUPABASE_PROJECT_REF, SUPABASE_REGION and PGPASSWORD (libpq reads it
    from the environment, so the password never appears in a URL or in logs). Older and newer
    Supabase projects sit on different pooler clusters, so both are tried.
    """
    import os

    import psycopg

    url = config.load().database_url
    if url:
        return psycopg.connect(url, autocommit=False)
    ref = config.require(os.environ.get("SUPABASE_PROJECT_REF"), "SUPABASE_PROJECT_REF")
    region = config.require(os.environ.get("SUPABASE_REGION"), "SUPABASE_REGION")
    config.require(os.environ.get("PGPASSWORD"), "PGPASSWORD")
    user = os.environ.get("DB_USER", "invest_ml_writer")
    last_error: Exception | None = None
    for cluster in POOLER_CLUSTERS:
        try:
            return psycopg.connect(
                host=f"{cluster}-{region}.pooler.supabase.com", port=5432, dbname="postgres",
                user=f"{user}.{ref}", sslmode="require", connect_timeout=15, autocommit=False,
            )
        except psycopg.OperationalError as exc:
            last_error = exc
    raise RuntimeError(f"Could not reach the Supabase pooler: {last_error}")


def _adapt(v: Any) -> Any:
    """dicts and lists of dicts go to jsonb columns; lists of plain values go to Postgres arrays."""
    if isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, dict) for x in v)):
        return json.dumps(v)
    return v


def upsert(conn, table: str, rows: Iterable[dict], key: Sequence[str]) -> int:
    """Insert rows into invest_ml.<table>, updating non-key columns on conflict."""
    rows = list(rows)
    if not rows:
        return 0
    cols = list(rows[0].keys())
    updates = [c for c in cols if c not in key]
    col_sql = ", ".join(cols)
    ph = ", ".join(["%s"] * len(cols))
    conflict = ", ".join(key)
    if updates:
        set_sql = ", ".join(f"{c} = excluded.{c}" for c in updates)
        tail = f"on conflict ({conflict}) do update set {set_sql}"
    else:
        tail = f"on conflict ({conflict}) do nothing"
    sql = f"insert into {config.SCHEMA}.{table} ({col_sql}) values ({ph}) {tail}"
    with conn.cursor() as cur:
        cur.executemany(sql, [[_adapt(r.get(c)) for c in cols] for r in rows])
    return len(rows)


_SECRET_PARAM = re.compile(r"(api_key|apikey|token|apiKey)=[^&\s'\")]+")


def redact(text: str) -> str:
    """Strip API keys out of URLs in error messages before they are stored or printed."""
    return _SECRET_PARAM.sub(r"\1=REDACTED", text)


@contextlib.contextmanager
def job_log(conn, job: str) -> Iterator[dict]:
    """Record a job in ingest_log. Yields a dict; set ['rows'] to the number written."""
    with conn.cursor() as cur:
        cur.execute(f"insert into {config.SCHEMA}.ingest_log (job) values (%s) returning id", [job])
        log_id = cur.fetchone()[0]
    conn.commit()
    state = {"rows": 0}
    try:
        yield state
        conn.commit()
        status, err = "succeeded", None
    except Exception as exc:  # record, then re-raise
        conn.rollback()
        status, err = "failed", redact(repr(exc))[:2000]
        raise
    finally:
        with conn.cursor() as cur:
            cur.execute(
                f"update {config.SCHEMA}.ingest_log set finished_at = now(), rows_written = %s, "
                f"status = %s, error = %s where id = %s",
                [state["rows"], status, err, log_id],
            )
        conn.commit()
