"""Small Postgres helpers: connect, upsert rows, and log each job."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from . import config


def connect():
    import psycopg

    url = config.require(config.load().database_url, "DATABASE_URL")
    return psycopg.connect(url, autocommit=False)


def _adapt(v: Any) -> Any:
    if isinstance(v, (dict, list)):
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
        status, err = "failed", repr(exc)[:2000]
        raise
    finally:
        with conn.cursor() as cur:
            cur.execute(
                f"update {config.SCHEMA}.ingest_log set finished_at = now(), rows_written = %s, "
                f"status = %s, error = %s where id = %s",
                [state["rows"], status, err, log_id],
            )
        conn.commit()
