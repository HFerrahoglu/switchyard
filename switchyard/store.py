from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone

SCHEMA = """
create table if not exists requests (
    ts real, tier text, upstream text, model text,
    prompt_tokens integer, completion_tokens integer, cost real,
    latency_ms integer, status integer, cached integer,
    provider text, finish_reason text
);
create table if not exists cache (key text primary key, ts real, body text);
"""

ADDED_COLUMNS = {"provider": "text", "finish_reason": "text"}

MODEL_COLUMNS = (
    "tier", "model", "requests", "cache_hits", "errors", "truncated",
    "prompt_tokens", "completion_tokens", "cost", "avg_latency_ms",
)
PROVIDER_COLUMNS = ("model", "provider", "requests", "truncated", "truncated_rate", "avg_latency_ms", "cost")


def midnight_utc() -> float:
    return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


class Store:
    def __init__(self, path: str) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        existing = {row[1] for row in self.db.execute("pragma table_info(requests)")}
        for column, kind in ADDED_COLUMNS.items():
            if column not in existing:
                self.db.execute(f"alter table requests add column {column} {kind}")
        self.db.commit()

    def log(self, **row) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" * len(row))
        self.db.execute(f"insert into requests ({cols}) values ({marks})", tuple(row.values()))
        self.db.commit()

    def spent_today(self) -> float:
        query = "select coalesce(sum(cost), 0) from requests where ts >= ?"
        return self.db.execute(query, (midnight_utc(),)).fetchone()[0]

    def stats(self) -> list[dict]:
        rows = self.db.execute(
            """
            select tier, model, count(*), sum(cached), sum(status != 200), coalesce(sum(finish_reason = 'length'), 0),
                   sum(prompt_tokens), sum(completion_tokens),
                   round(sum(cost), 6), cast(avg(latency_ms) as integer)
            from requests where ts >= ?
            group by tier, model order by sum(cost) desc
            """,
            (midnight_utc(),),
        ).fetchall()
        return [dict(zip(MODEL_COLUMNS, row)) for row in rows]

    def provider_stats(self) -> list[dict]:
        rows = self.db.execute(
            """
            select model, provider, count(*), sum(finish_reason = 'length'),
                   round(avg(finish_reason = 'length'), 4), cast(avg(latency_ms) as integer), round(sum(cost), 6)
            from requests where ts >= ? and provider is not null and status = 200
            group by model, provider order by model, count(*) desc
            """,
            (midnight_utc(),),
        ).fetchall()
        return [dict(zip(PROVIDER_COLUMNS, row)) for row in rows]

    @staticmethod
    def cache_key(tier: str, body: dict) -> str:
        return hashlib.sha256(json.dumps([tier, body], sort_keys=True).encode()).hexdigest()

    def cache_get(self, key: str, ttl: int) -> dict | None:
        query = "select body from cache where key = ? and ts >= ?"
        row = self.db.execute(query, (key, time.time() - ttl)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_put(self, key: str, body: dict) -> None:
        self.db.execute("insert or replace into cache values (?, ?, ?)", (key, time.time(), json.dumps(body)))
        self.db.commit()
