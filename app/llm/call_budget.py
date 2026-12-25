"""One shared counter for every real Groq call: website, terminal chat, evals and tests.

Every HTTP attempt first reserves a place in data/groq_calls.db, including the SDK's
hidden retries, because the hooks run inside httpx. SQLite lets only one process write
at a time, so two programs can never take the same place. Only the time, status and
token count are stored: never the key or the message.
"""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

import httpx
from groq import DefaultHttpxClient

from app.db.connection import PROJECT_ROOT

CALL_DB: Path = PROJECT_ROOT / "data" / "groq_calls.db"
MIN_SECONDS_BETWEEN_CALLS: float = 7.0
DAILY_LIMIT: int = 95  # attempts in the last 24 hours; Groq's own limit is 100
DAY_SECONDS: float = 24 * 60 * 60

# When the current message must have started its last call. None means no limit (evals).
_deadline: ContextVar[float | None] = ContextVar("groq_deadline", default=None)


class CallRefusedError(RuntimeError):
    """Our own counter stopped a call before it was sent."""

    def __init__(self, reason: Literal["daily_limit", "too_busy"]) -> None:
        super().__init__(f"Groq call not sent: {reason}")
        self.reason = reason


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Refuse calls that could only start later than this many seconds from now."""
    token = _deadline.set(time.time() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


class CallBudget:
    def __init__(self, db_path: Path = CALL_DB, limit: int = DAILY_LIMIT) -> None:
        self.db_path = db_path
        self.limit = limit
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS groq_calls (id INTEGER PRIMARY KEY, "
                "start_at REAL NOT NULL, status INTEGER, total_tokens INTEGER)"
            )

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One write transaction. IMMEDIATE makes other processes wait their turn."""
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        finally:
            conn.close()  # without COMMIT, nothing is saved

    @staticmethod
    def _count(conn: sqlite3.Connection) -> int:
        since = time.time() - DAY_SECONDS
        return conn.execute("SELECT COUNT(*) FROM groq_calls WHERE start_at > ?", (since,)).fetchone()[0]

    def used_today(self) -> int:
        """Attempts in the last 24 hours."""
        with self._open() as conn:
            return self._count(conn)

    def check(self, calls: int) -> None:
        """Raise CallRefusedError unless this many more calls still fit. For evals."""
        if self.used_today() + calls > self.limit:
            raise CallRefusedError("daily_limit")

    def reserve(self) -> tuple[int, float]:
        """Take the next free place. Returns its ID and the time when the call may start."""
        with self._open() as conn:
            if self._count(conn) >= self.limit:
                raise CallRefusedError("daily_limit")
            last = conn.execute("SELECT MAX(start_at) FROM groq_calls").fetchone()[0]
            start_at = max(time.time(), (last or 0.0) + MIN_SECONDS_BETWEEN_CALLS)
            deadline = _deadline.get()
            if deadline is not None and start_at > deadline:
                raise CallRefusedError("too_busy")
            cursor = conn.execute("INSERT INTO groq_calls (start_at) VALUES (?)", (start_at,))
            return int(cursor.lastrowid), start_at

    def before_request(self, request: httpx.Request) -> None:
        """httpx hook: reserve a place, then wait for it without blocking the database."""
        call_id, start_at = self.reserve()
        request.extensions["groq_call_id"] = call_id
        time.sleep(max(0.0, start_at - time.time()))

    def after_response(self, response: httpx.Response) -> None:
        """httpx hook: record the status and token count."""
        response.read()
        usage = (response.json().get("usage") or {}) if response.status_code == 200 else {}
        with self._open() as conn:
            conn.execute(
                "UPDATE groq_calls SET status = ?, total_tokens = ? WHERE id = ?",
                (response.status_code, usage.get("total_tokens"),
                 response.request.extensions["groq_call_id"]),
            )

    def http_client(self, transport: httpx.BaseTransport | None = None) -> httpx.Client:
        """An HTTP client that counts and paces every attempt. Tests pass a fake transport."""
        hooks = {"request": [self.before_request], "response": [self.after_response]}
        if transport is not None:
            return DefaultHttpxClient(event_hooks=hooks, transport=transport)
        return DefaultHttpxClient(event_hooks=hooks)

    def last_total_tokens(self) -> int | None:
        """Tokens used by the latest call, or None if it failed."""
        with self._open() as conn:
            row = conn.execute("SELECT total_tokens FROM groq_calls ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else None
