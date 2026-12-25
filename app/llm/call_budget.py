"""One shared counter for every real Groq call: website, terminal chat, evals and tests.

Every HTTP attempt first reserves a place in data/groq_calls.db, including the SDK's
hidden retries, because the hooks run inside httpx. SQLite lets only one process write
at a time, so two programs can never take the same place. Only the time, status and
token counts are stored: never the key or the message.

The pace is a rolling limit: in any 60 seconds, at most 8 calls and 7,000 tokens. The real
token count is only known after the reply, so a call first reserves a careful estimate,
and the real number replaces it.
"""

import json
import math
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

import httpx
from groq import DefaultHttpxClient

from app.db.connection import DATA_DIR

CALL_DB: Path = DATA_DIR / "groq_calls.db"
WINDOW_SECONDS: float = 60.0
CALLS_PER_WINDOW: int = 8       # Groq's own limit is 10 a minute
TOKENS_PER_WINDOW: int = 7000   # Groq's own limit is 8,000 a minute
DAILY_LIMIT: int = 95  # attempts in the last 24 hours; Groq's own limit is 100
DAY_SECONDS: float = 24 * 60 * 60

# Real classifier calls used about 4.7 characters per token, counting the schema and
# Groq's own message wrapping. 4 is a careful estimate for our English text. Customer
# text can be anything, so it counts as 1 token per 2 bytes.
CHARS_PER_TOKEN: float = 4.0
CUSTOMER_BYTES_PER_TOKEN: float = 2.0

# When the current message must have started its last call. None means no limit (evals).
_deadline: ContextVar[float | None] = ContextVar("groq_deadline", default=None)


class CallRefusedError(RuntimeError):
    """Our own counter stopped a call before it was sent."""

    def __init__(self, reason: Literal["daily_limit", "too_busy", "too_large"]) -> None:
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


def estimate_request_tokens(request: httpx.Request) -> int:
    """The most tokens this request should use: the prompt, the schema and the longest reply."""
    body = json.loads(request.read() or b"{}")
    ours = json.dumps(body.get("response_format", {}))
    customer = 0
    for message in body.get("messages", []):
        if message["role"] == "system":
            ours += message["content"]
        else:
            customer += len(message["content"].encode("utf-8"))
    prompt = len(ours) / CHARS_PER_TOKEN + customer / CUSTOMER_BYTES_PER_TOKEN
    return math.ceil(prompt) + int(body.get("max_completion_tokens") or 0)


class CallBudget:
    def __init__(self, db_path: Path = CALL_DB, limit: int = DAILY_LIMIT) -> None:
        self.db_path = db_path
        self.limit = limit
        # For evals: how long this object's calls waited for our limit, or after a 429 from Groq.
        self.waited_seconds: float = 0.0
        self._refused_at: float | None = None  # when Groq last answered 429
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS groq_calls (id INTEGER PRIMARY KEY, "
                "start_at REAL NOT NULL, status INTEGER, total_tokens INTEGER, "
                "reserved_tokens INTEGER)"
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(groq_calls)")}
            if "reserved_tokens" not in columns:  # a counter file made before the rolling limit
                conn.execute("ALTER TABLE groq_calls ADD COLUMN reserved_tokens INTEGER")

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

    def fits_at(self, calls: int) -> float:
        """The time from which this many calls fit in the daily limit. For evals."""
        if calls > self.limit:
            raise ValueError(f"{calls} calls never fit in a limit of {self.limit}")
        now = time.time()
        with self._open() as conn:
            starts = [row[0] for row in conn.execute(
                "SELECT start_at FROM groq_calls WHERE start_at > ? ORDER BY start_at", (now - DAY_SECONDS,)
            )]
        too_many = len(starts) + calls - self.limit  # so many old calls must leave the 24 hours
        return starts[too_many - 1] + DAY_SECONDS if too_many > 0 else now

    @staticmethod
    def _earliest_start(conn: sqlite3.Connection, calls: int, tokens: int) -> float:
        """When this many calls and tokens fit into the last 60 seconds.

        Never earlier than a place that is already taken, so a new call cannot
        land inside a minute that was checked before.
        """
        start = time.time()
        recent = conn.execute(
            "SELECT start_at, COALESCE(total_tokens, reserved_tokens, 0) FROM groq_calls "
            "WHERE start_at > ? ORDER BY start_at",
            (start - WINDOW_SECONDS,),
        ).fetchall()
        if recent:
            start = max(start, recent[-1][0])
        while recent and (
            len(recent) + calls > CALLS_PER_WINDOW
            or sum(used for _, used in recent) + tokens > TOKENS_PER_WINDOW
        ):
            oldest, _ = recent.pop(0)
            start = max(start, oldest + WINDOW_SECONDS)
        return start

    def wait_for_room(self, calls: int, tokens: int) -> None:
        """Sleep until this many calls should fit. For evals, so that replies are timed fairly."""
        with self._open() as conn:
            start_at = self._earliest_start(conn, calls, tokens)
        time.sleep(max(0.0, start_at - time.time()))

    def reserve(self, tokens: int = 0) -> tuple[int, float]:
        """Take the next free place. Returns its ID and the time when the call may start."""
        if tokens > TOKENS_PER_WINDOW:
            raise CallRefusedError("too_large")  # it would never fit
        with self._open() as conn:
            if self._count(conn) >= self.limit:
                raise CallRefusedError("daily_limit")
            start_at = self._earliest_start(conn, 1, tokens)
            deadline = _deadline.get()
            if deadline is not None and start_at > deadline:
                raise CallRefusedError("too_busy")
            cursor = conn.execute(
                "INSERT INTO groq_calls (start_at, reserved_tokens) VALUES (?, ?)", (start_at, tokens)
            )
            return int(cursor.lastrowid), start_at

    def before_request(self, request: httpx.Request) -> None:
        """httpx hook: reserve a place, then wait for it without blocking the database."""
        is_retry = request.headers.get("x-stainless-retry-count", "0") != "0"  # set by the SDK
        if is_retry and self._refused_at is not None:
            self.waited_seconds += time.time() - self._refused_at
        self._refused_at = None
        call_id, start_at = self.reserve(estimate_request_tokens(request))
        request.extensions["groq_call_id"] = call_id
        wait = max(0.0, start_at - time.time())
        self.waited_seconds += wait
        time.sleep(wait)

    def after_response(self, response: httpx.Response) -> None:
        """httpx hook: record the status and token count."""
        response.read()
        if response.status_code == 429:
            self._refused_at = time.time()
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
