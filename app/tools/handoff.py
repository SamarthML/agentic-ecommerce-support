"""Save a conversation for a human agent."""

import sqlite3
from datetime import datetime, timezone


def utc_now() -> str:
    """The current time as text, for example '2026-03-01T10:00:00+00:00'."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_summary(
    reason: str,
    messages: list[dict[str, str]],
    order: dict | None,
    mentioned_order_id: int | None,
) -> str:
    """Describe the conversation using only stored facts. No LLM, so nothing is invented."""
    if order is not None:
        order_line = f"Order: {order['id']} ({order['status']})"
    elif mentioned_order_id is not None:
        order_line = f"Order: customer mentioned {mentioned_order_id}, not confirmed as theirs"
    else:
        order_line = "Order: none"
    recent = [m["content"] for m in messages if m["role"] == "user"][-5:]
    quotes = "\n".join(f"- {text[:300]}" for text in recent)
    return f"Reason: {reason}\n{order_line}\nLast customer messages:\n{quotes}"


def save_handoff(
    conn: sqlite3.Connection,
    *,
    thread_id: str,
    customer_id: int,
    order_id: int | None,
    reason: str,
    summary: str,
) -> int:
    """Insert one open handoff and return its ID."""
    with conn:  # commits, or rolls back on an error
        cursor = conn.execute(
            "INSERT INTO handoffs (thread_id, customer_id, order_id, reason, summary, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (thread_id, customer_id, order_id, reason, summary, utc_now()),
        )
    return int(cursor.lastrowid)
