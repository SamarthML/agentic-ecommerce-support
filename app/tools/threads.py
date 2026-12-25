"""Which customer owns which conversation."""

import sqlite3

from app.tools.handoff import utc_now


class ThreadAccessError(PermissionError):
    """This customer may not use this conversation."""

    def __init__(self) -> None:
        super().__init__("This conversation is not available.")


def thread_owner(conn: sqlite3.Connection, thread_id: str) -> int | None:
    row = conn.execute(
        "SELECT customer_id FROM chat_threads WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    return row["customer_id"] if row else None


def claim_thread(conn: sqlite3.Connection, thread_id: str, customer_id: int) -> None:
    """Make the customer the owner of a new thread. Raise ThreadAccessError if it is taken.

    INSERT OR IGNORE never replaces an owner, even if two customers try at once.
    """
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_threads (thread_id, customer_id, created_at) "
            "VALUES (?, ?, ?)",
            (thread_id, customer_id, utc_now()),
        )
    if thread_owner(conn, thread_id) != customer_id:
        raise ThreadAccessError
