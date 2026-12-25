"""Save and read refund requests. Nothing here moves money.

decide_refund_request() is called only by app/approvals.py, never by the graph.
"""

import sqlite3
from dataclasses import dataclass
from typing import Literal

from app.tools.handoff import utc_now
from app.tools.orders import Order

MAX_REASON_CHARS: int = 500

RefundDecision = Literal["approved", "rejected"]


@dataclass(frozen=True)
class RefundRequest:
    id: int
    order_id: int
    customer_id: int
    thread_id: str
    reason: str
    amount_cents: int
    status: str
    created_at: str
    decided_at: str | None
    decided_by: str | None


SELECT_REQUEST: str = (
    "SELECT r.id, r.order_id, o.customer_id, r.thread_id, r.reason, r.amount_cents, r.status, "
    "r.created_at, r.decided_at, r.decided_by "
    "FROM refund_requests r JOIN orders o ON o.id = r.order_id "
)


def _to_request(row: sqlite3.Row | None) -> RefundRequest | None:
    return RefundRequest(**dict(row)) if row is not None else None


# --- For one customer ------------------------------------------------------------

def get_customer_refund(
    conn: sqlite3.Connection, customer_id: int, request_id: int
) -> RefundRequest | None:
    return _to_request(conn.execute(
        SELECT_REQUEST + "WHERE r.id = ? AND o.customer_id = ?", (request_id, customer_id)
    ).fetchone())


def get_active_refund(
    conn: sqlite3.Connection, customer_id: int, order_id: int
) -> RefundRequest | None:
    """The pending or approved request for this order. The schema allows only one."""
    return _to_request(conn.execute(
        SELECT_REQUEST
        + "WHERE r.order_id = ? AND o.customer_id = ? AND r.status IN ('pending', 'approved')",
        (order_id, customer_id),
    ).fetchone())


def create_refund_request(
    conn: sqlite3.Connection, customer_id: int, order: Order, thread_id: str, reason: str
) -> RefundRequest:
    """Save a pending request, or return the active one that already exists.

    The unique index decides, not a check before the insert, so two requests at the
    same moment cannot both be saved.
    """
    try:
        with conn:
            conn.execute(
                "INSERT INTO refund_requests (order_id, thread_id, reason, amount_cents, created_at) "
                "SELECT id, ?, ?, total_cents, ? FROM orders WHERE id = ? AND customer_id = ?",
                (thread_id, reason[:MAX_REASON_CHARS], utc_now(), order.id, customer_id),
            )
    except sqlite3.IntegrityError:
        pass  # an active request exists: return it below
    request = get_active_refund(conn, customer_id, order.id)
    if request is None:
        raise LookupError("the refund request was not saved")
    return request


# --- For the support team ----------------------------------------------------------

def get_refund_request(conn: sqlite3.Connection, request_id: int) -> RefundRequest | None:
    return _to_request(conn.execute(SELECT_REQUEST + "WHERE r.id = ?", (request_id,)).fetchone())


def list_pending_refunds(conn: sqlite3.Connection) -> list[RefundRequest]:
    rows = conn.execute(SELECT_REQUEST + "WHERE r.status = 'pending' ORDER BY r.id").fetchall()
    return [RefundRequest(**dict(row)) for row in rows]


def decide_refund_request(
    conn: sqlite3.Connection, request_id: int, decision: RefundDecision, decided_by: str
) -> bool:
    """Record the decision. False if the request was not pending any more."""
    with conn:
        cursor = conn.execute(
            "UPDATE refund_requests SET status = ?, decided_at = ?, decided_by = ? "
            "WHERE id = ? AND status = 'pending'",
            (decision, utc_now(), decided_by, request_id),
        )
    return cursor.rowcount == 1
