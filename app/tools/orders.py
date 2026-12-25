"""Read-only order lookup for one customer.

Security rule (design rule 2): customer_id comes from the API session, never
from the LLM or the message. Every query below filters by customer_id inside
the SQL, using ? placeholders, so another customer's order is never even read.
A missing order and another customer's order both return None, so a caller
cannot tell which order IDs exist.
"""

import sqlite3
from dataclasses import dataclass
from datetime import date

MIN_LIMIT: int = 1
MAX_LIMIT: int = 20
STATUSES_THAT_CAN_BE_LATE: tuple[str, ...] = ("processing", "shipped")


@dataclass(frozen=True)
class OrderItem:
    product_name: str
    category: str
    quantity: int
    unit_price_cents: int
    is_final_sale: bool


@dataclass(frozen=True)
class Order:
    id: int
    status: str
    order_date: date
    expected_delivery_date: date
    delivered_date: date | None
    total_cents: int
    is_late: bool
    items: tuple[OrderItem, ...]


# --- Private helpers ---------------------------------------------------------

ORDER_COLUMNS: str = (
    "id, status, order_date, expected_delivery_date, delivered_date, total_cents"
)


def _is_late(status: str, expected_delivery_date: date, today: date) -> bool:
    """An order is late if it is not delivered or cancelled and today is past the expected date."""
    return status in STATUSES_THAT_CAN_BE_LATE and today > expected_delivery_date


def _fetch_items(
    conn: sqlite3.Connection, customer_id: int, order_id: int
) -> tuple[OrderItem, ...]:
    """Return the items of one order, filtered by customer through a JOIN on orders."""
    rows = conn.execute(
        "SELECT i.product_name, i.category, i.quantity, i.unit_price_cents, i.is_final_sale "
        "FROM order_items i JOIN orders o ON o.id = i.order_id "
        "WHERE i.order_id = ? AND o.customer_id = ? "
        "ORDER BY i.id",
        (order_id, customer_id),
    ).fetchall()
    return tuple(
        OrderItem(
            product_name=row["product_name"],
            category=row["category"],
            quantity=row["quantity"],
            unit_price_cents=row["unit_price_cents"],
            is_final_sale=bool(row["is_final_sale"]),
        )
        for row in rows
    )


def _row_to_order(
    conn: sqlite3.Connection, customer_id: int, row: sqlite3.Row, today: date
) -> Order:
    """Turn one orders row into an Order, converting text dates and adding items."""
    expected = date.fromisoformat(row["expected_delivery_date"])
    delivered = date.fromisoformat(row["delivered_date"]) if row["delivered_date"] else None
    return Order(
        id=row["id"],
        status=row["status"],
        order_date=date.fromisoformat(row["order_date"]),
        expected_delivery_date=expected,
        delivered_date=delivered,
        total_cents=row["total_cents"],
        is_late=_is_late(row["status"], expected, today),
        items=_fetch_items(conn, customer_id, row["id"]),
    )


# --- Public functions --------------------------------------------------------

def get_order(
    conn: sqlite3.Connection,
    customer_id: int,
    order_id: int,
    today: date | None = None,
) -> Order | None:
    """Return the customer's order with its items, or None.

    None means "not found for this customer": the order may not exist,
    or it may belong to someone else. Both cases look the same on purpose.
    """
    if today is None:
        today = date.today()

    row = conn.execute(
        f"SELECT {ORDER_COLUMNS} FROM orders WHERE id = ? AND customer_id = ?",
        (order_id, customer_id),
    ).fetchone()
    if row is None:
        return None
    return _row_to_order(conn, customer_id, row, today)


def list_recent_orders(
    conn: sqlite3.Connection,
    customer_id: int,
    limit: int = 5,
    today: date | None = None,
) -> list[Order]:
    """Return up to `limit` of the customer's orders, newest first, or an empty list.

    Raises ValueError if limit is not an integer from 1 to 20.
    """
    # bool is a subclass of int in Python (True == 1), so reject it explicitly.
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError(f"limit must be an integer, got {limit!r}")
    if not MIN_LIMIT <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}, got {limit}")
    if today is None:
        today = date.today()

    rows = conn.execute(
        f"SELECT {ORDER_COLUMNS} FROM orders WHERE customer_id = ? "
        "ORDER BY order_date DESC, id DESC LIMIT ?",
        (customer_id, limit),
    ).fetchall()
    return [_row_to_order(conn, customer_id, row, today) for row in rows]
