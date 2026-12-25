"""Tests for the database schema and connection helper.

Each test gets its own temporary database (pytest's tmp_path fixture),
so tests never touch data/store.db and never affect each other.
"""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.db.connection import get_connection
from app.db.init_db import create_database, list_tables

EXPECTED_TABLES: list[str] = [
    "chat_threads",
    "customers",
    "handoffs",
    "order_items",
    "orders",
    "refund_requests",
]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Create a fresh database in a temporary folder and return its path."""
    path = tmp_path / "test.db"
    create_database(path)
    return path


@pytest.fixture
def connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a connection with one customer (id 1) and one order (id 1042)."""
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO customers (id, name, email, created_at) "
        "VALUES (1, 'Test Customer', 'test@example.com', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO orders (id, customer_id, status, order_date, "
        "expected_delivery_date, delivered_date, total_cents) "
        "VALUES (1042, 1, 'delivered', '2026-01-02', '2026-01-06', '2026-01-05', 4999)"
    )
    conn.commit()
    yield conn
    conn.close()


def insert_refund(conn: sqlite3.Connection, status: str) -> None:
    """Insert a refund request for order 1042 with the given status."""
    conn.execute(
        "INSERT INTO refund_requests (order_id, thread_id, reason, amount_cents, "
        "status, created_at) VALUES (1042, 'thread-1', 'too small', 4999, ?, '2026-01-10')",
        (status,),
    )


def test_all_tables_exist(db_path: Path) -> None:
    assert list_tables(db_path) == EXPECTED_TABLES


def test_create_database_can_run_twice(db_path: Path) -> None:
    create_database(db_path)  # second run must not fail
    assert list_tables(db_path) == EXPECTED_TABLES


def test_get_connection_turns_foreign_keys_on(db_path: Path) -> None:
    conn = get_connection(db_path)
    foreign_keys_setting = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    conn.close()
    assert foreign_keys_setting == 1


def test_order_for_missing_customer_is_rejected(connection: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO orders (id, customer_id, status, order_date, "
            "expected_delivery_date, total_cents) "
            "VALUES (2000, 999, 'processing', '2026-01-02', '2026-01-06', 1000)"
        )


def test_negative_order_total_is_rejected(connection: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO orders (id, customer_id, status, order_date, "
            "expected_delivery_date, total_cents) "
            "VALUES (2001, 1, 'processing', '2026-01-02', '2026-01-06', -100)"
        )


def test_unknown_order_status_is_rejected(connection: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO orders (id, customer_id, status, order_date, "
            "expected_delivery_date, total_cents) "
            "VALUES (2002, 1, 'lost', '2026-01-02', '2026-01-06', 1000)"
        )


def test_second_pending_refund_for_same_order_is_rejected(
    connection: sqlite3.Connection,
) -> None:
    insert_refund(connection, "pending")
    with pytest.raises(sqlite3.IntegrityError):
        insert_refund(connection, "pending")


def test_refund_after_approved_refund_is_rejected(
    connection: sqlite3.Connection,
) -> None:
    insert_refund(connection, "approved")
    with pytest.raises(sqlite3.IntegrityError):
        insert_refund(connection, "pending")


def test_new_refund_allowed_after_rejection(connection: sqlite3.Connection) -> None:
    insert_refund(connection, "rejected")
    insert_refund(connection, "rejected")  # several rejected requests are fine
    insert_refund(connection, "pending")  # and a new request is allowed
    count = connection.execute(
        "SELECT COUNT(*) FROM refund_requests WHERE order_id = 1042"
    ).fetchone()[0]
    assert count == 3


def test_reopening_rejected_refund_is_blocked_while_another_is_active(
    connection: sqlite3.Connection,
) -> None:
    """The index also guards UPDATEs: reopening a rejected request is blocked
    while another request for the same order is active."""
    insert_refund(connection, "rejected")
    insert_refund(connection, "pending")
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE refund_requests SET status = 'approved' WHERE status = 'rejected'"
        )
