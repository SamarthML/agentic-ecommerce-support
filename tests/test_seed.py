"""Tests for the seed data.

Each test seeds its own temporary database with a fixed reference date,
so results never depend on the day the tests run.
"""

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from app.db import seed
from app.db.connection import get_connection
from app.db.seed import SeedItem, SeedOrder, seed_database

REFERENCE_DATE: date = date(2026, 12, 25)
TABLES: list[str] = ["customers", "orders", "order_items", "refund_requests", "handoffs", "chat_threads"]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """A temporary database seeded once with REFERENCE_DATE."""
    path = tmp_path / "test.db"
    seed_database(path, REFERENCE_DATE)
    return path


def count_rows(db_path: Path, table: str) -> int:
    """Return the number of rows in one table."""
    conn = get_connection(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def dump_all_tables(db_path: Path) -> dict[str, list[tuple]]:
    """Return every row of every table, in insertion order, for exact comparison."""
    conn = get_connection(db_path)
    try:
        return {
            table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in TABLES
        }
    finally:
        conn.close()


def days_since_delivery(db_path: Path, order_id: int, reference_date: date) -> int:
    """Return how many days before reference_date the order was delivered."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT delivered_date FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
    finally:
        conn.close()
    return (reference_date - date.fromisoformat(row["delivered_date"])).days


# --- Counts -----------------------------------------------------------------

def test_customer_and_order_counts(db_path: Path) -> None:
    assert count_rows(db_path, "customers") == 10
    assert count_rows(db_path, "orders") == 40


def test_customer_10_has_no_orders(db_path: Path) -> None:
    conn = get_connection(db_path)
    count = conn.execute("SELECT COUNT(*) FROM orders WHERE customer_id = 10").fetchone()[0]
    conn.close()
    assert count == 0


def test_all_emails_use_example_com(db_path: Path) -> None:
    conn = get_connection(db_path)
    emails = [row["email"] for row in conn.execute("SELECT email FROM customers")]
    conn.close()
    assert all(email.endswith("@example.com") for email in emails)


# --- Totals and statuses ----------------------------------------------------

def test_every_order_total_equals_sum_of_items(db_path: Path) -> None:
    conn = get_connection(db_path)
    mismatches = conn.execute(
        "SELECT o.id, o.total_cents, SUM(i.quantity * i.unit_price_cents) AS items_sum "
        "FROM orders o JOIN order_items i ON i.order_id = o.id "
        "GROUP BY o.id HAVING o.total_cents != items_sum"
    ).fetchall()
    orders_without_items = conn.execute(
        "SELECT COUNT(*) FROM orders o "
        "WHERE NOT EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.id)"
    ).fetchone()[0]
    conn.close()
    assert [tuple(row) for row in mismatches] == []
    assert orders_without_items == 0


def test_delivered_date_set_only_for_delivered_orders(db_path: Path) -> None:
    conn = get_connection(db_path)
    wrong = conn.execute(
        "SELECT id, status, delivered_date FROM orders "
        "WHERE (status = 'delivered' AND delivered_date IS NULL) "
        "   OR (status != 'delivered' AND delivered_date IS NOT NULL)"
    ).fetchall()
    conn.close()
    assert [tuple(row) for row in wrong] == []


# --- Boundary dates ---------------------------------------------------------

@pytest.mark.parametrize("reference_date", [REFERENCE_DATE, date(2027, 3, 1)])
@pytest.mark.parametrize(
    ("order_id", "expected_days", "expected_category"),
    [
        (1044, 29, "clothing"),
        (1045, 30, "clothing"),
        (1046, 31, "shoes"),
        (1047, 14, "electronics"),
        (1048, 15, "electronics"),
        (1049, 16, "electronics"),
    ],
)
def test_limit_orders_sit_on_the_boundaries(
    tmp_path: Path,
    reference_date: date,
    order_id: int,
    expected_days: int,
    expected_category: str,
) -> None:
    path = tmp_path / "test.db"
    seed_database(path, reference_date)
    assert days_since_delivery(path, order_id, reference_date) == expected_days

    conn = get_connection(path)
    categories = [
        row["category"]
        for row in conn.execute("SELECT category FROM order_items WHERE order_id = ?", (order_id,))
    ]
    conn.close()
    assert categories == [expected_category]


# --- Determinism and re-running ---------------------------------------------

def test_same_reference_date_gives_same_data(tmp_path: Path) -> None:
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"
    seed_database(first, REFERENCE_DATE)
    seed_database(second, REFERENCE_DATE)
    assert dump_all_tables(first) == dump_all_tables(second)


def test_rerun_resets_without_duplicates(db_path: Path) -> None:
    before = dump_all_tables(db_path)
    seed_database(db_path, REFERENCE_DATE)
    assert count_rows(db_path, "customers") == 10
    assert count_rows(db_path, "orders") == 40
    assert dump_all_tables(db_path) == before


def test_rerun_clears_refunds_and_handoffs(db_path: Path) -> None:
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO refund_requests (order_id, thread_id, reason, amount_cents, created_at) "
        "VALUES (1042, 'thread-1', 'too small', 8999, '2026-12-25')"
    )
    conn.execute(
        "INSERT INTO handoffs (thread_id, customer_id, reason, summary, created_at) "
        "VALUES ('thread-2', 1, 'user_request', 'wants a person', '2026-12-25')"
    )
    conn.commit()
    conn.close()

    seed_database(db_path, REFERENCE_DATE)
    assert count_rows(db_path, "refund_requests") == 0
    assert count_rows(db_path, "handoffs") == 0


def test_failed_seed_leaves_old_data_unchanged(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = dump_all_tables(db_path)

    real_build_orders = seed.build_orders

    def build_orders_with_bad_last_order(reference_date: date) -> list[SeedOrder]:
        bad_order = SeedOrder(
            id=9999,
            customer_id=999,  # no such customer -> foreign key error
            status="processing",
            order_date=reference_date,
            expected_delivery_date=reference_date,
            delivered_date=None,
            items=(SeedItem("Broken Item", "home", 1, 100),),
        )
        return real_build_orders(reference_date) + [bad_order]

    monkeypatch.setattr(seed, "build_orders", build_orders_with_bad_last_order)

    with pytest.raises(sqlite3.IntegrityError):
        seed_database(db_path, date(2027, 1, 1))  # different date, so changes would show

    assert dump_all_tables(db_path) == before
