"""Tests for order lookup, including customer data isolation."""

import sqlite3
from collections.abc import Iterator
from dataclasses import FrozenInstanceError, fields
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.db.connection import get_connection
from app.db.seed import seed_database
from app.tools.orders import Order, get_order, list_recent_orders

TODAY: date = date(2026, 12, 25)  # also the seed reference date


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A connection to a freshly seeded temporary database."""
    path = tmp_path / "test.db"
    seed_database(path, TODAY)
    connection = get_connection(path)
    yield connection
    connection.close()


# --- get_order: isolation ---------------------------------------------------

def test_own_order_is_returned(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=1, order_id=1042, today=TODAY)
    assert order is not None
    assert order.id == 1042
    assert order.status == "delivered"
    assert order.delivered_date == TODAY - timedelta(days=10)
    assert order.total_cents == 8999
    assert [item.product_name for item in order.items] == ["Trail Running Shoes"]


def test_other_customers_order_returns_none(conn: sqlite3.Connection) -> None:
    # Order 1043 exists, but belongs to customer 2.
    assert get_order(conn, customer_id=1, order_id=1043, today=TODAY) is None


def test_missing_order_returns_none(conn: sqlite3.Connection) -> None:
    assert get_order(conn, customer_id=1, order_id=99999, today=TODAY) is None


def test_missing_and_other_customers_order_look_identical(conn: sqlite3.Connection) -> None:
    other_customers = get_order(conn, customer_id=1, order_id=1043, today=TODAY)
    missing = get_order(conn, customer_id=1, order_id=99999, today=TODAY)
    assert other_customers == missing
    assert other_customers is None


def test_sql_injection_in_order_id_returns_none(conn: sqlite3.Connection) -> None:
    # If this text were pasted into the SQL, "--" would comment out the
    # customer filter and every order would match. With ? it is just a value.
    injected = "1043 OR 1=1 --"
    assert get_order(conn, customer_id=1, order_id=injected, today=TODAY) is None  # type: ignore[arg-type]


# --- get_order: content -----------------------------------------------------

def test_multi_item_order_1052(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=6, order_id=1052, today=TODAY)
    assert order is not None
    assert [(i.product_name, i.category, i.quantity, i.unit_price_cents) for i in order.items] == [
        ("Basic T-Shirt", "clothing", 3, 1499),
        ("Ceramic Mug Set", "home", 2, 2199),
        ("Canvas Sneakers", "shoes", 1, 5499),
    ]
    assert order.total_cents == 3 * 1499 + 2 * 2199 + 5499
    assert order.total_cents == sum(i.quantity * i.unit_price_cents for i in order.items)


def test_final_sale_flag_is_a_bool(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=1, order_id=1053, today=TODAY)
    assert order is not None
    assert [item.is_final_sale for item in order.items] == [False, True]


def test_order_contains_no_personal_details(conn: sqlite3.Connection) -> None:
    field_names = {field.name for field in fields(Order)}
    assert field_names.isdisjoint({"email", "name", "customer_id", "customer_name"})


def test_order_is_frozen(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=1, order_id=1042, today=TODAY)
    assert order is not None
    with pytest.raises(FrozenInstanceError):
        order.status = "cancelled"  # type: ignore[misc]


# --- is_late ----------------------------------------------------------------

def test_late_shipped_order_1054(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=7, order_id=1054, today=TODAY)
    assert order is not None
    assert order.status == "shipped"
    assert order.delivered_date is None
    assert order.is_late is True


def test_on_time_shipped_order_1055(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=7, order_id=1055, today=TODAY)
    assert order is not None
    assert order.is_late is False


def test_order_is_not_late_on_expected_day_but_late_the_day_after(
    conn: sqlite3.Connection,
) -> None:
    # 1055 is expected 2 days after TODAY.
    on_expected_day = get_order(conn, 7, 1055, today=TODAY + timedelta(days=2))
    day_after = get_order(conn, 7, 1055, today=TODAY + timedelta(days=3))
    assert on_expected_day is not None and on_expected_day.is_late is False
    assert day_after is not None and day_after.is_late is True


def test_cancelled_order_is_never_late(conn: sqlite3.Connection) -> None:
    # 1057 was expected yesterday, but cancelled orders are not late.
    order = get_order(conn, customer_id=8, order_id=1057, today=TODAY)
    assert order is not None
    assert order.status == "cancelled"
    assert order.expected_delivery_date < TODAY
    assert order.is_late is False


def test_delivered_order_is_not_late(conn: sqlite3.Connection) -> None:
    order = get_order(conn, customer_id=1, order_id=1042, today=TODAY)
    assert order is not None
    assert order.is_late is False


# --- list_recent_orders -----------------------------------------------------

def test_customer_10_has_no_orders(conn: sqlite3.Connection) -> None:
    assert list_recent_orders(conn, customer_id=10, today=TODAY) == []


def test_recent_orders_newest_first(conn: sqlite3.Connection) -> None:
    orders = list_recent_orders(conn, customer_id=1, limit=20, today=TODAY)
    assert [order.id for order in orders] == [1053, 1042, 1044, 2001, 2010, 2019]
    order_dates = [order.order_date for order in orders]
    assert order_dates == sorted(order_dates, reverse=True)


def test_default_limit_is_five(conn: sqlite3.Connection) -> None:
    orders = list_recent_orders(conn, customer_id=1, today=TODAY)
    assert [order.id for order in orders] == [1053, 1042, 1044, 2001, 2010]


def test_recent_orders_only_include_own_orders(conn: sqlite3.Connection) -> None:
    own_ids = {
        row["id"] for row in conn.execute("SELECT id FROM orders WHERE customer_id = 2")
    }
    orders = list_recent_orders(conn, customer_id=2, limit=20, today=TODAY)
    assert {order.id for order in orders} == own_ids
    assert 1042 not in own_ids  # sanity check: 1042 belongs to customer 1


@pytest.mark.parametrize("limit", [1, 20])
def test_limit_boundaries_are_allowed(conn: sqlite3.Connection, limit: int) -> None:
    orders = list_recent_orders(conn, customer_id=1, limit=limit, today=TODAY)
    assert len(orders) == min(limit, 6)  # customer 1 has 6 orders


@pytest.mark.parametrize("limit", [0, -1, 21, 100, True, 5.0, "5", None])
def test_invalid_limit_raises_value_error(conn: sqlite3.Connection, limit: object) -> None:
    with pytest.raises(ValueError):
        list_recent_orders(conn, customer_id=1, limit=limit, today=TODAY)  # type: ignore[arg-type]


# --- Read-only --------------------------------------------------------------

def test_lookups_do_not_change_the_database(conn: sqlite3.Connection) -> None:
    changes_before = conn.total_changes
    get_order(conn, customer_id=1, order_id=1042, today=TODAY)
    get_order(conn, customer_id=1, order_id=1043, today=TODAY)
    list_recent_orders(conn, customer_id=1, limit=20, today=TODAY)
    assert conn.total_changes == changes_before
