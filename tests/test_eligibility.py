"""Tests for the refund eligibility rules."""

import sqlite3
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.db.connection import get_connection
from app.db.seed import seed_database
from app.rules.eligibility import (
    ELECTRONICS_RETURN_DAYS,
    STANDARD_RETURN_DAYS,
    Decision,
    EligibilityResult,
    ItemReasonCode,
    ReasonCode,
    check_refund_eligibility,
    return_window_days,
)
from app.tools.orders import Order, OrderItem, get_order

TODAY: date = date(2026, 12, 25)  # also the seed reference date


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "test.db"
    seed_database(path, TODAY)
    connection = get_connection(path)
    yield connection
    connection.close()


def check_seed_order(
    conn: sqlite3.Connection, customer_id: int, order_id: int, today: date = TODAY
) -> EligibilityResult:
    """Look up a seed order and check it, passing the same today to both functions."""
    order = get_order(conn, customer_id, order_id, today=today)
    assert order is not None, f"order {order_id} not found for customer {customer_id}"
    return check_refund_eligibility(order, today)


def make_item(category: str = "clothing", is_final_sale: bool = False) -> OrderItem:
    return OrderItem("Test Item", category, 1, 1000, is_final_sale)


def make_order(
    status: str = "delivered",
    delivered_days_ago: int | None = 10,
    items: tuple[OrderItem, ...] = (OrderItem("Test Item", "clothing", 1, 1000, False),),
    is_late: bool = False,
) -> Order:
    """Build an Order by hand. Possible because the rules are a pure function."""
    delivered = None if delivered_days_ago is None else TODAY - timedelta(days=delivered_days_ago)
    return Order(
        id=1,
        status=status,
        order_date=TODAY - timedelta(days=40),
        expected_delivery_date=TODAY - timedelta(days=35),
        delivered_date=delivered,
        total_cents=sum(i.quantity * i.unit_price_cents for i in items),
        is_late=is_late,
        items=items,
    )


# --- Every scenario order from the seed --------------------------------------

@pytest.mark.parametrize(
    ("order_id", "customer_id", "expected_decision", "expected_reason"),
    [
        # eligible
        (1042, 1, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),
        (1043, 2, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),
        (1044, 1, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),  # day 29 of 30
        (1045, 3, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),  # day 30 of 30
        (1047, 4, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),  # day 14 of 15
        (1048, 4, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),  # day 15 of 15
        (1052, 6, Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE),  # multi-item
        # not eligible
        (1046, 3, Decision.NOT_ELIGIBLE, ReasonCode.NO_ITEMS_RETURNABLE),  # day 31 of 30
        (1049, 5, Decision.NOT_ELIGIBLE, ReasonCode.NO_ITEMS_RETURNABLE),  # day 16 of 15
        (1050, 5, Decision.NOT_ELIGIBLE, ReasonCode.NO_ITEMS_RETURNABLE),  # final sale
        (1055, 7, Decision.NOT_ELIGIBLE, ReasonCode.NOT_DELIVERED_YET),    # shipped, on time
        (1056, 8, Decision.NOT_ELIGIBLE, ReasonCode.NOT_DELIVERED_YET),    # processing
        (1057, 8, Decision.NOT_ELIGIBLE, ReasonCode.ORDER_CANCELLED),
        (1058, 9, Decision.NOT_ELIGIBLE, ReasonCode.NO_ITEMS_RETURNABLE),  # day 90
        # needs human
        (1051, 6, Decision.NEEDS_HUMAN, ReasonCode.SOME_ITEMS_RETURNABLE),  # mixed category
        (1053, 1, Decision.NEEDS_HUMAN, ReasonCode.SOME_ITEMS_RETURNABLE),  # one final-sale item
        (1054, 7, Decision.NEEDS_HUMAN, ReasonCode.DELIVERY_LATE),
    ],
)
def test_seed_order_decisions(
    conn: sqlite3.Connection,
    order_id: int,
    customer_id: int,
    expected_decision: Decision,
    expected_reason: ReasonCode,
) -> None:
    result = check_seed_order(conn, customer_id, order_id)
    assert result.decision == expected_decision
    assert result.reason_code == expected_reason


# --- Item results ------------------------------------------------------------

def test_item_results_for_mixed_category_order_1051(conn: sqlite3.Connection) -> None:
    result = check_seed_order(conn, 6, 1051)
    delivered = TODAY - timedelta(days=20)
    assert [(r.category, r.returnable, r.reason_code, r.last_return_date)
            for r in result.item_results] == [
        ("electronics", False, ItemReasonCode.RETURN_WINDOW_EXPIRED, delivered + timedelta(days=15)),
        ("clothing", True, ItemReasonCode.WITHIN_RETURN_WINDOW, delivered + timedelta(days=30)),
    ]


def test_item_results_for_partial_final_sale_order_1053(conn: sqlite3.Connection) -> None:
    result = check_seed_order(conn, 1, 1053)
    assert [(r.returnable, r.reason_code) for r in result.item_results] == [
        (True, ItemReasonCode.WITHIN_RETURN_WINDOW),
        (False, ItemReasonCode.FINAL_SALE),
    ]
    assert result.item_results[1].last_return_date is None


def test_expired_item_reports_last_return_date(conn: sqlite3.Connection) -> None:
    result = check_seed_order(conn, 3, 1046)  # delivered 31 days ago
    assert result.item_results[0].reason_code == ItemReasonCode.RETURN_WINDOW_EXPIRED
    assert result.item_results[0].last_return_date == TODAY - timedelta(days=1)


def test_orders_not_delivered_have_no_item_results(conn: sqlite3.Connection) -> None:
    for customer_id, order_id in [(7, 1054), (7, 1055), (8, 1056), (8, 1057)]:
        assert check_seed_order(conn, customer_id, order_id).item_results == ()


# --- The last day counts -----------------------------------------------------

@pytest.mark.parametrize(
    ("category", "window"),
    [("clothing", STANDARD_RETURN_DAYS), ("electronics", ELECTRONICS_RETURN_DAYS)],
)
def test_last_day_of_window_is_included(category: str, window: int) -> None:
    on_last_day = make_order(delivered_days_ago=window, items=(make_item(category),))
    day_after = make_order(delivered_days_ago=window + 1, items=(make_item(category),))
    assert check_refund_eligibility(on_last_day, TODAY).decision == Decision.ELIGIBLE
    assert check_refund_eligibility(day_after, TODAY).decision == Decision.NOT_ELIGIBLE


def test_delivered_today_is_eligible() -> None:
    order = make_order(delivered_days_ago=0)
    assert check_refund_eligibility(order, TODAY).decision == Decision.ELIGIBLE


# --- Category handling -------------------------------------------------------

@pytest.mark.parametrize("category", ["electronics", "Electronics", " electronics ", "ELECTRONICS\n"])
def test_electronics_window_ignores_case_and_spaces(category: str) -> None:
    assert return_window_days(category) == ELECTRONICS_RETURN_DAYS


@pytest.mark.parametrize("category", ["clothing", "shoes", "home", "Electronic accessories", ""])
def test_other_categories_get_standard_window(category: str) -> None:
    assert return_window_days(category) == STANDARD_RETURN_DAYS


def test_capitalised_electronics_item_gets_15_days_in_full_check() -> None:
    order = make_order(delivered_days_ago=16, items=(make_item(" Electronics "),))
    result = check_refund_eligibility(order, TODAY)
    assert result.decision == Decision.NOT_ELIGIBLE
    assert result.item_results[0].reason_code == ItemReasonCode.RETURN_WINDOW_EXPIRED


def test_policy_constants() -> None:
    assert STANDARD_RETURN_DAYS == 30
    assert ELECTRONICS_RETURN_DAYS == 15


# --- Bad data and unknown status ---------------------------------------------

def test_delivered_without_date_needs_human() -> None:
    result = check_refund_eligibility(make_order(delivered_days_ago=None), TODAY)
    assert result == EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.MISSING_DELIVERY_DATE)


def test_delivery_date_in_future_needs_human() -> None:
    result = check_refund_eligibility(make_order(delivered_days_ago=-1), TODAY)
    assert result == EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.DELIVERY_DATE_IN_FUTURE)


def test_delivered_without_items_needs_human() -> None:
    result = check_refund_eligibility(make_order(items=()), TODAY)
    assert result == EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.NO_ITEMS)


def test_unknown_status_needs_human() -> None:
    result = check_refund_eligibility(make_order(status="returned"), TODAY)
    assert result == EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.UNKNOWN_STATUS)


def test_cancelled_rule_comes_before_bad_data_rules() -> None:
    order = make_order(status="cancelled", delivered_days_ago=None, items=())
    result = check_refund_eligibility(order, TODAY)
    assert result.reason_code == ReasonCode.ORDER_CANCELLED


# --- Purity and the shared today ---------------------------------------------

def test_same_input_gives_same_result(conn: sqlite3.Connection) -> None:
    order = get_order(conn, 6, 1051, today=TODAY)
    assert order is not None
    assert check_refund_eligibility(order, TODAY) == check_refund_eligibility(order, TODAY)


def test_on_time_order_becomes_needs_human_once_late(conn: sqlite3.Connection) -> None:
    # 1055 is expected 2 days after TODAY. Three days later it is late.
    later = TODAY + timedelta(days=3)
    result = check_seed_order(conn, 7, 1055, today=later)
    assert result.decision == Decision.NEEDS_HUMAN
    assert result.reason_code == ReasonCode.DELIVERY_LATE


def test_enum_values_are_plain_strings() -> None:
    assert Decision.ELIGIBLE == "eligible"
    assert ReasonCode.DELIVERY_LATE == "delivery_late"
    assert ItemReasonCode.FINAL_SALE == "final_sale"
