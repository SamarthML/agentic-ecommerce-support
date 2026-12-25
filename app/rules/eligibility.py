"""Refund eligibility rules (design rule 1: code decides, not the LLM).

check_refund_eligibility() is a pure function: no database, no clock, no LLM.
The same order and the same today always give the same result.

"eligible" only means the request may be sent to human approval.
It never means a refund is approved.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum

from app.tools.orders import Order, OrderItem

# --- Return policy: the only place these numbers live ----------------------

STANDARD_RETURN_DAYS: int = 30
ELECTRONICS_RETURN_DAYS: int = 15


# --- Enums -------------------------------------------------------------------

class Decision(StrEnum):
    ELIGIBLE = "eligible"          # may go to human approval
    NOT_ELIGIBLE = "not_eligible"
    NEEDS_HUMAN = "needs_human"


class ReasonCode(StrEnum):
    """Why the order got its decision. For code and logs, not shown to customers."""

    ORDER_CANCELLED = "order_cancelled"
    DELIVERY_LATE = "delivery_late"
    NOT_DELIVERED_YET = "not_delivered_yet"
    MISSING_DELIVERY_DATE = "missing_delivery_date"
    DELIVERY_DATE_IN_FUTURE = "delivery_date_in_future"
    NO_ITEMS = "no_items"
    ALL_ITEMS_RETURNABLE = "all_items_returnable"
    NO_ITEMS_RETURNABLE = "no_items_returnable"
    SOME_ITEMS_RETURNABLE = "some_items_returnable"
    UNKNOWN_STATUS = "unknown_status"


class ItemReasonCode(StrEnum):
    """Why one item is or is not returnable."""

    WITHIN_RETURN_WINDOW = "within_return_window"
    RETURN_WINDOW_EXPIRED = "return_window_expired"
    FINAL_SALE = "final_sale"


# --- Results -----------------------------------------------------------------

@dataclass(frozen=True)
class ItemResult:
    product_name: str
    category: str
    returnable: bool
    reason_code: ItemReasonCode
    last_return_date: date | None  # None for final-sale items: no window applies


@dataclass(frozen=True)
class EligibilityResult:
    decision: Decision
    reason_code: ReasonCode
    item_results: tuple[ItemResult, ...] = ()  # empty when items were not checked


# --- Rules -------------------------------------------------------------------

def return_window_days(category: str) -> int:
    """Return the number of days an item of this category can be returned after delivery.

    Ignores capital letters and surrounding spaces: " Electronics " counts as electronics.
    """
    if category.strip().lower() == "electronics":
        return ELECTRONICS_RETURN_DAYS
    return STANDARD_RETURN_DAYS


def check_item(item: OrderItem, delivered_date: date, today: date) -> ItemResult:
    """Decide whether one delivered item is returnable on `today`.

    The last day of the window is included: delivered 30 days ago is still returnable.
    """
    if item.is_final_sale:
        return ItemResult(item.product_name, item.category, False, ItemReasonCode.FINAL_SALE, None)

    last_return_date = delivered_date + timedelta(days=return_window_days(item.category))
    if today <= last_return_date:
        return ItemResult(
            item.product_name, item.category, True,
            ItemReasonCode.WITHIN_RETURN_WINDOW, last_return_date,
        )
    return ItemResult(
        item.product_name, item.category, False,
        ItemReasonCode.RETURN_WINDOW_EXPIRED, last_return_date,
    )


def check_refund_eligibility(order: Order, today: date) -> EligibilityResult:
    """Decide whether a refund request for this order may go to human approval.

    `today` must be the same date that was passed to get_order(), because the
    late-delivery rule trusts order.is_late.
    """
    # Rule 1: cancelled orders cannot be refunded.
    if order.status == "cancelled":
        return EligibilityResult(Decision.NOT_ELIGIBLE, ReasonCode.ORDER_CANCELLED)

    # Rules 2 and 3: not delivered yet.
    if order.status in ("processing", "shipped"):
        if order.is_late:
            return EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.DELIVERY_LATE)
        return EligibilityResult(Decision.NOT_ELIGIBLE, ReasonCode.NOT_DELIVERED_YET)

    # Fail closed: a status these rules do not know about goes to a human.
    if order.status != "delivered":
        return EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.UNKNOWN_STATUS)

    # Rule 4: delivered, but the data does not make sense.
    if order.delivered_date is None:
        return EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.MISSING_DELIVERY_DATE)
    if order.delivered_date > today:
        return EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.DELIVERY_DATE_IN_FUTURE)
    if not order.items:
        return EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.NO_ITEMS)

    # Rule 5: check every item.
    item_results = tuple(check_item(item, order.delivered_date, today) for item in order.items)
    returnable_count = sum(1 for result in item_results if result.returnable)

    # Rule 6: whole orders only in version 1.
    if returnable_count == len(item_results):
        return EligibilityResult(Decision.ELIGIBLE, ReasonCode.ALL_ITEMS_RETURNABLE, item_results)
    if returnable_count == 0:
        return EligibilityResult(Decision.NOT_ELIGIBLE, ReasonCode.NO_ITEMS_RETURNABLE, item_results)
    return EligibilityResult(Decision.NEEDS_HUMAN, ReasonCode.SOME_ITEMS_RETURNABLE, item_results)
