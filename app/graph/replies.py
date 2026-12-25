"""Every reply that is written by code instead of the LLM. No database, no clock."""

from datetime import date
from typing import Any

from app.rag.retrieve import PolicyResult
from app.rules.eligibility import EligibilityResult, ItemReasonCode, ItemResult, ReasonCode
from app.tools.orders import Order
from app.tools.refunds import RefundRequest

# What a reply means for the customer. The chat page shows a label for the last three.
ANSWERED: str = "answered"
WAITING_FOR_APPROVAL: str = "waiting_for_approval"
NEEDS_PERSON: str = "needs_person"
TRY_LATER: str = "try_later"

TRY_AGAIN_LATER: str = (
    "Sorry, this demo has reached its limit for AI answers. Please try again later."
)
ASK_CLARIFICATION: str = (
    "I'm not sure what you need. Is it about an order, a refund, or our shop policies? "
    "Please tell me in one sentence."
)
OUT_OF_SCOPE: str = (
    "Sorry, I can only help with this shop: your orders, refunds, shipping, returns, "
    "warranty and products."
)
ORDER_NOT_FOUND: str = (
    "I could not find that order number on your account. Please check the number and send it again."
)
NO_ORDERS: str = "I could not find any orders on your account."
HANDOFF_FAILED: str = (
    "Sorry, something went wrong, and I could not pass your request to our support team. "
    "Please try again later."
)
SOMETHING_WENT_WRONG: str = "Sorry, something went wrong. Please try again later."

HANDOFF_ENDING: str = "I have passed this conversation to our support team, and a person will review it."
NOT_COVERED: str = "Our shop policies do not cover this question."
HANDOFF_OPENINGS: dict[str, str] = {
    "customer_asked": "Of course.",
    "still_unclear": "Sorry, I still don't understand what you need.",
    "policy_not_found": NOT_COVERED,
    "policy_not_answerable": NOT_COVERED,
    "policy_check_failed": NOT_COVERED,
    "refund_delivery_late": (
        "Your order is late, and I am sorry about that. A person has to look at refunds for late orders."
    ),
    "refund_some_items_returnable": (
        "Some items in this order can be returned and others cannot, so a person has to decide."
    ),
}
DEFAULT_HANDOFF_OPENING: str = "Sorry, I could not complete this myself."


def format_date(value: date) -> str:
    """date(2026, 3, 1) -> '1 March 2026'."""
    return f"{value.day} {value:%B %Y}"


def format_money(cents: int) -> str:
    return f"${cents // 100:,}.{cents % 100:02d}"


def handoff_reply(reason: str) -> str:
    return f"{HANDOFF_OPENINGS.get(reason, DEFAULT_HANDOFF_OPENING)} {HANDOFF_ENDING}"


def order_status_reply(order: Order) -> str:
    items = ", ".join(f"{item.quantity} x {item.product_name}" for item in order.items)
    title = f"Order {order.id} ({items})" if items else f"Order {order.id}"
    expected = format_date(order.expected_delivery_date)

    if order.is_late:
        return (
            f"{title} is late, and I am sorry about that. Its status is {order.status}, and it "
            f"was expected on {expected}. If you would like a person to look into it, "
            'reply "talk to a person".'
        )
    if order.status == "processing":
        return f"{title} is being prepared and has not shipped yet. Expected delivery: {expected}."
    if order.status == "shipped":
        return f"{title} has shipped and is on its way. Expected delivery: {expected}."
    if order.status == "delivered" and order.delivered_date is not None:
        return f"{title} was delivered on {format_date(order.delivered_date)}."
    if order.status == "cancelled":
        return f"{title} was cancelled and will not be delivered."
    return f"The status of {title} is {order.status}."


def source_list(sources: tuple[PolicyResult, ...]) -> list[dict[str, str]]:
    return [{"source": source.source, "heading": source.heading} for source in sources]


def with_sources(text: str, sources: list[dict[str, str]]) -> str:
    """The reply as plain text for the terminal. The chat page shows sources separately."""
    if not sources:
        return text
    names = ", ".join(f"{source['source']} ({source['heading']})" for source in sources)
    return f"{text}\n\nSource: {names}"


# --- Refunds. No reply may say that money was paid. ----------------------------------

def refund_not_eligible(order_id: int, result: EligibilityResult) -> str:
    opening = f"Order {order_id} cannot be refunded"
    if result.reason_code == ReasonCode.ORDER_CANCELLED:
        return f"{opening} through a return, because it was cancelled."
    if result.reason_code == ReasonCode.NOT_DELIVERED_YET:
        return f"{opening} yet, because it has not been delivered. You can ask again after it arrives."
    reasons = "\n".join(f"- {_item_reason(item)}" for item in result.item_results)
    return f"{opening}:\n{reasons}" if reasons else f"{opening}."


def _item_reason(item: ItemResult) -> str:
    if item.reason_code == ItemReasonCode.FINAL_SALE:
        return f"{item.product_name}: final-sale items cannot be returned."
    if item.last_return_date is not None:
        return f"{item.product_name}: the last day to return it was {format_date(item.last_return_date)}."
    return f"{item.product_name}: it cannot be returned."


def refund_sent_for_review(request: RefundRequest) -> str:
    return (
        f"Your refund request {request.id} for order {request.order_id} "
        f"({format_money(request.amount_cents)}) is waiting for review. A person will approve or "
        "reject it. It is not approved yet."
    )


def refund_waiting(pause: dict[str, Any]) -> str:
    return (
        f"Your refund request {pause['refund_request_id']} for order {pause['order_id']} is still "
        "under review by our support team. I will post the decision in this chat. "
        "For anything else, please start a new chat."
    )


def refund_duplicate(request: RefundRequest) -> str:
    if request.status == "approved":
        return (
            f"Refund request {request.id} for order {request.order_id} was already approved, "
            "so I cannot open another one."
        )
    return (
        f"Order {request.order_id} already has refund request {request.id}, which is still under "
        "review. I did not open another one."
    )


def refund_decided(request: RefundRequest) -> str:
    subject = f"refund request {request.id} for order {request.order_id}"
    if request.status == "approved":
        return (
            f"Our support team approved {subject} ({format_money(request.amount_cents)}). "
            "This demo shop does not move real money, so no payment has been made."
        )
    return f"Our support team rejected {subject}. If you have questions, reply \"talk to a person\"."


def ask_for_order_number(orders: list[Order]) -> str:
    lines = [
        f"- {order.id}: {', '.join(item.product_name for item in order.items)} ({order.status})"
        for order in orders
    ]
    return "Which order do you mean? Your recent orders:\n" + "\n".join(lines) + (
        "\nPlease send the order number."
    )
