"""Every reply that is written by code instead of the LLM. No database, no clock."""

from datetime import date

from app.rag.retrieve import PolicyResult
from app.tools.orders import Order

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


def policy_reply(text: str, sources: tuple[PolicyResult, ...]) -> str:
    names = ", ".join(f"{source.source} ({source.heading})" for source in sources)
    return f"{text}\n\nSource: {names}"


def ask_for_order_number(orders: list[Order]) -> str:
    lines = [
        f"- {order.id}: {', '.join(item.product_name for item in order.items)} ({order.status})"
        for order in orders
    ]
    return "Which order do you mean? Your recent orders:\n" + "\n".join(lines) + (
        "\nPlease send the order number."
    )
