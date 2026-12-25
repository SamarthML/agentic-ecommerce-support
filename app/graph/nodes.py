"""The steps of the graph.

Each node reads the state and the trusted context, and returns only the fields
that change. A node that cannot finish sets handoff_reason, and the routing in
build.py then sends the conversation to create_handoff.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import asdict
from functools import wraps
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from app.db.connection import open_db
from app.graph import replies
from app.graph.state import AgentContext, AgentState
from app.llm.intent import IntentClassifierError
from app.llm.structured import TRY_AGAIN_LATER_REASONS, GroqCallError
from app.rag.retrieve import PolicyResult
from app.rules.eligibility import Decision, EligibilityResult, check_refund_eligibility
from app.tools.handoff import build_summary, save_handoff
from app.tools.orders import Order, get_order, list_recent_orders
from app.tools.refunds import (
    RefundRequest,
    create_refund_request,
    get_active_refund,
    get_customer_refund,
)
from app.tracing import current_span

logger = logging.getLogger(__name__)

Update = dict[str, Any]
Node = Callable[[AgentState, Runtime[AgentContext]], Update]

# The largest integer SQLite and the checkpoint format can hold. No order has this ID,
# so a longer number is replaced by it and is simply not found.
MAX_SAVEABLE_INTEGER: int = 2**63 - 1

# "1042", "#1042", "order 1042", "order number 1042."
ONLY_ORDER_NUMBER = re.compile(r"(?:order)?\s*(?:number)?\s*#?\s*([0-9]{1,20})\s*[.!]?", re.IGNORECASE)


# --- Helpers -----------------------------------------------------------------

def handoff_on_error(node: Node) -> Node:
    """Turn any error in a node into a handoff. Only the error's type is logged."""

    @wraps(node)
    def safe_node(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
        try:
            return node(state, runtime)
        except Exception as error:
            logger.error("Node %s failed: %s", node.__name__, type(error).__name__)
            current_span().fail(type(error).__name__)
            return {"handoff_reason": "tool_error"}

    return safe_node


def say(
    text: str, status: str = replies.ANSWERED, sources: list[dict[str, str]] | None = None
) -> Update:
    """The update that answers the customer."""
    message = {"role": "assistant", "content": text, "status": status, "sources": sources or []}
    return {"reply": text, "messages": [message]}


def saveable(order_id: int | None) -> int | None:
    return None if order_id is None else min(order_id, MAX_SAVEABLE_INTEGER)


def order_to_dict(order: Order) -> dict[str, Any]:
    """The part of an order worth saving in the state, as plain data."""
    return {"id": order.id, "status": order.status, "total_cents": order.total_cents}


def eligibility_to_dict(result: EligibilityResult) -> dict[str, Any]:
    return {"decision": result.decision.value, "reason_code": result.reason_code.value}


def find_order(context: AgentContext, order_id: int) -> Order | None:
    """The customer's own order, or None if it is missing or belongs to someone else."""
    with open_db(context.db_path) as conn:
        return get_order(conn, context.customer_id, order_id, context.today)


def ask_which_order(context: AgentContext, intent: str) -> Update:
    """Show recent orders, and remember what to continue when the number arrives."""
    with open_db(context.db_path) as conn:
        orders = list_recent_orders(conn, context.customer_id, today=context.today)
    if not orders:
        return say(replies.NO_ORDERS)
    return say(replies.ask_for_order_number(orders)) | {"awaiting_order_for": intent}


# --- Nodes ---------------------------------------------------------------------

def begin_turn(state: AgentState) -> Update:
    """Clear everything that belonged to the previous turn."""
    return {
        "intent": None,
        "order_id": None,
        "order": None,
        "retrieved_docs": [],
        "eligibility": None,
        "refund_ready": False,
        "refund_request_id": None,
        "handoff_reason": None,
        "reply": None,
    }


@handoff_on_error
def classify(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    """Decide the intent, or continue the request that was waiting for an order number."""
    message = state["user_message"]
    awaiting = state.get("awaiting_order_for")

    number_only = ONLY_ORDER_NUMBER.fullmatch(message.strip())
    if awaiting and number_only:  # no LLM call needed
        return {"intent": awaiting, "order_id": saveable(int(number_only[1])), "awaiting_order_for": None}

    try:
        result = runtime.context.classify(message)
    except IntentClassifierError as error:
        logger.error("Classifier failed: %s", error.reason)
        current_span().fail(error.reason)
        if error.reason in TRY_AGAIN_LATER_REASONS:
            return say(replies.TRY_AGAIN_LATER, replies.TRY_LATER)
        return {"handoff_reason": "classifier_error"}

    # For example "it's 1042 I think": a number, but no request of its own.
    if awaiting and result.intent == "unclear" and result.order_id is not None:
        return {"intent": awaiting, "order_id": saveable(result.order_id), "awaiting_order_for": None}

    update: Update = {
        "intent": result.intent,
        "order_id": saveable(result.order_id),
        "awaiting_order_for": None,
        "request_text": message,
    }
    if result.intent == "human_request":
        update["handoff_reason"] = "customer_asked"
    if result.intent == "unclear" and state.get("clarification_asked"):
        update["handoff_reason"] = "still_unclear"
    if result.intent != "unclear":
        update["clarification_asked"] = False
    return update


@handoff_on_error
def order_status(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    order_id = state["order_id"]
    if order_id is None:
        return ask_which_order(runtime.context, "order_status")
    order = find_order(runtime.context, order_id)
    if order is None:  # missing, or another customer's: the reply is the same
        return say(replies.ORDER_NOT_FOUND) | {"awaiting_order_for": "order_status"}
    return say(replies.order_status_reply(order)) | {"order": order_to_dict(order)}


@handoff_on_error
def retrieve_policy(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    results = runtime.context.search(state["user_message"])
    if not results:
        return {"handoff_reason": "policy_not_found"}
    return {"retrieved_docs": [asdict(result) for result in results]}


@handoff_on_error
def answer_policy(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    results = [PolicyResult(**doc) for doc in state["retrieved_docs"]]
    try:
        answer = runtime.context.answer_policy(state["user_message"], results)
    except GroqCallError as error:
        current_span().fail(error.reason)
        if error.reason in TRY_AGAIN_LATER_REASONS:
            return say(replies.TRY_AGAIN_LATER, replies.TRY_LATER)
        raise
    if answer.problem:
        return {"handoff_reason": answer.problem}
    return say(answer.text, sources=replies.source_list(answer.sources))


@handoff_on_error
def check_refund(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    """Decide in code whether this refund may go to a person for approval."""
    context = runtime.context
    order_id = state["order_id"]
    if order_id is None:
        return ask_which_order(context, "return_refund")
    order = find_order(context, order_id)
    if order is None:
        return say(replies.ORDER_NOT_FOUND) | {"awaiting_order_for": "return_refund"}
    found: Update = {"order": order_to_dict(order)}

    with open_db(context.db_path) as conn:
        active = get_active_refund(conn, context.customer_id, order.id)
    if active is not None:
        if is_unfinished_here(active, context):
            return found | {"refund_ready": True}
        return found | say(replies.refund_duplicate(active))

    result = check_refund_eligibility(order, context.today)
    found["eligibility"] = eligibility_to_dict(result)
    if result.decision == Decision.ELIGIBLE:
        return found | {"refund_ready": True}
    if result.decision == Decision.NOT_ELIGIBLE:
        return found | say(replies.refund_not_eligible(order.id, result))
    return found | {"handoff_reason": f"refund_{result.reason_code.value}"}


def is_unfinished_here(request: RefundRequest, context: AgentContext) -> bool:
    """True if this same chat saved the request but stopped before it could pause.

    A chat that did pause never reaches the graph again until a person decides.
    """
    return request.status == "pending" and request.thread_id == context.thread_id


@handoff_on_error
def save_refund_request(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    """Save the pending request. A separate node from the pause, so resuming never repeats it."""
    context = runtime.context
    order = find_order(context, state["order_id"])
    if order is None:
        raise LookupError("the order disappeared")
    with open_db(context.db_path) as conn:
        request = create_refund_request(
            conn, context.customer_id, order, context.thread_id,
            reason=state.get("request_text") or state["user_message"],
        )
    if not is_unfinished_here(request, context):  # another chat was faster
        return say(replies.refund_duplicate(request))
    text = replies.refund_sent_for_review(request)
    return say(text, replies.WAITING_FOR_APPROVAL) | {"refund_request_id": request.id}


def wait_for_approval(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    """Pause until a person has decided, then tell the customer.

    interrupt() stops the run here. On resume this node runs again from its first
    line, so it only reads. It trusts the database, not the resume value: if the
    request is still pending, it pauses again.
    """
    def load() -> RefundRequest:
        with open_db(runtime.context.db_path) as conn:
            request = get_customer_refund(
                conn, runtime.context.customer_id, state["refund_request_id"]
            )
        if request is None:
            raise LookupError("the refund request disappeared")
        return request

    request = load()
    while request.status == "pending":
        interrupt({"refund_request_id": request.id, "order_id": request.order_id})
        request = load()
    return say(replies.refund_decided(request))


def ask_clarification(state: AgentState) -> Update:
    return say(replies.ASK_CLARIFICATION) | {"clarification_asked": True}


def out_of_scope(state: AgentState) -> Update:
    return say(replies.OUT_OF_SCOPE)


def create_handoff(state: AgentState, runtime: Runtime[AgentContext]) -> Update:
    """Save the handoff. If even that fails, say so instead of promising a person."""
    reason = state.get("handoff_reason") or "tool_error"
    order = state.get("order")
    finished: Update = {"awaiting_order_for": None, "clarification_asked": False}
    try:
        with open_db(runtime.context.db_path) as conn:
            save_handoff(
                conn,
                thread_id=runtime.context.thread_id,
                customer_id=runtime.context.customer_id,
                order_id=order["id"] if order else None,
                reason=reason,
                summary=build_summary(reason, state["messages"], order, state.get("order_id")),
            )
    except Exception as error:
        logger.error("Saving a handoff failed: %s", type(error).__name__)
        current_span().fail(type(error).__name__)
        return say(replies.HANDOFF_FAILED) | finished
    return say(replies.handoff_reply(reason), replies.NEEDS_PERSON) | finished
