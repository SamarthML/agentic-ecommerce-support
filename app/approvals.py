"""The only code that can approve or reject a refund.

The decision is written to the database first, then the paused conversation is
resumed. The graph reads the decision from the database, so resuming a
conversation can never approve anything by itself.
"""

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.db.connection import open_db
from app.graph.state import AgentContext
from app.tools.refunds import (
    RefundDecision,
    RefundRequest,
    decide_refund_request,
    get_refund_request,
)
from app.tracing import Tracing

logger = logging.getLogger(__name__)


class ApprovalError(RuntimeError):
    """The decision could not be made or finished. The message is safe to show to staff."""


@dataclass(frozen=True)
class DecisionResult:
    request: RefundRequest
    newly_decided: bool  # False if the same decision was already recorded
    resumed: bool        # True if a paused conversation was continued


def _not_available(*args: object) -> Any:
    raise RuntimeError("the LLM and policy search are not used when resuming a refund")


def _is_waiting_for(graph: CompiledStateGraph, request: RefundRequest) -> bool:
    snapshot = graph.get_state({"configurable": {"thread_id": request.thread_id}})
    return any(pause.value.get("refund_request_id") == request.id for pause in snapshot.interrupts)


def decide_refund(
    graph: CompiledStateGraph,
    db_path: Path,
    request_id: int,
    decision: RefundDecision,
    decided_by: str,
    tracing: Tracing = Tracing(),
) -> DecisionResult:
    """Record who decided and when, then resume the conversation.

    Safe to run again with the same decision: that finishes an interrupted resume
    and keeps the first decided_by. A different second decision raises ApprovalError.
    """
    if decision not in ("approved", "rejected"):
        raise ValueError(f"decision must be approved or rejected, got {decision!r}")
    decided_by = decided_by.strip()
    if not decided_by:
        raise ValueError("decided_by must not be empty")

    with open_db(db_path) as conn:
        newly_decided = decide_refund_request(conn, request_id, decision, decided_by)
        request = get_refund_request(conn, request_id)
    if request is None:
        raise ApprovalError(f"Refund request {request_id} does not exist.")
    if request.status != decision:
        raise ApprovalError(
            f"Refund request {request_id} was already {request.status} by {request.decided_by}."
        )

    context = AgentContext(
        customer_id=request.customer_id,
        thread_id=request.thread_id,
        today=date.today(),
        db_path=db_path,
        classify=_not_available,
        search=_not_available,
        answer_policy=_not_available,
    )
    try:
        waiting = _is_waiting_for(graph, request)
        if waiting:
            with tracing.trace("refund_decision", request.thread_id) as span:
                span.note(decision=decision, intent="return_refund")
                tracing.tag_intent("return_refund")
                try:
                    graph.invoke(
                        Command(resume="decided"),
                        {"configurable": {"thread_id": request.thread_id}},
                        context=context,
                        durability="sync",
                    )
                except Exception as error:
                    span.fail(type(error).__name__)
                    raise
                finally:
                    span.note(path=" > ".join(span.path))
    except Exception as error:
        logger.error("Resuming a refund failed: %s", type(error).__name__)
        raise ApprovalError(
            f"Refund request {request_id} is {decision}, but the conversation was not updated. "
            "Run the same command again."
        ) from error
    return DecisionResult(request, newly_decided, resumed=waiting)
