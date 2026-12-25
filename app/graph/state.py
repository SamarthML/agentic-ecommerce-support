"""What the graph remembers (AgentState) and what it is given (AgentContext).

AgentState is written to the checkpoint database after every step, so it holds
only plain data: strings, numbers, lists and dicts.

AgentContext is passed in by our own code for each run and is never saved.
customer_id lives here, so no message and no LLM output can change it (design rule 2).
"""

import operator
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, TypedDict

from app.llm.intent import IntentResult
from app.llm.policy_answer import PolicyAnswer
from app.rag.retrieve import PolicyResult


class AgentState(TypedDict, total=False):
    # The whole conversation: {"role": "user" or "assistant", "content": text}. Replies
    # also have "status" (see replies.py) and "sources" ([{"source": ..., "heading": ...}]).
    # operator.add means a node returns only new messages, and they are appended.
    messages: Annotated[list[dict[str, Any]], operator.add]

    # Carried from one turn to the next.
    awaiting_order_for: str | None  # the intent to continue when an order number arrives
    clarification_asked: bool
    request_text: str | None        # the message that started the current request

    # Belong to one turn. begin_turn clears them.
    user_message: str
    intent: str | None
    order_id: int | None            # as the customer wrote it: not proof of ownership
    order: dict[str, Any] | None    # only ever an order that belongs to this customer
    retrieved_docs: list[dict[str, Any]]  # policy chunks found for this question
    eligibility: dict[str, Any] | None
    refund_ready: bool              # the request may be saved and sent to a person
    refund_request_id: int | None
    handoff_reason: str | None
    reply: str | None


@dataclass(frozen=True)
class AgentContext:
    customer_id: int
    thread_id: str
    today: date
    db_path: Path
    classify: Callable[[str], IntentResult]
    search: Callable[[str], list[PolicyResult]]
    answer_policy: Callable[[str, list[PolicyResult]], PolicyAnswer]
