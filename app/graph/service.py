"""The only way for a customer message to reach the graph."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from app.db.connection import open_db
from app.graph import replies
from app.graph.state import AgentContext
from app.llm.call_budget import time_limit
from app.llm.intent import MAX_MESSAGE_CHARS, IntentResult
from app.llm.policy_answer import PolicyAnswer
from app.rag.retrieve import PolicyResult
from app.tools.threads import ThreadAccessError, claim_thread, thread_owner
from app.tracing import Span, Tracing

logger = logging.getLogger(__name__)

MESSAGE_TOO_LONG: str = f"Your message is too long. Please keep it under {MAX_MESSAGE_CHARS} characters."
EMPTY_MESSAGE: str = "Please type a message."

# No Groq call may start later than this after the message arrived.
MAX_SECONDS_PER_MESSAGE: float = 45.0


@dataclass(frozen=True)
class ChatReply:
    text: str
    status: str = replies.ANSWERED
    sources: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class SupportChat:
    graph: CompiledStateGraph
    db_path: Path
    classify: Callable[[str], IntentResult]
    search: Callable[[str], list[PolicyResult]]
    answer_policy: Callable[[str, list[PolicyResult]], PolicyAnswer]
    today: Callable[[], date] = date.today
    tracing: Tracing = Tracing()
    max_seconds: float = MAX_SECONDS_PER_MESSAGE  # evals wait as long as needed

    def _snapshot(self, thread_id: str) -> StateSnapshot:
        return self.graph.get_state({"configurable": {"thread_id": thread_id}})

    def _claim(self, customer_id: int, thread_id: str) -> None:
        """Raise ThreadAccessError unless this customer owns, or may start, the thread."""
        with open_db(self.db_path) as conn:
            # A saved conversation without an owner (the shop data was reset) stays closed.
            if thread_owner(conn, thread_id) is None and self._snapshot(thread_id).values:
                raise ThreadAccessError
            claim_thread(conn, thread_id, customer_id)

    def history(self, customer_id: int, thread_id: str) -> list[dict[str, Any]]:
        """The saved messages of the customer's own conversation, oldest first."""
        self._claim(customer_id, thread_id)
        return self._snapshot(thread_id).values.get("messages", [])

    def send(self, customer_id: int, thread_id: str, message: str) -> str:
        """Like answer(), but as plain text with the sources at the end."""
        reply = self.answer(customer_id, thread_id, message)
        return replies.with_sources(reply.text, reply.sources)

    def is_waiting(self, thread_id: str) -> bool:
        """True while a refund in this conversation waits for a decision."""
        return bool(self._snapshot(thread_id).interrupts)

    def answer(self, customer_id: int, thread_id: str, message: str) -> ChatReply:
        """Answer one customer message. customer_id must come from the session.

        Raises ThreadAccessError if the conversation belongs to another customer.
        """
        text = message.strip()
        if not text:
            return ChatReply(EMPTY_MESSAGE)
        if len(text) > MAX_MESSAGE_CHARS:
            return ChatReply(MESSAGE_TOO_LONG)

        try:
            self._claim(customer_id, thread_id)  # before the trace: a refused request is not traced
        except ThreadAccessError:
            raise
        except Exception as error:
            logger.error("Claiming a chat failed: %s", type(error).__name__)
            return ChatReply(replies.SOMETHING_WENT_WRONG)
        with self.tracing.trace("chat_message", thread_id) as span:
            try:
                return self._run(customer_id, thread_id, text, span)
            except Exception as error:
                logger.error("Graph run failed: %s", type(error).__name__)
                span.fail(type(error).__name__)
                return ChatReply(replies.SOMETHING_WENT_WRONG)

    def _run(self, customer_id: int, thread_id: str, text: str, span: Span) -> ChatReply:
        snapshot = self._snapshot(thread_id)
        if snapshot.interrupts:
            # Invoking the graph now would drop the pause, so it is not called at all.
            span.note(path="refund_waiting")
            message = replies.refund_waiting(snapshot.interrupts[0].value)
            return ChatReply(message, replies.WAITING_FOR_APPROVAL)

        context = AgentContext(
            customer_id=customer_id,
            thread_id=thread_id,
            today=self.today(),
            db_path=self.db_path,
            classify=self.classify,
            search=self.search,
            answer_policy=self.answer_policy,
        )
        try:
            with time_limit(self.max_seconds):
                result = self.graph.invoke(
                    {"user_message": text, "messages": [{"role": "user", "content": text}]},
                    {"configurable": {"thread_id": thread_id}},
                    context=context,
                    durability="sync",  # save each step before the next one starts
                )
        finally:
            span.note(path=" > ".join(span.path))
        intent = result.get("intent") or "unknown"
        span.note(intent=intent, handoff_reason=result.get("handoff_reason"))
        self.tracing.tag_intent(intent)
        if not result.get("reply"):
            return ChatReply(replies.SOMETHING_WENT_WRONG)
        last = result["messages"][-1]
        span.note(reply_status=last["status"])
        return ChatReply(last["content"], last["status"], last["sources"])
