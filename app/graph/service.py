"""The only way for a customer message to reach the graph."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from langgraph.graph.state import CompiledStateGraph

from app.graph import replies
from app.graph.state import AgentContext
from app.llm.intent import MAX_MESSAGE_CHARS, IntentResult
from app.llm.policy_answer import PolicyAnswer
from app.rag.retrieve import PolicyResult

logger = logging.getLogger(__name__)

MESSAGE_TOO_LONG: str = f"Your message is too long. Please keep it under {MAX_MESSAGE_CHARS} characters."
EMPTY_MESSAGE: str = "Please type a message."


@dataclass(frozen=True)
class SupportChat:
    graph: CompiledStateGraph
    db_path: Path
    classify: Callable[[str], IntentResult]
    search: Callable[[str], list[PolicyResult]]
    answer_policy: Callable[[str, list[PolicyResult]], PolicyAnswer]
    today: Callable[[], date] = date.today

    def send(self, customer_id: int, thread_id: str, message: str) -> str:
        """Answer one customer message. customer_id must come from the session."""
        text = message.strip()
        if not text:
            return EMPTY_MESSAGE
        if len(text) > MAX_MESSAGE_CHARS:
            return MESSAGE_TOO_LONG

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
            result = self.graph.invoke(
                {"user_message": text, "messages": [{"role": "user", "content": text}]},
                {"configurable": {"thread_id": thread_id}},
                context=context,
                durability="sync",  # save each step before the next one starts
            )
        except Exception as error:
            logger.error("Graph run failed: %s", type(error).__name__)
            return replies.SOMETHING_WENT_WRONG
        return result.get("reply") or replies.SOMETHING_WENT_WRONG
