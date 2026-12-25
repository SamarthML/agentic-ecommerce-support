"""Helpers for the graph tests: a seeded shop and fakes for the LLM. No network."""

from datetime import date
from pathlib import Path
from typing import Any

from app.db.connection import open_db
from app.llm.intent import IntentResult, number_appears_in

TODAY = date(2026, 6, 1)


def intent(name: str, order_id: int | None = None) -> IntentResult:
    return IntentResult(intent=name, order_id=order_id)  # type: ignore[arg-type]


class FakeClassifier:
    """Returns the intent registered for each exact message, and counts the calls."""

    def __init__(self, answers: dict[str, IntentResult | Exception]) -> None:
        self.answers = answers
        self.calls: list[str] = []

    def __call__(self, message: str) -> IntentResult:
        self.calls.append(message)
        answer = self.answers[message]
        if isinstance(answer, Exception):
            raise answer
        assert answer.order_id is None or number_appears_in(answer.order_id, message)
        return answer


def rows(db_path: Path, sql: str) -> list[dict[str, Any]]:
    with open_db(db_path) as conn:
        return [dict(row) for row in conn.execute(sql).fetchall()]
