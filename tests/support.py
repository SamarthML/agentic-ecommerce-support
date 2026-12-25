"""Helpers for the graph tests: a seeded shop and fakes for the LLM. No network."""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from groq import DefaultHttpxClient, Groq
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import SecretStr

from app.config import Settings
from app.db.connection import open_db
from app.graph.build import build_graph
from app.graph.service import SupportChat
from app.llm.client import make_groq_client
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


def not_expected(*args: object) -> Any:
    raise AssertionError("this test must not call the policy tools")


def make_chat(
    saver: BaseCheckpointSaver,
    db_path: Path,
    classifier: Callable[[str], IntentResult],
    search: Callable[..., Any] = not_expected,
    answer_policy: Callable[..., Any] = not_expected,
) -> SupportChat:
    """A chat with fakes. Without policy fakes, using a policy tool becomes a tool_error."""
    return SupportChat(
        build_graph(saver), db_path, classifier, search, answer_policy, today=lambda: TODAY
    )


def rows(db_path: Path, sql: str) -> list[dict[str, Any]]:
    with open_db(db_path) as conn:
        return [dict(row) for row in conn.execute(sql).fetchall()]


# --- A fake Groq server: the real SDK runs, only its HTTP layer is replaced ------

FAKE_KEY = "fake-key-for-tests"
Reply = httpx.Response | Exception


def answer(content: object, finish_reason: str = "stop") -> httpx.Response:
    """A normal Groq reply. A dict is sent as JSON text, a string as it is."""
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": text}}],
    })


def failure(status: int, code: str = "some_code") -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": "problem", "code": code}})


class FakeGroqServer:
    """Returns the given replies in order and remembers each request."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def client(self) -> Groq:
        settings = Settings(groq_api_key=SecretStr(FAKE_KEY), groq_model="m")
        http_client = DefaultHttpxClient(transport=httpx.MockTransport(self.handle))
        return make_groq_client(settings, http_client)

    def body(self) -> dict:
        return json.loads(self.requests[0].content)
