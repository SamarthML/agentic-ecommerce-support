"""What is sent to Langfuse, and that the chat works without it. No network."""

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from pydantic import SecretStr

from app.approvals import decide_refund
from app.config import Settings
from app.db.seed import seed_database
from app.graph.build import build_graph, open_checkpointer
from app.graph.service import SupportChat
from app.llm.intent import classify_intent
from app.llm.policy_answer import answer_from_policies
from app.rag.retrieve import PolicyResult
from app.tracing import Tracing, make_tracing
from tests.support import FAKE_KEY, TODAY, FakeGroqServer, answer, failure

POLICY = PolicyResult("returns#return-windows", "returns.md", "Return windows", "within 30 days", 0.1)
PRIVATE = "I am Ava Patel, ava.patel@example.com. Where is order 1042?"


class MemoryExporter(SpanExporter):
    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Any) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


class BrokenExporter(SpanExporter):
    def export(self, spans: Any) -> SpanExportResult:
        raise ConnectionError("Langfuse is down")


def usage(content: dict) -> Any:
    reply = answer(content)
    body = reply.json() | {"usage": {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540}}
    return type(reply)(200, json=body)


def order(order_id: int | None, name: str = "order_status") -> Any:
    return usage({"intent": name, "order_id": order_id})


def langfuse(exporter: SpanExporter) -> Langfuse:
    # Langfuse keeps one client per public key, so each test needs its own key.
    return Langfuse(
        public_key=f"pk-{uuid.uuid4()}", secret_key="sk-very-secret", span_exporter=exporter,
        base_url="http://langfuse.invalid", tracer_provider=TracerProvider(),
    )


@pytest.fixture
def run(tmp_path: Path) -> Callable:
    """run(tracing, messages, *groq_replies) sends messages in one chat and returns the replies."""
    db_path = tmp_path / "store.db"
    seed_database(db_path, TODAY)

    def send(tracing: Tracing, messages: list[str], *groq_replies: Any, decide: bool = False) -> list[str]:
        client = FakeGroqServer(*groq_replies).client()
        with open_checkpointer(tmp_path / f"{uuid.uuid4()}.db") as saver:
            chat = SupportChat(
                build_graph(saver), db_path, lambda m: classify_intent(client, "gpt", m),
                lambda q: [POLICY], lambda q, found: answer_from_policies(client, "gpt", q, found),
                lambda: TODAY, tracing,
            )
            thread_id = uuid.uuid4().hex
            result = [chat.send(1, thread_id, message) for message in messages]
            if decide:
                decide_refund(chat.graph, db_path, 1, "approved", "Dana Secretname", tracing)
        tracing.close()
        return result

    return send


def facts(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_one_trace_per_message_with_steps_and_tokens(run: Callable) -> None:
    exporter = MemoryExporter()
    run(Tracing(langfuse(exporter)), ["How long to return shoes?", "Where is order 1042?"],
        order(None, "policy_question"),
        usage({"answerable": True, "answer": "Within 30 days.", "source_ids": [POLICY.chunk_id]}),
        order(1042))
    roots = [span for span in exporter.spans if span.parent is None]
    assert [root.name for root in roots] == ["chat_message", "chat_message"]
    assert len({span.context.trace_id for span in exporter.spans}) == 2
    assert len({facts(span)["session.id"] for span in exporter.spans}) == 1  # one conversation

    first = facts(roots[0])
    assert first["langfuse.trace.tags"] == ("intent:policy_question",)
    text = json.dumps(first, default=str)
    assert "begin_turn > classify > retrieve_policy > answer_policy" in text and "thread_id" in text

    calls = [span for span in exporter.spans if span.name == "groq"]
    assert len(calls) == 3
    assert facts(calls[0])["langfuse.observation.type"] == "generation"
    assert facts(calls[0])["langfuse.observation.model.name"] == "gpt"
    assert json.loads(facts(calls[0])["langfuse.observation.usage_details"]) == {"input": 500, "output": 40}
    names = {span.context.span_id: span.name for span in exporter.spans}
    assert [names[span.parent.span_id] for span in calls] == ["classify", "answer_policy", "classify"]


def test_refund_and_decision_share_one_session(run: Callable) -> None:
    exporter = MemoryExporter()
    run(Tracing(langfuse(exporter)), ["Refund 1042"], order(1042, "return_refund"), decide=True)
    roots = [span for span in exporter.spans if span.parent is None]
    assert [root.name for root in roots] == ["chat_message", "refund_decision"]
    assert len({facts(root)["session.id"] for root in roots}) == 1
    waits = [facts(span) for span in exporter.spans if span.name == "wait_for_approval"]
    assert len(waits) == 2 and "paused" in json.dumps(waits[0], default=str)
    assert all(fact.get("langfuse.observation.level") != "ERROR" for fact in waits)


def test_nothing_private_is_sent(run: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object) -> None:
        raise OSError(f"could not read {PRIVATE}")

    monkeypatch.setattr("app.graph.nodes.get_order", broken)
    exporter = MemoryExporter()
    run(Tracing(langfuse(exporter)), [PRIVATE], order(1042))
    sent = "".join(span.to_json() for span in exporter.spans)
    assert "OSError" in sent  # the error type is there
    for private in ("Ava", "Patel", "example.com", "Where is", "could not read", "sk-very-secret",
                    FAKE_KEY, "customer_id", "exception.message", "exception.stacktrace"):
        assert private not in sent


def test_groq_errors_are_recorded_by_type(run: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = MemoryExporter()
    run(Tracing(langfuse(exporter)), ["Where is order 1042?"], failure(401, "secret_code"))
    [classify] = [facts(span) for span in exporter.spans if span.name == "classify"]
    assert classify["langfuse.observation.level"] == "ERROR"
    assert classify["langfuse.observation.status_message"] == "api_error"


class BrokenLangfuse:
    """Every use of the client raises."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError("Langfuse is broken")


class BrokenObservation:
    """Starting a trace works, everything after it raises."""

    def start_as_current_observation(self, **kwargs: Any) -> Any:
        class Context:
            def __enter__(self) -> Any:
                return BrokenLangfuse()

            def __exit__(self, *args: object) -> None:
                raise RuntimeError("Langfuse is broken")

        return Context()


@pytest.mark.parametrize("make", [
    lambda: Tracing(),
    lambda: make_tracing(Settings(SecretStr("k"), "m")),
    lambda: Tracing(langfuse(BrokenExporter())),
    lambda: Tracing(BrokenLangfuse()),  # type: ignore[arg-type]
    lambda: Tracing(BrokenObservation()),  # type: ignore[arg-type]
], ids=["off", "no keys", "server down", "client broken", "span broken"])
def test_chat_works_without_langfuse(run: Callable, make: Callable[[], Tracing]) -> None:
    [reply] = run(make(), ["Where is order 1042?"], order(1042))
    assert "was delivered" in reply


def test_bad_langfuse_settings_only_turn_tracing_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "5")  # Langfuse raises ValueError
    settings = Settings(
        SecretStr("k"), "m", langfuse_public_key=SecretStr("pk"), langfuse_secret_key=SecretStr("sk")
    )
    tracing = make_tracing(settings)
    with tracing.trace("chat_message", "t") as span:
        span.note(intent="order_status")
