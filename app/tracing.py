"""Traces in Langfuse: one trace per message, with one timed step per graph node.

Only facts are sent: thread ID, intent, path, step names, model, token counts, times and
error types. No function here takes message text, so customer names, emails, cookies and
keys cannot end up in a trace.

Tracing must never break the chat: every Langfuse call goes through _quietly(). Langfuse
sends in a background thread, so a slow or missing server does not delay a reply.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Literal

from langfuse import Langfuse, propagate_attributes
from langgraph.errors import GraphBubbleUp
from opentelemetry.sdk.trace import TracerProvider

from app.config import Settings

logger = logging.getLogger(__name__)

Fact = str | int | bool | None


def _quietly(action: Callable[[], Any]) -> Any:
    """Run one Langfuse call, given as a lambda. On any error, log its type and carry on."""
    try:
        return action()
    except Exception as error:
        logger.warning("Tracing failed: %s", type(error).__name__)
        return None


class Span:
    """One timed step. Without a Langfuse observation behind it, every method does nothing."""

    def __init__(self, observation: Any = None, path: list[str] | None = None) -> None:
        self._observation = observation
        self.path = path if path is not None else []  # the graph steps, shared by the whole trace
        self._failed = False

    def _update(self, **fields: Any) -> None:
        if self._observation is not None:
            _quietly(lambda: self._observation.update(**fields))

    def note(self, **facts: Fact) -> None:
        """Add facts. Never pass text that a customer or the LLM wrote."""
        self._update(metadata=facts)

    def tokens(self, prompt: int, completion: int) -> None:
        self._update(usage_details={"input": prompt, "output": completion})

    def fail(self, error: str) -> None:
        """Mark the step as failed. The first and most exact reason is kept."""
        if not self._failed:
            self._failed = True
            self._update(level="ERROR", status_message=error)

    def child(self, name: str, kind: Literal["span", "generation"], **fields: Any) -> "Span":
        if self._observation is None:
            return Span(path=self.path)
        observation = _quietly(
            lambda: self._observation.start_observation(name=name, as_type=kind, **fields)
        )
        return Span(observation, self.path)

    def end(self) -> None:
        if self._observation is not None:
            _quietly(lambda: self._observation.end())


# The step that is running now. LangGraph copies context variables into each node.
_current: ContextVar[Span] = ContextVar("current_span", default=Span())


def current_span() -> Span:
    return _current.get()


@contextmanager
def step(name: str, kind: Literal["span", "generation"] = "span", **fields: Any) -> Iterator[Span]:
    """Time one step inside the current one. An error is recorded by its type only."""
    span = current_span().child(name, kind, **fields)
    token = _current.set(span)
    try:
        yield span
    except GraphBubbleUp:  # LangGraph's way to pause, not an error
        span.note(paused=True)
        raise
    except Exception as error:
        span.fail(type(error).__name__)
        raise
    finally:
        _current.reset(token)
        span.end()


def traced_node(name: str, node: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a graph node so that each run is one step of the trace."""

    @wraps(node)  # LangGraph reads the node's parameters and types through this
    def run(*args: Any, **kwargs: Any) -> Any:
        with step(name) as span:
            span.path.append(name)
            return node(*args, **kwargs)

    return run


class Tracing:
    """Starts traces. Tracing(None) is a working object that sends nothing."""

    def __init__(self, langfuse: Langfuse | None = None) -> None:
        self._langfuse = langfuse

    @contextmanager
    def trace(self, name: str, thread_id: str) -> Iterator[Span]:
        """One trace. The thread ID is also the session, so a conversation stays together."""
        langfuse = self._langfuse
        attributes = observation_context = observation = None
        if langfuse is not None:
            attributes = _quietly(lambda: propagate_attributes(session_id=thread_id, trace_name=name))
            if attributes is not None:
                _quietly(lambda: attributes.__enter__())
            observation_context = _quietly(lambda: langfuse.start_as_current_observation(name=name))
            if observation_context is not None:
                observation = _quietly(lambda: observation_context.__enter__())
        span = Span(observation)
        span.note(thread_id=thread_id)
        token = _current.set(span)
        try:
            yield span
        finally:
            _current.reset(token)
            # Closed without passing on an error, because Langfuse would store its full text.
            if observation_context is not None:
                _quietly(lambda: observation_context.__exit__(None, None, None))
            if attributes is not None:
                _quietly(lambda: attributes.__exit__(None, None, None))

    def tag_intent(self, intent: str) -> None:
        """Tag the running trace, so Langfuse can filter by intent."""
        if self._langfuse is not None:
            def tag() -> None:
                with propagate_attributes(tags=[f"intent:{intent}"]):
                    pass
            _quietly(tag)

    def close(self) -> None:
        """Send what is left. Called when the app stops."""
        if self._langfuse is not None:
            _quietly(lambda: self._langfuse.shutdown())


def make_tracing(settings: Settings, **options: Any) -> Tracing:
    """Connect to Langfuse, or return a Tracing that does nothing if a key is missing."""
    public_key = settings.langfuse_public_key.get_secret_value()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    if not public_key or not secret_key:
        return Tracing()
    return Tracing(_quietly(lambda: Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=settings.langfuse_base_url,
        timeout=5,
        # Our own provider, so spans made by other libraries (ChromaDB) are never sent.
        tracer_provider=TracerProvider(),
        **options,
    )))
