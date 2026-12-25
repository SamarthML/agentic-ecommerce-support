"""One Groq call whose reply must match a Pydantic model."""

from typing import Any, Literal, TypeVar

import groq
from groq import Groq
from pydantic import BaseModel, ValidationError

from app.llm.call_budget import CallRefusedError
from app.tracing import current_span, step

OUTPUT_ATTEMPTS: int = 2  # the first try, plus one retry for invalid output

# daily_limit, too_busy and too_large come from our own counter, rate_limit comes from Groq.
FailureReason = Literal[
    "rate_limit", "daily_limit", "too_busy", "too_large", "api_error", "invalid_output"
]
TRY_AGAIN_LATER_REASONS: frozenset[str] = frozenset({"rate_limit", "daily_limit", "too_busy"})
Reply = TypeVar("Reply", bound=BaseModel)


class GroqCallError(RuntimeError):
    """The call failed after all retries."""

    def __init__(self, reason: FailureReason, detail: str) -> None:
        super().__init__(f"Groq call failed ({reason}): {detail}")
        self.reason = reason
        self.detail = detail


class _InvalidOutputError(Exception):
    """The model answered, but the answer is unusable. Internal: triggers one retry."""


def _is_invalid_json_error(error: groq.BadRequestError) -> bool:
    """True if Groq returned a 400 because the model's JSON was bad, not because our request was."""
    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("error", body)
    return isinstance(details, dict) and details.get("code") == "json_validate_failed"


def _ask_once(client: Groq, reply_type: type[Reply], request: dict[str, Any]) -> Reply:
    """Make one call. Raise _InvalidOutputError if the answer is unusable."""
    try:
        response = client.chat.completions.create(**request)
    except groq.BadRequestError as error:
        if _is_invalid_json_error(error):
            raise _InvalidOutputError("Groq rejected the model's JSON") from error
        raise

    if response.usage:
        current_span().tokens(response.usage.prompt_tokens, response.usage.completion_tokens)
    if not response.choices:
        raise _InvalidOutputError("the reply has no choices")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise _InvalidOutputError(f"the reply was cut off (finish_reason={choice.finish_reason})")
    try:
        return reply_type.model_validate_json(choice.message.content or "")
    except ValidationError as error:
        raise _InvalidOutputError("the reply does not match the schema") from error


def ask_structured(
    client: Groq,
    model: str,
    *,
    system: str,
    user: str,
    reply_type: type[Reply],
    schema_name: str,
    max_completion_tokens: int,
) -> Reply:
    """Return the model's reply as a reply_type object.

    Raises GroqCallError if Groq fails, or if the output is invalid twice.
    """
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "reasoning_effort": "low",
        "include_reasoning": False,
        "max_completion_tokens": max_completion_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": reply_type.model_json_schema(),
            },
        },
    }
    problem = ""
    for _ in range(OUTPUT_ATTEMPTS):
        try:
            with step("groq", "generation", model=model):
                return _ask_once(client, reply_type, request)
        except _InvalidOutputError as error:
            problem = str(error)
        except groq.RateLimitError as error:
            raise GroqCallError("rate_limit", "Groq rate limit reached") from error
        except groq.APIStatusError as error:
            raise GroqCallError("api_error", f"HTTP {error.status_code}") from error
        except groq.APIError as error:  # timeouts and connection errors
            # The SDK reports an error from our counter as a connection error.
            if isinstance(error.__cause__, CallRefusedError):
                raise GroqCallError(error.__cause__.reason, "refused by the call counter") from error
            raise GroqCallError("api_error", type(error).__name__) from error
    raise GroqCallError("invalid_output", f"{problem}, {OUTPUT_ATTEMPTS} times")
