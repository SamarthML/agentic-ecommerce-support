"""Count, pace and limit real Groq calls, so evals stay inside the free plan.

Every HTTP attempt is one line in evals/results/groq_calls.jsonl, including the
SDK's hidden retries, because the hooks run inside httpx. Only the time, status
and token counts are stored: never headers, the key or the message.
"""

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from groq import DefaultHttpxClient

from app.llm.client import MAX_RETRIES
from app.llm.structured import OUTPUT_ATTEMPTS

CALL_LOG: Path = Path(__file__).resolve().parent / "results" / "groq_calls.jsonl"
MIN_SECONDS_BETWEEN_CALLS: float = 7.0
STOP_BEFORE: int = 95  # attempts in the last 24 hours; the real limit is 100
MAX_ATTEMPTS_PER_MESSAGE: int = OUTPUT_ATTEMPTS * (MAX_RETRIES + 1)


class CallBudgetError(RuntimeError):
    """Another message could take us to the daily stop limit."""


class CallBudget:
    def __init__(self, log_path: Path = CALL_LOG) -> None:
        self.log_path = log_path

    def _append(self, entry: dict[str, object]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")

    def _attempt_times(self) -> list[datetime]:
        if not self.log_path.exists():
            return []
        entries = [json.loads(line) for line in self.log_path.read_text("utf-8").splitlines()]
        return [datetime.fromisoformat(e["time"]) for e in entries if e["event"] == "attempt"]

    def used_today(self) -> int:
        """Attempts in the last 24 hours."""
        since = datetime.now(timezone.utc) - timedelta(hours=24)
        return sum(moment > since for moment in self._attempt_times())

    def check(self) -> None:
        """Raise CallBudgetError unless the worst case for one message still fits."""
        used = self.used_today()
        if used + MAX_ATTEMPTS_PER_MESSAGE >= STOP_BEFORE:
            raise CallBudgetError(
                f"{used} attempts used in 24 hours; one more message could reach {STOP_BEFORE}"
            )

    def before_request(self, request: httpx.Request) -> None:
        """httpx hook: wait until 7 seconds after the last attempt, then record this one."""
        times = self._attempt_times()
        if times:
            elapsed = (datetime.now(timezone.utc) - times[-1]).total_seconds()
            time.sleep(max(0.0, MIN_SECONDS_BETWEEN_CALLS - elapsed))
        self._append({"event": "attempt", "time": datetime.now(timezone.utc).isoformat()})

    def after_response(self, response: httpx.Response) -> None:
        """httpx hook: record the status and token counts."""
        response.read()
        usage: dict[str, object] = {}
        if response.status_code == 200:
            usage = response.json().get("usage") or {}
        self._append({
            "event": "response",
            "status": response.status_code,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        })

    def http_client(self) -> httpx.Client:
        """An HTTP client that paces and records every attempt."""
        return DefaultHttpxClient(
            event_hooks={"request": [self.before_request], "response": [self.after_response]}
        )

    def last_total_tokens(self) -> int | None:
        """Tokens used by the latest response, or None if it was an error."""
        return json.loads(self.log_path.read_text("utf-8").splitlines()[-1]).get("total_tokens")
