"""Tests for the evaluation script and the call budget. No network."""

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from groq import Groq

from app.llm.intent import SYSTEM_PROMPT, IntentClassifierError, IntentResult
from evals import intent_classification as evaluation
from evals.call_budget import MAX_ATTEMPTS_PER_MESSAGE, STOP_BEFORE, CallBudget, CallBudgetError

CASES = evaluation.DEV_CASES[:3]


def write_attempts(path: Path, count: int, age: timedelta = timedelta()) -> CallBudget:
    moment = (datetime.now(timezone.utc) - age).isoformat()
    path.write_text((json.dumps({"event": "attempt", "time": moment}) + "\n") * count, "utf-8")
    return CallBudget(path)


def test_message_sets_are_complete_and_separate() -> None:
    dev, check = evaluation.DEV_CASES, evaluation.CHECK_CASES
    assert (len(dev), len(check)) == (20, 18)
    assert set(Counter(case.intent for case in check).values()) == {3}
    assert not {case.message for case in dev} & {case.message for case in check}


def test_no_test_message_is_copied_into_the_prompt() -> None:
    for case in evaluation.DEV_CASES + evaluation.CHECK_CASES:
        if len(case.message) > 10:  # "Hi" and "1049" are too short to compare
            assert case.message.lower() not in SYSTEM_PROMPT.lower()


def test_stopped_run_continues_without_repeating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    fail_on = {CASES[1].message}

    def fake_classify(client: object, model: str, message: str) -> IntentResult:
        sent.append(message)
        if message in fail_on:
            raise IntentClassifierError("rate_limit", "test")
        return IntentResult(intent="order_status", order_id=None)

    monkeypatch.setattr(evaluation, "classify_intent", fake_classify)
    budget = write_attempts(tmp_path / "calls.jsonl", 1)
    path = tmp_path / "run.jsonl"
    client = Groq(api_key="fake")

    rows = evaluation.run_cases(client, "m", CASES, path, budget)
    assert [row["outcome"] for row in rows.values()] == ["wrong", "rate_limit"]  # stopped at case 2

    fail_on.clear()
    rows = evaluation.run_cases(client, "m", CASES, path, budget)
    assert len(rows) == 3
    assert sent == [CASES[0].message, CASES[1].message, CASES[1].message, CASES[2].message]


def test_report_separates_api_failures(capsys: pytest.CaptureFixture[str]) -> None:
    outcomes = ["correct", "wrong", "rate_limit"]
    rows = {c.case_id: {"outcome": outcome} for c, outcome in zip(CASES, outcomes)}
    evaluation.print_report(CASES, rows)
    output = capsys.readouterr().out
    assert "1/2 answered messages correct" in output
    assert "rate limits 1" in output


def test_budget_stops_before_the_limit(tmp_path: Path) -> None:
    highest_allowed = STOP_BEFORE - MAX_ATTEMPTS_PER_MESSAGE - 1
    write_attempts(tmp_path / "a.jsonl", highest_allowed).check()
    with pytest.raises(CallBudgetError):
        write_attempts(tmp_path / "b.jsonl", highest_allowed + 1).check()


def test_budget_ignores_attempts_older_than_a_day(tmp_path: Path) -> None:
    assert write_attempts(tmp_path / "a.jsonl", 90, age=timedelta(hours=25)).used_today() == 0


def test_every_attempt_is_paced_and_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr("time.sleep", waits.append)
    budget = CallBudget(tmp_path / "calls.jsonl")
    request = httpx.Request("POST", "https://example.invalid", headers={"Authorization": "Bearer fake-key"})
    budget.before_request(request)
    budget.before_request(request)
    budget.after_response(httpx.Response(200, json={"usage": {"total_tokens": 600}}))
    assert budget.used_today() == 2
    assert len(waits) == 1 and 6.5 < waits[0] <= 7.0
    assert budget.last_total_tokens() == 600
    assert "fake-key" not in budget.log_path.read_text("utf-8")
