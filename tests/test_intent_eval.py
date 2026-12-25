"""Tests for the evaluation script. No network."""

from collections import Counter
from pathlib import Path

import pytest
from groq import Groq

from app.llm.call_budget import CallBudget
from app.llm.intent import SYSTEM_PROMPT, IntentClassifierError, IntentResult
from evals import intent_classification as evaluation

CASES = evaluation.DEV_CASES[:3]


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
    budget = CallBudget(tmp_path / "calls.db")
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
