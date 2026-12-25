"""Number words in policy answers: one helper for the agent's check and the evaluation's grader."""

import time

import pytest

from app.llm.number_words import periods_to_digits
from app.llm.policy_answer import PolicyReply, reply_is_supported
from app.rag.retrieve import PolicyResult
from evals import run_evals


def supported(answer: str, source: str = "Electronics: 15 days. Other items: 30 days.") -> bool:
    """The agent's own check, for an answer that cites this source."""
    reply = PolicyReply(answerable=True, answer=answer, source_ids=["s"])
    return reply_is_supported(reply, [PolicyResult("s", "s.md", "S", source, 0.1)])


def test_agent_and_grader_share_the_helper() -> None:
    assert run_evals.periods_to_digits is periods_to_digits


@pytest.mark.parametrize("answer", [
    "Within fifteen days.", "A fifteen-day window.", "FIFTEEN DAYS.", "Fifteen (15) days.",
    "Within thirty calendar days.", "Fifteen to thirty days.", "Fifteen or 30 days.", "Within 15 days.",
])
def test_periods_in_the_source_pass(answer: str) -> None:
    assert supported(answer)


@pytest.mark.parametrize("answer", ["One year.", "A one-year warranty.", "A one\u2011year warranty.", "1 year."])
def test_one_year_passes_only_with_a_source(answer: str) -> None:
    assert supported(answer, "The warranty is 1 year.")
    assert not supported(answer)


@pytest.mark.parametrize("answer", [
    "Within ninety days.", "A ninety-day window.", "A ninety\u2011day window.", "Ninety\u00a0days.",
    "Ninety\ndays.", "Within ninety calendar days.", "Within ninety more business days.",
    "Ninety (90) days.", "Fifteen to ninety days.", "Ninety or 30 days.", "15-ninety days.",
    "Between fifteen and ninety days.", "Fifteen, thirty or ninety days.",
    "Thirty-one days.", "Thirty one days.", "Forty-five days.", "A hundred days.",
    "One hundred and fifteen days.", "Three hundred sixty-five days.", "Two thousand days.",
    "Two weeks.", "Six months.", "Within one full year.", "Twenty-four hours.", "90 days.",
])
def test_periods_that_are_not_in_the_source_are_refused(answer: str) -> None:
    assert not supported(answer)


@pytest.mark.parametrize("answer", [
    "One of our team will review it.", "Within 30 days, one of our team reviews it.",
    "Two people from our team decide.", "Send one or two photos.", "No one can approve it here.",
    "Every order has one of four statuses.", "Someone will help you.", "This one is final sale.",
])
def test_ordinary_phrases_are_not_refused(answer: str) -> None:
    assert supported(answer)
    assert periods_to_digits(answer) == answer


@pytest.mark.parametrize(("text", "digits"), [
    ("one hundred and twenty days", "120 days"), ("a hundred days", "100 days"),
    ("three hundred sixty-five days", "365 days"), ("fifteen to ninety days", "15 to 90 days"),
    ("twenty-one-day window", "21-day window"), ("one year, or fifteen days", "1 year, or 15 days"),
    ("one of the thirty days", "one of the 30 days"),
])
def test_values(text: str, digits: str) -> None:
    assert periods_to_digits(text) == digits


@pytest.mark.parametrize("part", [
    "15 ", "one ", "1, ", "one or ", "twenty one hundred and ", "one hundred ", "one more ", "one (1) ",
    "1", "one-", " ", "one" + " " * 50,
])
def test_long_unusual_text_is_fast(part: str) -> None:
    """An answer may have 600 characters. A badly written pattern would need minutes here."""
    started = time.perf_counter()
    periods_to_digits((part * 600)[:600])
    assert time.perf_counter() - started < 0.5
