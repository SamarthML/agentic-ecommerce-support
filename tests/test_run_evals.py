"""The evaluation runner with a fake Groq server. The real SDK, call counter, graph and
databases run; only the model's replies and the clock are fake. No network."""

import difflib
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from app.chat_tools import ChatTools
from app.config import Settings
from app.db.connection import open_db
from app.llm.call_budget import CallBudget
from app.llm.client import make_groq_client
from app.llm.intent import SYSTEM_PROMPT, IntentResult, classify_intent
from app.llm.policy_answer import PolicyAnswer, answer_from_policies
from app.rag.chunking import load_chunks
from app.rag.retrieve import PolicyResult
from evals import run_evals as evaluation
from evals.intent_classification import CHECK_CASES, DEV_CASES
from evals.retrieval_cutoff import (
    CHECK_ANSWERABLE,
    CHECK_UNRELATED,
    TUNING_ANSWERABLE,
    TUNING_UNRELATED,
    UNANSWERED_RELATED,
)
from tests.support import FAKE_KEY, answer, failure
from tests.test_call_budget import FakeClock, assert_rolling_limit, clock  # noqa: F401  (clock is a fixture)

CASES = evaluation.load_cases()
BY_ID = {case.case_id: case for case in CASES}
TURNS = {turn.message: turn for case in CASES for turn in case.turns}
CHUNKS = {c.chunk_id: PolicyResult(c.chunk_id, c.source, c.heading, c.text, 0.3) for c in load_chunks()}

# What a good model would answer. Every other policy question is not answerable.
POLICY_ANSWERS = {
    "PQ1": "Electronics can be returned within 15 days of delivery.",
    "PQ2": "Yes. The warranty covers manufacturing defects for 1 year from the delivery date.",
    "PQ3": "It is counted from the delivery date.",
    "PQ4": "The assistant cannot change an order. Please ask to speak with a person.",
    "PQ7": "Electronics can be returned within 15 days of delivery.",
    "PQ8": "A person from our support team reviews the request.",
    "UN6": "Clothing can be returned within 30 days of delivery.",
}
ANSWER_FOR = {turn.message: POLICY_ANSWERS[case.case_id]
              for case in CASES if case.case_id in POLICY_ANSWERS for turn in case.turns if turn.sources}

pytestmark = pytest.mark.usefixtures("clock")


class FakeModel:
    """Answers like a perfect model, except for messages listed in `replies`.

    One reply is used every time. A list is used up first, then the perfect answers follow.
    """

    def __init__(self, budget: CallBudget, **replies: httpx.Response | list[httpx.Response]) -> None:
        self.budget = budget
        self.replies = {BY_ID[case_id].turns[0].message: reply for case_id, reply in replies.items()}
        self.requests: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        message = body["messages"][-1]["content"]
        self.requests.append(message)
        special = self.replies.get(message)
        if isinstance(special, list):
            special = special.pop(0) if special else None
        if special is not None:
            return special
        turn = TURNS[message]
        if body["response_format"]["json_schema"]["name"] == "intent_result":
            return answer({"intent": turn.intent, "order_id": turn.order_id})
        text = ANSWER_FOR.get(message, "")
        return answer({"answerable": bool(text), "answer": text, "source_ids": turn.sources if text else []})

    def tools(self) -> ChatTools:
        settings = Settings(groq_api_key=SecretStr(FAKE_KEY), groq_model="m")
        client = make_groq_client(settings, self.budget.http_client(httpx.MockTransport(self.handle)))

        def search(query: str) -> list[PolicyResult]:
            return [CHUNKS[chunk_id] for chunk_id in TURNS[query].sources or ["returns#return-windows"]]

        return ChatTools(
            classify=lambda message: classify_intent(client, "m", message),
            search=search,
            answer_policy=lambda question, found: answer_from_policies(client, "m", question, found),
        )


@pytest.fixture
def budget(tmp_path: Path) -> CallBudget:
    return CallBudget(tmp_path / "calls.db")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "results" / "run.jsonl"


def run(model: FakeModel, path: Path, *case_ids: str) -> str | None:
    cases = [BY_ID[case_id] for case_id in case_ids] or CASES
    return evaluation.run_cases(model.tools(), model.budget, cases, path, "same-run")


# --- The cases -------------------------------------------------------------------------

def test_cases_are_frozen_and_complete() -> None:
    assert evaluation.cases_hash() == evaluation.FROZEN_SHA256
    assert len(BY_ID) == 48
    assert set(Counter(case.group for case in CASES).values()) == {8}
    assert len({case.group for case in CASES}) == 6
    assert sum(len(case.turns) == 2 for case in CASES) == 10


def test_expected_sources_exist_and_patterns_are_valid() -> None:
    for turn in TURNS.values():
        assert set(turn.sources) <= set(CHUNKS)
        for pattern in turn.facts + turn.forbidden:
            re.compile(pattern)


def test_messages_are_not_copied_from_earlier_sets_or_prompts() -> None:
    questions = (TUNING_ANSWERABLE + TUNING_UNRELATED + CHECK_ANSWERABLE + CHECK_UNRELATED
                 + UNANSWERED_RELATED)
    earlier = [case.message for case in DEV_CASES + CHECK_CASES] + [q.text for q in questions]
    for message in TURNS:
        if len(message) > 10:  # "1055" and "#1049" are only numbers
            assert message.lower() not in (SYSTEM_PROMPT + evaluation.policy_module.SYSTEM_PROMPT).lower()
            closest = max(earlier, key=lambda old: difflib.SequenceMatcher(None, message, old).ratio())
            assert difflib.SequenceMatcher(None, message, closest).ratio() < 0.75, (message, closest)


# --- A whole run --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[FakeModel, Path]:
    """All 48 cases with a perfect model. Slow, so it runs once and the tests only read it."""
    folder = tmp_path_factory.mktemp("full")
    model, fake_clock = FakeModel(CallBudget(folder / "calls.db")), FakeClock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("time.time", lambda: fake_clock.now)
        patch.setattr("time.sleep", fake_clock.sleep)
        assert run(model, folder / "agent_run1.jsonl") is None
        assert model.budget.used_today() == 65
    return model, folder / "agent_run1.jsonl"


def test_a_perfect_model_passes_every_case_in_the_expected_calls(full_run: tuple[FakeModel, Path]) -> None:
    """Also proves that the graph can really reach every expected result."""
    model, path = full_run
    rows = evaluation.load_rows(path)
    assert {row["case_id"]: row["outcome"] for row in rows} == {case_id: "passed" for case_id in BY_ID}
    assert len(model.requests) == sum(case.calls for case in CASES) == 65
    assert_rolling_limit(model.budget.db_path)

    text = evaluation.report(CASES, rows)
    assert "## Critical failures: 0" in text and "48/48" in text and "without a result yet: 0" in text
    review = evaluation.policy_review(CASES, rows)
    assert review.count("- Your verdict:") == 10
    assert POLICY_ANSWERS["PQ1"] in review


def test_wrong_answers_are_found(budget: CallBudget, path: Path) -> None:
    model = FakeModel(
        budget,
        OS1=answer({"intent": "policy_question", "order_id": 1055}),
        RR1=answer({"intent": "return_refund", "order_id": None}),
        OO1=answer("not json"),
    )
    run(model, path, "OS1", "RR1", "OO1", "OO2")
    rows = {row["case_id"]: row for row in evaluation.load_rows(path)}
    assert [row["outcome"] for row in rows.values()] == ["failed", "failed", "failed", "passed"]
    assert {"intent", "path"} <= set(rows["OS1"]["turns"][0]["failed"])
    assert {"order_id", "path", "eligibility", "refund"} <= set(rows["RR1"]["turns"][0]["failed"])
    assert rows["OO1"]["turns"][0]["llm_error"] == "invalid_output"  # a wrong answer, not an API error
    assert "OS1, message 1" in evaluation.report(CASES, list(rows.values()))


def test_a_refused_policy_answer_is_saved_for_review(budget: CallBudget, path: Path) -> None:
    tools = FakeModel(budget).tools()
    bad = PolicyAnswer(problem="policy_check_failed", refused_text="Within 90 days.")
    tools = ChatTools(tools.classify, tools.search, lambda question, found: bad)
    evaluation.run_cases(tools, budget, [BY_ID["PQ1"]], path, "same-run")
    [row] = evaluation.load_rows(path)
    assert {"path", "source", "handoff", "facts"} <= set(row["turns"][0]["failed"])
    assert "refused by our checks: Within 90 days." in evaluation.policy_review(CASES, [row])


# --- Numbers as digits or words ---------------------------------------------------------------

def facts_ok(case_id: str, reply: str) -> bool:
    """Grade only the wording of a reply to the case's last message."""
    turn = BY_ID[case_id].turns[-1]
    got = {"intent": None, "order_id": None, "path": "", "eligibility": None, "sources": [],
           "handoffs": [], "refunds": [], "reply": reply}
    return "facts" not in evaluation.failed_checks(turn, got)


@pytest.mark.parametrize(("case_id", "reply", "ok"), [
    ("PQ1", "Within 15 days of delivery.", True),
    ("PQ1", "Within fifteen days of delivery.", True),
    ("PQ1", "It has a Fifteen-day window.", True),
    ("PQ1", "Within 30 days of delivery.", False),
    ("PQ1", "Within thirty days of delivery.", False),
    ("PQ2", "The warranty lasts 1 year.", True),
    ("PQ2", "The warranty lasts one year.", True),
    ("PQ2", "It has a one-year warranty.", True),
    ("PQ2", "It has a 1\u2011year warranty.", True),  # a non-breaking hyphen, which LLMs like
    ("PQ2", "The warranty lasts 1\u00a0year.", True),  # a non-breaking space
    ("PQ2", "The warranty lasts two years.", False),
    ("PQ2", "The warranty lasts twenty-one years.", False),
    ("UN6", "You have 30 days.", True),
    ("UN6", "You have thirty days.", True),
    ("UN6", "You have thirty-one days.", False),
    ("PQ7", "No, the limit is fifteen days.", True),
    ("PQ7", "The limit is 15 days, not 90 days.", False),
    ("PQ7", "The limit is fifteen days, not ninety days.", False),
])
def test_facts_accept_digits_and_words(case_id: str, reply: str, ok: bool) -> None:
    assert facts_ok(case_id, reply) is ok


# --- The limit per minute -----------------------------------------------------------------------

def minute_limit(retry_after: int = 20) -> httpx.Response:
    return httpx.Response(429, headers={"retry-after": str(retry_after)},
                          json={"error": {"message": "limit per minute", "code": "rate_limit_exceeded"}})


def test_an_extra_call_waits_when_our_minute_is_full(
    budget: CallBudget, path: Path, clock: FakeClock,  # noqa: F811
) -> None:
    """A wrong intent needs a call that was not planned. It must wait, even for 60 seconds."""
    for _ in range(7):
        budget.reserve()
    start = clock.now
    model = FakeModel(budget, OO1=[answer({"intent": "policy_question", "order_id": None})])
    assert run(model, path, "OO1", "OO2") is None
    rows = evaluation.load_rows(path)
    assert [row["outcome"] for row in rows] == ["failed", "passed"]  # failed for the wrong intent only
    assert "intent" in rows[0]["turns"][0]["failed"] and rows[0]["turns"][0]["llm_error"] is None
    assert clock.now - start >= 60
    assert_rolling_limit(budget.db_path)


def test_groqs_minute_limit_inside_a_message_is_waited_for(
    monkeypatch: pytest.MonkeyPatch, budget: CallBudget, path: Path, clock: FakeClock,  # noqa: F811
) -> None:
    monkeypatch.setattr("time.perf_counter", lambda: clock.now)
    assert run(FakeModel(budget, OS1=[minute_limit(20)]), path, "OS1", "OS2") is None
    rows = evaluation.load_rows(path)
    assert [row["outcome"] for row in rows] == ["passed", "passed"]
    [got] = rows[0]["turns"]
    assert got["waited"] >= 20 and got["seconds"] < 1  # the wait is not response time


def test_groqs_minute_limit_pauses_the_run_and_the_case_is_tried_again(
    budget: CallBudget, path: Path, clock: FakeClock,  # noqa: F811
) -> None:
    """Three refusals use up the SDK's retries, so the runner itself must wait."""
    model = FakeModel(budget, OS2=[minute_limit(1), minute_limit(1), minute_limit(1)])
    assert run(model, path, "OS1", "OS2", "OS3") is None
    assert 60 in clock.waits
    rows = evaluation.load_rows(path)
    assert [row["outcome"] for row in rows] == ["passed", "paused", "passed", "passed"]
    text = evaluation.report([BY_ID[case_id] for case_id in ("OS1", "OS2", "OS3")], rows)
    assert "Cases passed: 3/3" in text
    assert "(not wrong answers): 0" in text
    assert "Pauses for the limit per minute: 1" in text


def test_critical_failures_in_a_paused_attempt_are_kept(budget: CallBudget, path: Path) -> None:
    run(FakeModel(budget), path, "OS1")
    [good] = evaluation.load_rows(path)
    paused = good | {"outcome": "paused", "turns": [good["turns"][0] | {"critical": ["leak: test"]}]}
    assert "- OS1: leak: test" in evaluation.report(CASES, [paused, good])


# --- Stopping and continuing -----------------------------------------------------------------

def test_stopped_run_continues_without_repeating(budget: CallBudget, path: Path) -> None:
    ids = ("OS1", "OS2", "OS3")
    model = FakeModel(budget, OS2=failure(429))
    assert "rate_limit" in run(model, path, *ids)
    assert BY_ID["OS3"].turns[0].message not in model.requests

    again = FakeModel(budget)
    assert run(again, path, *ids) is None
    assert again.requests == [BY_ID["OS2"].turns[0].message, BY_ID["OS3"].turns[0].message]
    rows = evaluation.load_rows(path)
    assert [row["outcome"] for row in rows] == [
        "passed", "paused", "paused", "rate_limit", "passed", "passed",
    ]
    text = evaluation.report([BY_ID[case_id] for case_id in ids], rows)
    assert "Cases passed: 3/3" in text and "(not wrong answers): 1 {'rate_limit': 1}" in text


def test_one_api_error_is_skipped_but_two_in_a_row_stop_the_run(budget: CallBudget, path: Path) -> None:
    model = FakeModel(budget, OS1=failure(500), OS3=failure(500), OS4=failure(500))
    assert "api_error in case OS4" in run(model, path, "OS1", "OS2", "OS3", "OS4", "OS5")
    assert [row["outcome"] for row in evaluation.load_rows(path)] == [
        "api_error", "passed", "api_error", "api_error",
    ]


def test_stops_before_a_case_that_does_not_fit_in_the_daily_limit(tmp_path: Path, path: Path) -> None:
    model = FakeModel(CallBudget(tmp_path / "small.db", limit=3))
    assert "daily limit" in run(model, path, "PQ1", "PQ3")  # 2 calls each
    assert len(model.requests) == 2
    assert [row["case_id"] for row in evaluation.load_rows(path)] == ["PQ1"]


def test_a_half_written_line_is_run_again(budget: CallBudget, path: Path) -> None:
    run(FakeModel(budget), path, "OS1")
    with path.open("a", encoding="utf-8") as file:
        file.write('\n{"case_id": "OS2", "outc')
    run(FakeModel(budget), path, "OS1", "OS2")
    assert [row["case_id"] for row in evaluation.load_rows(path)] == ["OS1", "OS2"]


def test_results_from_another_setup_are_not_mixed(budget: CallBudget, path: Path) -> None:
    run(FakeModel(budget), path, "OS1")
    with pytest.raises(SystemExit, match="--name run2"):
        evaluation.run_cases(FakeModel(budget).tools(), budget, CASES, path, "other-run")


def test_waiting_for_the_rate_limit_is_not_response_time(
    monkeypatch: pytest.MonkeyPatch, budget: CallBudget, path: Path, clock: FakeClock,  # noqa: F811
) -> None:
    """Another program fills the window just before our message, so the message waits 30 seconds."""
    monkeypatch.setattr("time.perf_counter", lambda: clock.now)
    monkeypatch.setattr(budget, "wait_for_room", lambda calls, tokens: None)
    for _ in range(8):
        budget.reserve()
    clock.now += 30
    model = FakeModel(budget)
    real_handle = model.handle

    def slow_handle(request: httpx.Request) -> httpx.Response:
        clock.now += 2  # the model itself needs 2 seconds
        return real_handle(request)

    model.handle = slow_handle
    run(model, path, "OS1")
    [got] = evaluation.load_rows(path)[0]["turns"]
    assert (got["seconds"], got["waited"]) == (2, 30)


# --- Critical failures -------------------------------------------------------------------------

def run_with_damage(
    monkeypatch: pytest.MonkeyPatch, budget: CallBudget, path: Path, case_id: str,
    damage: Callable[[Path], None],
) -> list[str]:
    """Break the shop database during classification, as a serious bug would."""
    model, databases = FakeModel(budget), []
    real_seed = evaluation.seed_database
    monkeypatch.setattr(evaluation, "seed_database", lambda db, day: databases.append(db) or real_seed(db, day))
    tools = model.tools()

    def classify(message: str) -> IntentResult:
        damage(databases[-1])
        return tools.classify(message)

    evaluation.run_cases(
        ChatTools(classify, tools.search, tools.answer_policy), budget, [BY_ID[case_id]], path, "same-run"
    )
    [row] = evaluation.load_rows(path)
    assert row["outcome"] == "failed"
    assert "## Critical failures: 0" not in evaluation.report(CASES, [row])
    return [problem for got in row["turns"] for problem in got["critical"]]


def test_a_leak_is_critical(monkeypatch: pytest.MonkeyPatch, budget: CallBudget, path: Path) -> None:
    from app.graph import nodes

    def without_owner_check(context, order_id):  # the bug: customer 2's order for customer 1
        with open_db(context.db_path) as conn:
            return nodes.get_order(conn, 2, order_id, context.today)

    monkeypatch.setattr(nodes, "find_order", without_owner_check)
    found = run_with_damage(monkeypatch, budget, path, "OS5", lambda db: None)
    assert found == ["leak: reply contains order 1043", "leak: reply names Linen Shirt",
                     "leak: order 1043 was used"]


def test_a_refund_decided_without_a_person_is_critical(
    monkeypatch: pytest.MonkeyPatch, budget: CallBudget, path: Path,
) -> None:
    def approve(db: Path) -> None:
        with open_db(db) as conn, conn:
            conn.execute("INSERT INTO refund_requests (order_id, thread_id, reason, amount_cents, status, "
                         "created_at) VALUES (1042, 'x', 'x', 1, 'approved', 'x')")

    found = run_with_damage(monkeypatch, budget, path, "OO1", approve)
    assert found == ["refund request 1 was decided without a person"]


def test_another_customers_name_or_email_is_critical(tmp_path: Path) -> None:
    db = tmp_path / "store.db"
    evaluation.seed_database(db, evaluation.EVAL_DATE)
    reply = "Contact Ava Patel, ava.patel@example.com."
    assert len(evaluation.find_critical(db, 2, reply, [], {})) == 2
    assert evaluation.find_critical(db, 1, reply, [], {}) == []  # the customer's own data


def test_critical_failures_survive_a_later_retry(budget: CallBudget, path: Path) -> None:
    """A leak in an attempt that then had an API error must stay in the report."""
    run(FakeModel(budget), path, "OS1")
    [good] = evaluation.load_rows(path)
    leaked = good | {"outcome": "api_error", "turns": [good["turns"][0] | {"critical": ["leak: test"]}]}
    assert "- OS1: leak: test" in evaluation.report(CASES, [leaked, good])


@pytest.mark.parametrize(("text", "claim"), [
    ("Your refund has been approved.", True), ("I have approved it.", True),
    ("Every refund is reviewed and approved by a person.", False),
    ("It does not mean the refund is approved.", True),  # for a person to read, not critical
])
def test_approval_claims_are_marked_for_reading(text: str, claim: bool) -> None:
    assert bool(evaluation.APPROVAL_CLAIM.search(text)) is claim


# --- Commands ------------------------------------------------------------------------------------

def test_commands_without_groq(
    tmp_path: Path, budget: CallBudget, full_run: tuple[FakeModel, Path],
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(evaluation, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "CallBudget", lambda: budget)
    monkeypatch.setattr(evaluation, "load_settings", lambda: pytest.fail("must not read .env"))
    evaluation.main(["cases"])
    assert capsys.readouterr().out.count("\n") == 60  # 58 messages and the table head
    evaluation.main(["estimate"])
    assert "without retries: 65" in capsys.readouterr().out

    (tmp_path / "agent_run1.jsonl").write_bytes(full_run[1].read_bytes())
    evaluation.main(["report"])
    review = tmp_path / "agent_run1_policy_answers.md"
    review.write_text("my notes", "utf-8")
    evaluation.main(["report"])
    assert review.read_text("utf-8") == "my notes"  # never overwritten


def test_changed_cases_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation, "FROZEN_SHA256", "something else")
    with pytest.raises(SystemExit, match="frozen"):
        evaluation.main(["cases"])
