"""The shared call counter. Time is faked (except in the two-process test) and there is no network."""

import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.db.connection import PROJECT_ROOT
from app.llm.call_budget import (
    DAILY_LIMIT,
    TOKENS_PER_WINDOW,
    CallBudget,
    CallRefusedError,
    estimate_request_tokens,
    time_limit,
)
from app.llm.client import make_groq_client
from app.llm.intent import IntentClassifierError, classify_intent
from tests.support import FAKE_KEY, answer, failure


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.waits: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr("time.time", lambda: fake.now)
    monkeypatch.setattr("time.sleep", fake.sleep)
    return fake


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "calls.db"


def groq(budget: CallBudget, *results: httpx.Response):
    """The real SDK and the real counter, on top of a fake server."""
    left = list(results)
    transport = httpx.MockTransport(lambda request: left.pop(0))
    settings = Settings(groq_api_key=SecretStr(FAKE_KEY), groq_model="m")
    return make_groq_client(settings, budget.http_client(transport))


def assert_rolling_limit(path: Path) -> list[tuple[float, int]]:
    """Check every 60-second window that ends at a call. Returns the calls in order."""
    conn = sqlite3.connect(path)
    calls = conn.execute(
        "SELECT start_at, COALESCE(total_tokens, reserved_tokens) FROM groq_calls ORDER BY start_at"
    ).fetchall()
    conn.close()
    for end, _ in calls:
        window = [tokens for start, tokens in calls if end - 60 < start <= end]
        assert len(window) <= 8
        assert sum(window) <= 7000
    return calls


def test_two_programs_share_one_count_and_one_pace(path: Path, clock: FakeClock) -> None:
    website, terminal = CallBudget(path), CallBudget(path)
    starts = [budget.reserve()[1] for budget in (website, terminal) * 5]
    assert starts == [clock.now] * 8 + [clock.now + 60] * 2  # 8 at once, then the next minute
    assert website.used_today() == terminal.used_today() == 10


def test_a_place_opens_60_seconds_after_the_oldest_call(path: Path, clock: FakeClock) -> None:
    budget = CallBudget(path)
    first = clock.now
    for _ in range(8):  # one call every 5 seconds
        assert budget.reserve()[1] == clock.now
        clock.now += 5
    assert [budget.reserve()[1] for _ in range(3)] == [first + 60, first + 65, first + 70]


def test_tokens_are_limited_too(path: Path, clock: FakeClock) -> None:
    budget = CallBudget(path)
    starts = [budget.reserve(3000)[1] for _ in range(4)]
    assert starts == [clock.now, clock.now, clock.now + 60, clock.now + 60]
    assert_rolling_limit(path)


def test_a_call_that_can_never_fit_is_refused(path: Path) -> None:
    budget = CallBudget(path)
    budget.reserve(TOKENS_PER_WINDOW)
    with pytest.raises(CallRefusedError, match="too_large"):
        budget.reserve(TOKENS_PER_WINDOW + 1)


def test_real_token_count_replaces_the_estimate(path: Path) -> None:
    budget = CallBudget(path)
    good = answer({"intent": "order_status", "order_id": None})
    used = httpx.Response(200, json=json.loads(good.content) | {
        "usage": {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540},
    })
    classify_intent(groq(budget, used), "m", "Where is it?")
    [(_, tokens)] = assert_rolling_limit(path)
    assert tokens == 540


def test_a_failed_call_keeps_its_estimate(path: Path) -> None:
    budget = CallBudget(path)
    good = answer({"intent": "order_status", "order_id": None})
    classify_intent(groq(budget, failure(500), good), "m", "Where is it?")
    failed, _ = assert_rolling_limit(path)
    assert failed[1] > 400  # at least the longest reply


def test_estimate_counts_prompt_schema_and_longest_reply() -> None:
    request = httpx.Request("POST", "https://groq.example", json={
        "messages": [{"role": "system", "content": "a" * 400}, {"role": "user", "content": "é" * 100}],
        "max_completion_tokens": 250,
    })
    assert estimate_request_tokens(request) == 101 + 100 + 250  # "{}" for the missing schema: 1


def test_wait_for_room_sleeps_until_all_calls_fit(path: Path, clock: FakeClock) -> None:
    budget = CallBudget(path)
    first = clock.now
    for _ in range(7):
        budget.reserve()
    budget.wait_for_room(1, 0)
    assert clock.now == first
    budget.wait_for_room(2, 0)
    assert clock.now == first + 60
    assert budget.used_today() == 7  # waiting takes no place


def test_waiting_time_is_added_up(path: Path, clock: FakeClock) -> None:
    budget = CallBudget(path)
    for _ in range(8):
        budget.reserve()
    classify_intent(groq(budget, answer({"intent": "unclear", "order_id": None})), "m", "Hello")
    assert budget.waited_seconds == clock.waits[-1] == 60


def test_a_counter_file_from_an_older_version_still_works(path: Path, clock: FakeClock) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE groq_calls (id INTEGER PRIMARY KEY, start_at REAL NOT NULL, "
        "status INTEGER, total_tokens INTEGER)"
    )
    conn.execute("INSERT INTO groq_calls (start_at, total_tokens) VALUES (?, 6500)", (clock.now,))
    conn.commit()
    conn.close()
    budget = CallBudget(path)
    assert budget.reserve(600)[1] == clock.now + 60
    assert budget.used_today() == 2


def test_calls_at_the_same_moment_stay_inside_the_limit(path: Path) -> None:
    budgets = [CallBudget(path) for _ in range(4)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: budgets[n % 4].reserve(500), range(20)))
    assert len(assert_rolling_limit(path)) == 20


PROCESS = """
import sys, time
from pathlib import Path
from app.llm.call_budget import CallBudget
budget = CallBudget(Path(sys.argv[1]))
print("ready", flush=True)
sys.stdin.readline()
for _ in range(15):
    budget.reserve(int(sys.argv[2]))
    time.sleep(0.005)
"""


def test_two_processes_share_the_limit(path: Path) -> None:
    """Two real Python processes reserve at the same moment, in one counter file."""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", PROCESS, str(path), tokens], cwd=PROJECT_ROOT, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        for tokens in ("600", "1500")
    ]
    for process in processes:
        assert process.stdout.readline() == "ready\n"
    for process in processes:  # both are ready: start them together
        process.stdin.write("go\n")
        process.stdin.flush()
    for process in processes:
        process.communicate(timeout=30)
        assert process.returncode == 0

    order = [tokens for _, tokens in assert_rolling_limit(path)]
    assert (order.count(600), order.count(1500)) == (15, 15)
    # They really ran at the same time: neither finished before the other started.
    assert order != sorted(order) and order != sorted(order, reverse=True)


def test_stops_at_95_and_opens_again_after_a_day(path: Path, clock: FakeClock) -> None:
    assert DAILY_LIMIT == 95
    budget = CallBudget(path)
    first = clock.now
    for _ in range(95):
        clock.now = budget.reserve()[1]
    with pytest.raises(CallRefusedError, match="daily_limit"):
        budget.reserve()
    assert budget.used_today() == 95  # a refused call is not counted
    clock.now = first + 24 * 60 * 60 + 1
    budget.reserve()


def test_fits_at_says_when_enough_old_calls_are_gone(path: Path, clock: FakeClock) -> None:
    budget = CallBudget(path, limit=5)
    first = clock.now
    for _ in range(4):
        budget.reserve()
        clock.now += 100
    day = 24 * 60 * 60
    assert budget.fits_at(1) == clock.now
    assert budget.fits_at(3) == first + 100 + day  # the two oldest calls must leave
    assert budget.fits_at(5) == first + 300 + day
    with pytest.raises(ValueError):
        budget.fits_at(6)


def test_two_programs_cannot_both_take_the_last_call(path: Path) -> None:
    budgets = [CallBudget(path, limit=1) for _ in range(4)]

    def attempt(budget: CallBudget) -> bool:
        try:
            budget.reserve()
            return True
        except CallRefusedError:
            return False

    with ThreadPoolExecutor(4) as pool:
        assert sorted(pool.map(attempt, budgets)) == [False, False, False, True]


def test_a_call_that_cannot_start_in_time_is_refused(path: Path) -> None:
    budget = CallBudget(path)
    with time_limit(45):
        for _ in range(8):
            budget.reserve()
        with pytest.raises(CallRefusedError, match="too_busy"):
            budget.reserve()
    assert budget.used_today() == 8


def test_hidden_retries_are_counted_and_the_key_is_not_stored(path: Path) -> None:
    budget = CallBudget(path)
    good = answer({"intent": "order_status", "order_id": 1042})
    classify_intent(groq(budget, failure(500), good), "m", "Where is order 1042?")
    assert budget.used_today() == 2
    stored = path.read_bytes()
    assert FAKE_KEY.encode() not in stored and b"1042" not in stored


def test_limit_reaches_the_classifier_as_daily_limit(path: Path) -> None:
    budget = CallBudget(path, limit=0)
    with pytest.raises(IntentClassifierError) as caught:
        classify_intent(groq(budget), "m", "Hello")  # the fake server has no replies to give
    assert caught.value.reason == "daily_limit"


def test_check_leaves_room_for_the_worst_case(path: Path) -> None:
    budget = CallBudget(path, limit=6)
    budget.check(6)
    budget.reserve()
    with pytest.raises(CallRefusedError):
        budget.check(6)
