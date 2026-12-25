"""The shared call counter. Time is faked and there is no network."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm.call_budget import DAILY_LIMIT, CallBudget, CallRefusedError, time_limit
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


def test_two_programs_share_one_count_and_one_pace(path: Path, clock: FakeClock) -> None:
    website, terminal = CallBudget(path), CallBudget(path)
    starts = [website.reserve()[1], terminal.reserve()[1], website.reserve()[1]]
    assert starts == [clock.now, clock.now + 7, clock.now + 14]
    assert website.used_today() == terminal.used_today() == 3


def test_calls_at_the_same_moment_get_different_places(path: Path) -> None:
    budgets = [CallBudget(path) for _ in range(4)]
    with ThreadPoolExecutor(8) as pool:
        starts = sorted(pool.map(lambda n: budgets[n % 4].reserve()[1], range(12)))
    assert all(later - earlier == 7 for earlier, later in zip(starts, starts[1:]))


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
    with time_limit(10):
        budget.reserve()
        budget.reserve()
        with pytest.raises(CallRefusedError, match="too_busy"):
            budget.reserve()
    assert budget.used_today() == 2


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
