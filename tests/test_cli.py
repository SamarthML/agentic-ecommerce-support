"""The terminal commands, with fake LLM tools and scripted typing. No network."""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from app.chat_tools import ChatTools
from app.cli import main, show
from app.config import MissingSettingError
from app.db.seed import seed_database
from tests.support import FakeClassifier, intent, not_expected, rows

ANSWERS = {
    "Refund 1042": intent("return_refund", 1042),
    "Write me a poem": intent("out_of_scope"),
}


@pytest.fixture
def run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Callable:
    """run(command, *typed) returns the exit code and everything printed."""
    db_path = tmp_path / "store.db"
    seed_database(db_path, date.today())  # the CLI uses the real date

    def run_command(command: str, *typed: str | Callable[[], None]) -> tuple[int, str]:
        lines = iter(typed)

        def read(prompt: str) -> str:
            line = next(lines, None)
            if line is None:
                raise EOFError
            if callable(line):  # something that happens while the chat is open
                line()
                return read(prompt)
            return line

        code = main(
            command.split(), db_path=db_path, checkpoint_path=tmp_path / "checkpoints.db", read=read,
            make_tools=lambda: ChatTools(FakeClassifier(ANSWERS), not_expected, not_expected),
        )
        output = capsys.readouterr()
        return code, output.out + output.err

    run_command.db_path = db_path  # type: ignore[attr-defined]
    return run_command


def test_customers(run: Callable) -> None:
    code, output = run("customers")
    assert code == 0 and "1  Ava Patel" in output and "10  Oliver Brown  (0 orders)" in output


def test_refund_from_chat_to_approval_and_back(run: Callable) -> None:
    _, output = run("chat --customer 1 --thread t", "Refund 1042", "/quit")
    assert "waiting for review" in output
    _, output = run("refunds list")
    assert "Refund 1: order 1042, customer 1, $89.99" in output
    assert "Customer wrote: Refund 1042" in output
    code, output = run("refunds approve 1 --by Dana")
    assert code == 0 and "is now approved by Dana" in output and "chat was updated" in output
    _, output = run("refunds list")
    assert output == "No refunds are waiting.\n"
    _, output = run("chat --customer 1 --thread t", "Write me a poem")
    assert "Agent: Our support team approved refund request 1" in output
    assert "I can only help with this shop" in output


def test_decision_appears_in_an_open_chat(run: Callable, tmp_path: Path) -> None:
    def reject_elsewhere() -> None:
        assert main(["refunds", "reject", "1", "--by", "Eve"], db_path=run.db_path,
                    checkpoint_path=tmp_path / "checkpoints.db") == 0

    _, output = run("chat --customer 1 --thread t", "Refund 1042", reject_elsewhere, "Write me a poem")
    assert output.count("Agent: Our support team rejected refund request 1") == 1


def test_typing_the_approve_command_in_chat_approves_nothing(run: Callable) -> None:
    run("chat --customer 1 --thread t", "Refund 1042", "refunds approve 1 --by Dana")
    assert rows(run.db_path, "SELECT status FROM refund_requests") == [{"status": "pending"}]


def test_new_chats_get_different_ids(run: Callable) -> None:
    first, second = run("chat --customer 1")[1], run("chat --customer 1")[1]
    assert first.split(".")[0] != second.split(".")[0]


@pytest.mark.parametrize(("command", "problem"), [
    ("chat --customer 2 --thread t", "This conversation is not available."),
    ("chat --customer 99", "Customer 99 does not exist"),
    ("refunds approve 99 --by Dana", "does not exist"),
])
def test_problems_are_one_line(run: Callable, command: str, problem: str) -> None:
    run("chat --customer 1 --thread t", "Refund 1042")
    code, output = run(command)
    assert code == 1 and problem in output and len(output.strip().splitlines()) == 1


def test_missing_key_is_one_line(run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    def no_key() -> ChatTools:
        raise MissingSettingError("GROQ_API_KEY is missing")

    assert main(["chat", "--customer", "1"], db_path=run.db_path, make_tools=no_key) == 1
    assert capsys.readouterr().err == "Error: GROQ_API_KEY is missing\n"


def test_missing_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["customers"], db_path=tmp_path / "none.db") == 1
    assert "python -m app.db.seed" in capsys.readouterr().err
    assert not (tmp_path / "none.db").exists()


def test_control_characters_are_not_printed(capsys: pytest.CaptureFixture[str]) -> None:
    show("Refund\x1b[2K\r 1\nnext")
    assert capsys.readouterr().out == "Refund[2K 1\nnext\n"
