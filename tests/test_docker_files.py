"""The Docker and CI files keep secrets out and the demo private. Docker itself is not started."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def read(name: str) -> str:
    return (ROOT / name).read_text("utf-8")


def test_only_listed_files_enter_the_image() -> None:
    rules = [line for line in read(".dockerignore").splitlines() if line and not line.startswith("#")]
    assert rules[0] == "*"
    assert [rule for rule in rules if rule.startswith("!")] == ["!requirements.txt", "!app", "!data/policies"]
    assert "**/.env*" in rules[4:]  # after the exceptions, so it wins


def test_image_copies_no_secrets_and_does_not_run_as_root() -> None:
    dockerfile = read("Dockerfile")
    copied = re.findall(r"^(?:COPY|ADD) (\S+)", dockerfile, re.MULTILINE)
    assert copied == ["requirements.txt", "app", "data/policies"]
    assert "\nUSER app\n" in dockerfile
    assert not re.search(r"KEY|SECRET|TOKEN", dockerfile)


def test_port_is_published_on_this_computer_only() -> None:
    assert re.findall(r'- "([\d.:]+)"', read("compose.yaml")) == ["127.0.0.1:8000:8000"]


@pytest.mark.parametrize("word", ["secrets.", "--run-groq\n", "GROQ_API_KEY"])
def test_ci_uses_no_secrets(word: str) -> None:
    assert word not in read(".github/workflows/tests.yml")
