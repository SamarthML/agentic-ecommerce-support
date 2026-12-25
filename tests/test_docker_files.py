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
    copied = re.findall(r"^(?:COPY|ADD) (?!--from=model )(\S+)", dockerfile, re.MULTILINE)
    assert copied == ["requirements.txt", "app", "data/policies"]
    assert "\nUSER app\n" in dockerfile
    assert not re.search(r"KEY|SECRET|TOKEN", dockerfile)


def test_model_download_is_verified_resumed_and_before_the_code() -> None:
    dockerfile = read("Dockerfile")
    assert "MODEL_DOWNLOAD_URL" in dockerfile and "_MODEL_SHA256" in dockerfile
    assert not re.search(r"https?://(?!127\.0\.0\.1)|[0-9a-f]{64}", dockerfile)  # nothing typed by hand
    assert "--mount=type=cache" in dockerfile and "--continue-at -" in dockerfile
    assert dockerfile.index("sha256sum --check") < dockerfile.index('cp "$part" "$target"')
    assert dockerfile.index("COPY --from=model") < dockerfile.index("COPY app ./app")


def test_port_is_published_on_this_computer_only() -> None:
    assert re.findall(r'- "([\d.:]+)"', read("compose.yaml")) == ["127.0.0.1:8000:8000"]


@pytest.mark.parametrize("word", ["secrets.", "--run-groq\n", "GROQ_API_KEY"])
def test_ci_uses_no_secrets(word: str) -> None:
    assert word not in read(".github/workflows/tests.yml")
