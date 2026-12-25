"""Settings tests. They never read the real .env: every test passes its own values."""

import re
from pathlib import Path

import pytest

from app.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_LANGFUSE_BASE_URL,
    MissingSettingError,
    load_settings,
)

FAKE_KEY = "fake-key-for-tests"


@pytest.fixture
def no_file(tmp_path: Path) -> Path:
    return tmp_path / "missing.env"


def test_reads_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(f"GROQ_API_KEY={FAKE_KEY}\nGROQ_MODEL=some/model\n", encoding="utf-8")
    settings = load_settings(env_file, environ={})
    assert settings.groq_api_key.get_secret_value() == FAKE_KEY
    assert settings.groq_model == "some/model"


def test_environment_variable_wins_over_file(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text("GROQ_API_KEY=from-file\n", encoding="utf-8")
    settings = load_settings(env_file, environ={"GROQ_API_KEY": FAKE_KEY})
    assert settings.groq_api_key.get_secret_value() == FAKE_KEY


def test_model_has_a_default(no_file: Path) -> None:
    assert load_settings(no_file, {"GROQ_API_KEY": FAKE_KEY}).groq_model == DEFAULT_GROQ_MODEL


@pytest.mark.parametrize("environ", [{}, {"GROQ_API_KEY": ""}, {"GROQ_API_KEY": "   "}])
def test_missing_key_gives_clear_error(no_file: Path, environ: dict[str, str]) -> None:
    with pytest.raises(MissingSettingError, match="GROQ_API_KEY.*.env.example"):
        load_settings(no_file, environ)


def test_key_is_hidden_when_printed(no_file: Path) -> None:
    settings = load_settings(no_file, {"GROQ_API_KEY": FAKE_KEY})
    for text in (str(settings), repr(settings), f"{settings.groq_api_key}"):
        assert FAKE_KEY not in text


def test_website_and_langfuse_settings(no_file: Path) -> None:
    values = {
        "GROQ_API_KEY": FAKE_KEY, "SESSION_SECRET": "hidden-1", "ADMIN_TOKEN": "hidden-2",
        "LANGFUSE_PUBLIC_KEY": "hidden-3", "LANGFUSE_SECRET_KEY": "hidden-4",
        "LANGFUSE_BASE_URL": "https://langfuse.example",
    }
    settings = load_settings(no_file, values)
    assert settings.langfuse_base_url == "https://langfuse.example"
    assert settings.session_secret.get_secret_value() == "hidden-1"
    assert settings.admin_token.get_secret_value() == "hidden-2"
    assert "hidden" not in repr(settings)
    assert load_settings(no_file, {"GROQ_API_KEY": FAKE_KEY}).langfuse_base_url == DEFAULT_LANGFUSE_BASE_URL


def test_website_listens_on_this_computer_only_by_default(no_file: Path) -> None:
    assert load_settings(no_file, {"GROQ_API_KEY": FAKE_KEY}).host == "127.0.0.1"
    assert load_settings(no_file, {"GROQ_API_KEY": FAKE_KEY, "APP_HOST": "0.0.0.0"}).host == "0.0.0.0"


def test_env_example_names_every_setting() -> None:
    example = (Path(__file__).parent.parent / ".env.example").read_text("utf-8")
    source = (Path(__file__).parent.parent / "app" / "config.py").read_text("utf-8")
    for name in re.findall(r'read\("([A-Z_]+)"\)', source):
        assert f"\n{name}=" in example
