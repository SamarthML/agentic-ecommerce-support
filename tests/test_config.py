"""Settings tests. They never read the real .env: every test passes its own values."""

from pathlib import Path

import pytest

from app.config import DEFAULT_GROQ_MODEL, MissingSettingError, load_settings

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
