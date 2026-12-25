"""Settings, loaded from real environment variables and the .env file.

Secrets are stored as SecretStr, so printing or logging the settings shows '**********'.
Only code that calls get_secret_value() sees them.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

DEFAULT_ENV_FILE: Path = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-20b"
DEFAULT_LANGFUSE_BASE_URL: str = "https://cloud.langfuse.com"
DEFAULT_HOST: str = "127.0.0.1"  # this computer only
MIN_SECRET_CHARS: int = 32


class MissingSettingError(RuntimeError):
    """A required setting is missing or empty."""


@dataclass(frozen=True)
class Settings:
    groq_api_key: SecretStr
    groq_model: str
    # Only the website needs these two. check_server_settings() makes sure they are set.
    session_secret: SecretStr = SecretStr("")
    admin_token: SecretStr = SecretStr("")
    # Optional. Without both keys, tracing is off.
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = DEFAULT_LANGFUSE_BASE_URL
    # Where the website listens. Only the Docker image changes it.
    host: str = DEFAULT_HOST


def load_settings(
    env_file: Path = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Read the settings. A real environment variable wins over the same name in .env.

    Raises MissingSettingError if GROQ_API_KEY is missing or empty.
    """
    if environ is None:
        environ = os.environ
    file_values = dotenv_values(env_file)  # an empty dict if the file does not exist

    def read(name: str) -> str:
        return (environ.get(name) or file_values.get(name) or "").strip()

    api_key = read("GROQ_API_KEY")
    if not api_key:
        raise MissingSettingError(
            "GROQ_API_KEY is missing or empty. Copy .env.example to .env and add your key."
        )
    return Settings(
        groq_api_key=SecretStr(api_key),
        groq_model=read("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
        session_secret=SecretStr(read("SESSION_SECRET")),
        admin_token=SecretStr(read("ADMIN_TOKEN")),
        langfuse_public_key=SecretStr(read("LANGFUSE_PUBLIC_KEY")),
        langfuse_secret_key=SecretStr(read("LANGFUSE_SECRET_KEY")),
        langfuse_base_url=read("LANGFUSE_BASE_URL") or DEFAULT_LANGFUSE_BASE_URL,
        host=read("APP_HOST") or DEFAULT_HOST,
    )


def check_server_settings(settings: Settings) -> None:
    """Raise MissingSettingError unless the website's two secrets are set and long enough."""
    for name, secret in (
        ("SESSION_SECRET", settings.session_secret), ("ADMIN_TOKEN", settings.admin_token)
    ):
        if len(secret.get_secret_value()) < MIN_SECRET_CHARS:
            raise MissingSettingError(
                f"{name} in .env must have at least {MIN_SECRET_CHARS} characters. Make one with: "
                'python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
