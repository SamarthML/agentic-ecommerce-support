"""Settings, loaded from real environment variables and the .env file.

The API key is stored as a SecretStr, so printing or logging the settings shows
'**********'. Only code that calls groq_api_key.get_secret_value() sees the key.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

DEFAULT_ENV_FILE: Path = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-20b"


class MissingSettingError(RuntimeError):
    """A required setting is missing or empty."""


@dataclass(frozen=True)
class Settings:
    groq_api_key: SecretStr
    groq_model: str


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
    )
