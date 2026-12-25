"""Shared test helpers: a fake embedding function, and the real_model and groq markers."""

import re
import zlib
from typing import Any

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

FAKE_DIMENSIONS: int = 64


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-groq", action="store_true", help="also run tests that call the real Groq API")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_model: uses the real all-MiniLM-L6-v2 model (skip with -m \"not real_model\")",
    )
    config.addinivalue_line("markers", "groq: calls the real Groq API (needs --run-groq)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip groq tests unless --run-groq is given, whatever -m expression is used."""
    if config.getoption("--run-groq"):
        return
    for item in items:
        if item.get_closest_marker("groq"):
            item.add_marker(pytest.mark.skip(reason="needs --run-groq"))


class FakeEmbedding(EmbeddingFunction[Documents]):
    """Bag-of-words vectors: each word adds 1 at a position chosen by a stable hash.

    Texts that share words point in similar directions, so ranking is
    predictable. No model, no download, instant. zlib.crc32 is used instead of
    hash(), because Python randomises hash() for strings in every new process.
    """

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            vector = [0.0] * (FAKE_DIMENSIONS + 1)
            vector[FAKE_DIMENSIONS] = 0.01  # small constant: a text with no words is never all zeros
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vector[zlib.crc32(word.encode()) % FAKE_DIMENSIONS] += 1.0
            vectors.append(vector)
        return vectors

    @staticmethod
    def name() -> str:
        return "fake_bag_of_words"

    def get_config(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "FakeEmbedding":
        return FakeEmbedding()


def fake_token_count(text: str) -> int:
    """Stand-in token counter for logic tests: one token per word."""
    return len(text.split())


@pytest.fixture
def fake_embedding() -> FakeEmbedding:
    return FakeEmbedding()
