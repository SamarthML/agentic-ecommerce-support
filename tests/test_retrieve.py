"""Logic tests for app/rag/retrieve.py, using the fake embedding (no real model)."""

import dataclasses
from pathlib import Path

import pytest
from chromadb import Collection

from app.rag.chunking import Chunk, load_chunks
from app.rag.ingest import COLLECTION_NAME, make_client, open_or_create_collection, sync_chunks
from app.rag.retrieve import (
    MAX_DISTANCE,
    MAX_LIMIT,
    IndexNotBuiltError,
    PolicyResult,
    open_policy_collection,
    search_policies,
)
from evals.retrieval_cutoff import C8_CHUNKS, CHECK_ANSWERABLE, TUNING_ANSWERABLE
from tests.conftest import FakeEmbedding


def make_chunk(chunk_id: str, text: str) -> Chunk:
    stem, heading = chunk_id.split("#")
    return Chunk(chunk_id, f"{stem}.md", stem.title(), heading, text)


@pytest.fixture
def fruit_collection(tmp_path: Path, fake_embedding: FakeEmbedding) -> Collection:
    """Three chunks at known distances from the query "apple banana"."""
    collection = open_or_create_collection(tmp_path / "chroma", fake_embedding)
    sync_chunks(collection, [
        make_chunk("fruit#exact", "apple banana"),     # same words: distance about 0
        make_chunk("fruit#half", "apple cherry"),      # one shared word: about 0.5
        make_chunk("other#none", "zebra yak"),         # no shared words: about 1
    ])
    return collection


# --- Ordering, cutoff and result fields -------------------------------------------

def test_results_are_best_first(fruit_collection: Collection) -> None:
    results = search_policies(fruit_collection, "apple banana", 3, max_distance=2.0)
    assert [r.chunk_id for r in results] == ["fruit#exact", "fruit#half", "other#none"]
    distances = [r.distance for r in results]
    assert distances == sorted(distances)
    assert distances[0] < 0.01


def test_cutoff_drops_far_results(fruit_collection: Collection) -> None:
    results = search_policies(fruit_collection, "apple banana", 3, max_distance=0.8)
    assert [r.chunk_id for r in results] == ["fruit#exact", "fruit#half"]
    assert all(r.distance <= 0.8 for r in results)


def test_nothing_relevant_returns_empty_list(fruit_collection: Collection) -> None:
    assert search_policies(fruit_collection, "kiwi mango", 3, max_distance=0.8) == []


def test_limit_caps_the_number_of_results(fruit_collection: Collection) -> None:
    results = search_policies(fruit_collection, "apple banana", 1, max_distance=2.0)
    assert [r.chunk_id for r in results] == ["fruit#exact"]


def test_limit_above_stored_count_is_fine(fruit_collection: Collection) -> None:
    assert len(search_policies(fruit_collection, "apple", MAX_LIMIT, max_distance=2.0)) == 3


def test_result_fields_come_from_metadata(fruit_collection: Collection) -> None:
    result = search_policies(fruit_collection, "apple banana", 1, max_distance=2.0)[0]
    assert result.chunk_id == "fruit#exact"
    assert result.source == "fruit.md"
    assert result.heading == "exact"
    assert result.text == "apple banana"
    assert isinstance(result.distance, float)


def test_results_are_frozen(fruit_collection: Collection) -> None:
    result = search_policies(fruit_collection, "apple", 1, max_distance=2.0)[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.distance = 0.0  # type: ignore[misc]


def test_default_cutoff_is_the_constant(fruit_collection: Collection) -> None:
    for result in search_policies(fruit_collection, "apple", 3):
        assert result.distance <= MAX_DISTANCE


def test_search_on_policy_chunks_finds_policy_source(
    tmp_path: Path, fake_embedding: FakeEmbedding
) -> None:
    collection = open_or_create_collection(tmp_path / "chroma", fake_embedding)
    sync_chunks(collection, load_chunks())
    results = search_policies(collection, "warranty claim", 3, max_distance=2.0)
    assert results[0].source == "warranty.md"
    assert isinstance(results[0], PolicyResult)


# --- Input errors -------------------------------------------------------------------

@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_is_rejected(fruit_collection: Collection, query: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        search_policies(fruit_collection, query)


@pytest.mark.parametrize("query", [None, 42, ["apple"]])
def test_non_string_query_is_rejected(fruit_collection: Collection, query: object) -> None:
    with pytest.raises(ValueError, match="must be a string"):
        search_policies(fruit_collection, query)  # type: ignore[arg-type]


@pytest.mark.parametrize("limit", [0, -1, MAX_LIMIT + 1])
def test_out_of_range_limit_is_rejected(fruit_collection: Collection, limit: int) -> None:
    with pytest.raises(ValueError, match="between 1 and"):
        search_policies(fruit_collection, "apple", limit)


@pytest.mark.parametrize("limit", [True, 3.0, "3", None])
def test_non_int_limit_is_rejected(fruit_collection: Collection, limit: object) -> None:
    with pytest.raises(ValueError, match="must be an int"):
        search_policies(fruit_collection, "apple", limit)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_distance", [-0.1, 2.1])
def test_invalid_max_distance_is_rejected(fruit_collection: Collection, max_distance: float) -> None:
    with pytest.raises(ValueError, match="max_distance"):
        search_policies(fruit_collection, "apple", max_distance=max_distance)


# --- Index not built ---------------------------------------------------------------

def test_missing_folder_raises_and_creates_nothing(
    tmp_path: Path, fake_embedding: FakeEmbedding
) -> None:
    chroma = tmp_path / "chroma"
    with pytest.raises(IndexNotBuiltError, match="python -m app.rag.ingest"):
        open_policy_collection(chroma, fake_embedding)
    assert not chroma.exists()


def test_missing_collection_raises(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    make_client(tmp_path / "chroma")  # creates the database, but no collection
    with pytest.raises(IndexNotBuiltError, match="not found"):
        open_policy_collection(tmp_path / "chroma", fake_embedding)


def test_empty_collection_raises(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    make_client(tmp_path / "chroma").create_collection(
        COLLECTION_NAME, embedding_function=fake_embedding, configuration={"hnsw": {"space": "cosine"}}
    )
    with pytest.raises(IndexNotBuiltError, match="empty"):
        open_policy_collection(tmp_path / "chroma", fake_embedding)


def test_search_on_empty_collection_raises(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    collection = open_or_create_collection(tmp_path / "chroma", fake_embedding)
    with pytest.raises(IndexNotBuiltError, match="empty"):
        search_policies(collection, "apple")


def test_built_index_opens(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    sync_chunks(open_or_create_collection(tmp_path / "chroma", fake_embedding), load_chunks())
    assert open_policy_collection(tmp_path / "chroma", fake_embedding).count() == 22


# --- The question sets refer to real chunks (checked without the model) -----------

def test_expected_chunks_exist() -> None:
    chunk_ids = {chunk.chunk_id for chunk in load_chunks()}
    for question in TUNING_ANSWERABLE + CHECK_ANSWERABLE:
        for chunk_id in question.expected_chunks:
            assert chunk_id in chunk_ids, f"{question.qid}: {chunk_id}"


def test_c8_accepted_chunks_state_the_warranty_rule() -> None:
    texts = {chunk.chunk_id: chunk.text for chunk in load_chunks()}
    for chunk_id in C8_CHUNKS:
        text = texts[chunk_id].lower()
        assert "final-sale items" in text and "covered by the warranty" in text, chunk_id
