"""Logic tests for app/rag/ingest.py, using the fake embedding (no real model)."""

from pathlib import Path

import pytest

from app.rag.chunking import DEFAULT_POLICIES_DIR, Chunk, load_chunks
from app.rag.ingest import (
    COLLECTION_NAME,
    ChunkTooLongError,
    build_index,
    check_token_limits,
    make_client,
    open_or_create_collection,
    sync_chunks,
)
from tests.conftest import FakeEmbedding, fake_token_count


def write_doc(folder: Path, name: str, markdown: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(markdown, encoding="utf-8")


def stored(chroma_dir: Path, embedding: FakeEmbedding) -> dict[str, tuple[str, dict]]:
    """Return {chunk_id: (document, metadata)} for everything in the index."""
    collection = open_or_create_collection(chroma_dir, embedding)
    data = collection.get(include=["documents", "metadatas"])
    return {
        chunk_id: (document, dict(metadata))
        for chunk_id, document, metadata in zip(data["ids"], data["documents"], data["metadatas"])
    }


# --- First ingest and repeated ingest ---------------------------------------------

def test_first_ingest_stores_every_chunk(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    summary = build_index(DEFAULT_POLICIES_DIR, tmp_path / "chroma", fake_embedding, fake_token_count)
    assert (summary.stored, summary.removed, summary.total) == (22, 0, 22)
    assert set(stored(tmp_path / "chroma", fake_embedding)) == {c.chunk_id for c in load_chunks()}


def test_metadata_and_text_are_stored(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    build_index(DEFAULT_POLICIES_DIR, tmp_path / "chroma", fake_embedding, fake_token_count)
    document, metadata = stored(tmp_path / "chroma", fake_embedding)["returns#return-windows"]
    assert metadata == {"source": "returns.md", "title": "Returns Policy", "heading": "Return windows"}
    assert document.startswith("Returns Policy > Return windows\n\n")


def test_repeated_ingest_does_not_duplicate(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    build_index(DEFAULT_POLICIES_DIR, tmp_path / "chroma", fake_embedding, fake_token_count)
    second = build_index(DEFAULT_POLICIES_DIR, tmp_path / "chroma", fake_embedding, fake_token_count)
    assert (second.stored, second.removed, second.total) == (22, 0, 22)


def test_collection_uses_cosine(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    collection = open_or_create_collection(tmp_path / "chroma", fake_embedding)
    assert collection.configuration["hnsw"]["space"] == "cosine"


def test_existing_non_cosine_collection_is_rejected(
    tmp_path: Path, fake_embedding: FakeEmbedding
) -> None:
    make_client(tmp_path / "chroma").create_collection(
        COLLECTION_NAME, embedding_function=fake_embedding, configuration={"hnsw": {"space": "l2"}}
    )
    with pytest.raises(ValueError, match="uses 'l2' distance"):
        open_or_create_collection(tmp_path / "chroma", fake_embedding)


# --- Changed and removed chunks (through real Markdown files) -------------------

def test_changed_chunk_is_updated_in_place(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    docs, chroma = tmp_path / "docs", tmp_path / "chroma"
    write_doc(docs, "faq.md", "# FAQ\n## Hours\nOpen nine to five.\n## Phone\nCall us.\n")
    build_index(docs, chroma, fake_embedding, fake_token_count)

    write_doc(docs, "faq.md", "# FAQ\n## Hours\nOpen eight to six.\n## Phone\nCall us.\n")
    summary = build_index(docs, chroma, fake_embedding, fake_token_count)

    assert (summary.stored, summary.removed, summary.total) == (2, 0, 2)
    assert stored(chroma, fake_embedding)["faq#hours"][0] == "FAQ > Hours\n\nOpen eight to six."


def test_removed_chunk_is_deleted(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    docs, chroma = tmp_path / "docs", tmp_path / "chroma"
    write_doc(docs, "faq.md", "# FAQ\n## Hours\nOpen nine to five.\n## Phone\nCall us.\n")
    build_index(docs, chroma, fake_embedding, fake_token_count)

    write_doc(docs, "faq.md", "# FAQ\n## Hours\nOpen nine to five.\n")
    summary = build_index(docs, chroma, fake_embedding, fake_token_count)

    assert (summary.stored, summary.removed, summary.total) == (1, 1, 1)
    assert set(stored(chroma, fake_embedding)) == {"faq#hours"}


def test_removed_document_is_deleted(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    docs, chroma = tmp_path / "docs", tmp_path / "chroma"
    write_doc(docs, "a.md", "# A\n## One\nx\n")
    write_doc(docs, "b.md", "# B\n## One\ny\n")
    build_index(docs, chroma, fake_embedding, fake_token_count)

    (docs / "b.md").unlink()
    summary = build_index(docs, chroma, fake_embedding, fake_token_count)
    assert summary.removed == 1
    assert set(stored(chroma, fake_embedding)) == {"a#one"}


def test_sync_refuses_empty_chunk_list(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    collection = open_or_create_collection(tmp_path / "chroma", fake_embedding)
    with pytest.raises(ValueError, match="refusing to empty"):
        sync_chunks(collection, [])


def test_sync_rejects_duplicate_ids(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    collection = open_or_create_collection(tmp_path / "chroma", fake_embedding)
    chunk = Chunk("a#one", "a.md", "A", "One", "A > One\n\nx")
    with pytest.raises(ValueError, match="unique"):
        sync_chunks(collection, [chunk, chunk])


# --- Token limit ------------------------------------------------------------------

def test_token_check_returns_largest_count() -> None:
    chunks = [Chunk("a#1", "a.md", "A", "1", "one two"), Chunk("a#2", "a.md", "A", "2", "one two three")]
    assert check_token_limits(chunks, fake_token_count, max_tokens=3) == 3


def test_token_check_names_every_long_chunk() -> None:
    chunks = [
        Chunk("a#short", "a.md", "A", "short", "one"),
        Chunk("a#long", "a.md", "A", "long", "one two three four"),
    ]
    with pytest.raises(ChunkTooLongError, match=r"a#long \(4 tokens\)") as error:
        check_token_limits(chunks, fake_token_count, max_tokens=3)
    assert "a#short" not in str(error.value)


def test_too_long_chunk_writes_nothing(tmp_path: Path, fake_embedding: FakeEmbedding) -> None:
    chroma = tmp_path / "chroma"
    with pytest.raises(ChunkTooLongError):
        build_index(DEFAULT_POLICIES_DIR, chroma, fake_embedding, lambda text: 1000)
    assert not chroma.exists()  # the check runs before the database is opened
