"""Build or update the policy vector index in data/chroma.

Every chunk from app/rag/chunking.py is stored once, keyed by its chunk_id.
Running this again updates changed chunks and removes chunks whose section
no longer exists, so the index always matches the Markdown files.

Run from the project root:
    python -m app.rag.ingest
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb import Collection, Documents, EmbeddingFunction
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from tokenizers import Tokenizer

from app.db.connection import DATA_DIR
from app.rag.chunking import DEFAULT_POLICIES_DIR, Chunk, load_chunks

DEFAULT_CHROMA_DIR: Path = DATA_DIR / "chroma"
COLLECTION_NAME: str = "policies"
DISTANCE_SPACE: str = "cosine"

# all-MiniLM-L6-v2 reads at most 256 tokens, counting the special [CLS] and [SEP]
# tokens. Chroma's built-in tokenizer silently cuts longer text to 256.
MODEL_MAX_TOKENS: int = 256


class ChunkTooLongError(ValueError):
    """A chunk has more tokens than the embedding model can read."""


@dataclass(frozen=True)
class IngestSummary:
    stored: int        # chunks upserted in this run
    removed: int       # stale chunks deleted in this run
    total: int         # chunks in the index afterwards
    largest_tokens: int


# --- Model and client ----------------------------------------------------------

def get_embedding_function() -> ONNXMiniLM_L6_V2:
    """Return Chroma's built-in local all-MiniLM-L6-v2 model. No API key needed."""
    return ONNXMiniLM_L6_V2()


def load_token_counter(embedding_function: ONNXMiniLM_L6_V2) -> Callable[[str], int]:
    """Return a function that counts the model's real tokens for a text.

    Uses the model's own tokenizer.json, but with truncation and padding turned
    off. Chroma's copy truncates and pads to 256, so it always reports 256 or less.
    """
    embedding_function(["download check"])  # downloads the model files on first use
    tokenizer_path = (
        Path(embedding_function.DOWNLOAD_PATH)
        / embedding_function.EXTRACTED_FOLDER_NAME
        / "tokenizer.json"
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text).ids)  # includes [CLS] and [SEP]

    return count_tokens


def make_client(chroma_dir: Path) -> chromadb.ClientAPI:
    """Open the on-disk Chroma database. Creates the folder if it does not exist."""
    return chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def open_or_create_collection(
    chroma_dir: Path,
    embedding_function: EmbeddingFunction[Documents],
) -> Collection:
    """Return the policy collection, creating it with cosine distance if needed.

    Raises ValueError if an existing collection uses a different distance.
    """
    client = make_client(chroma_dir)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        configuration={"hnsw": {"space": DISTANCE_SPACE}},
    )
    space = collection.configuration["hnsw"]["space"]
    if space != DISTANCE_SPACE:
        raise ValueError(
            f"Collection {COLLECTION_NAME!r} uses {space!r} distance, expected "
            f"{DISTANCE_SPACE!r}. Delete {chroma_dir} and run ingest again."
        )
    return collection


# --- Ingest steps ----------------------------------------------------------------

def check_token_limits(
    chunks: list[Chunk],
    count_tokens: Callable[[str], int],
    max_tokens: int = MODEL_MAX_TOKENS,
) -> int:
    """Raise ChunkTooLongError if any chunk is over max_tokens. Return the largest count."""
    counts = {chunk.chunk_id: count_tokens(chunk.text) for chunk in chunks}
    too_long = {chunk_id: n for chunk_id, n in counts.items() if n > max_tokens}
    if too_long:
        details = ", ".join(f"{chunk_id} ({n} tokens)" for chunk_id, n in too_long.items())
        raise ChunkTooLongError(
            f"Chunks over the {max_tokens}-token model limit would be cut off "
            f"silently: {details}. Split these sections."
        )
    return max(counts.values(), default=0)


def sync_chunks(collection: Collection, chunks: list[Chunk]) -> tuple[int, int]:
    """Make the collection hold exactly these chunks. Return (stored, removed).

    Upsert first, delete second: if the upsert fails, nothing has been removed.
    """
    if not chunks:
        raise ValueError("No chunks to store; refusing to empty the index")
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Chunk IDs must be unique")

    collection.upsert(
        ids=chunk_ids,
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {"source": chunk.source, "title": chunk.title, "heading": chunk.heading}
            for chunk in chunks
        ],
    )

    stored_ids = set(collection.get(include=[])["ids"])
    stale_ids = sorted(stored_ids - set(chunk_ids))
    if stale_ids:
        collection.delete(ids=stale_ids)
    return len(chunk_ids), len(stale_ids)


def build_index(
    policies_dir: Path,
    chroma_dir: Path,
    embedding_function: EmbeddingFunction[Documents],
    count_tokens: Callable[[str], int],
) -> IngestSummary:
    """Load the chunks, check their token counts, then sync them into the index.

    The token check runs before the database is opened, so a too-long chunk
    never creates or changes the index.
    """
    chunks = load_chunks(policies_dir)
    largest_tokens = check_token_limits(chunks, count_tokens)
    collection = open_or_create_collection(chroma_dir, embedding_function)
    stored, removed = sync_chunks(collection, chunks)
    return IngestSummary(stored, removed, collection.count(), largest_tokens)


def main() -> None:
    embedding_function = get_embedding_function()
    summary = build_index(
        DEFAULT_POLICIES_DIR,
        DEFAULT_CHROMA_DIR,
        embedding_function,
        load_token_counter(embedding_function),
    )
    print(f"Index: {DEFAULT_CHROMA_DIR} (collection {COLLECTION_NAME!r}, {DISTANCE_SPACE})")
    print(f"Stored: {summary.stored}")
    print(f"Removed: {summary.removed}")
    print(f"Total in index: {summary.total}")
    print(f"Largest chunk: {summary.largest_tokens} tokens (limit {MODEL_MAX_TOKENS})")


if __name__ == "__main__":
    main()
