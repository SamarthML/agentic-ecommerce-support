"""Search the policy index (design rule 4: answers must come from a real source).

search_policies() returns the closest chunks, best first, and drops any chunk
whose cosine distance is above MAX_DISTANCE. An empty list means "nothing
relevant was found": the agent must say so and hand off, not guess.
"""

from dataclasses import dataclass
from pathlib import Path

from chromadb import Collection, Documents, EmbeddingFunction
from chromadb.errors import NotFoundError

from app.rag.ingest import COLLECTION_NAME, DEFAULT_CHROMA_DIR, get_embedding_function, make_client

# Cosine distance = 1 - cosine similarity: 0 = same direction, 2 = opposite direction.
#
# Chosen on the tuning set in evals/retrieval_cutoff.py (all-MiniLM-L6-v2, 22 chunks):
#   answerable questions, top-1 distance: 0.214 to 0.610 (worst: T9)
#   unrelated questions, top-1 distance:  0.868 to 0.940 (best: U1)
#   rule fixed before measuring: midpoint of 0.610 and 0.868 = 0.739, rounded to 0.74.
# Re-measure if the documents or the embedding model change.
MAX_DISTANCE: float = 0.74

DEFAULT_LIMIT: int = 3
MAX_LIMIT: int = 10

INGEST_HINT: str = "Build it first with: python -m app.rag.ingest"


class IndexNotBuiltError(RuntimeError):
    """The policy index is missing or empty."""


@dataclass(frozen=True)
class PolicyResult:
    chunk_id: str
    source: str
    heading: str
    text: str
    distance: float  # cosine distance: smaller is closer


def open_policy_collection(
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    embedding_function: EmbeddingFunction[Documents] | None = None,
) -> Collection:
    """Open the existing policy collection.

    Raises IndexNotBuiltError if the folder, the collection or its chunks are missing.
    The folder is checked first, because opening a client would create it.
    """
    if not chroma_dir.is_dir():
        raise IndexNotBuiltError(f"Policy index folder not found: {chroma_dir}. {INGEST_HINT}")
    if embedding_function is None:
        embedding_function = get_embedding_function()

    client = make_client(chroma_dir)
    try:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=embedding_function)
    except NotFoundError:
        raise IndexNotBuiltError(
            f"Collection {COLLECTION_NAME!r} not found in {chroma_dir}. {INGEST_HINT}"
        ) from None
    if collection.count() == 0:
        raise IndexNotBuiltError(f"Collection {COLLECTION_NAME!r} is empty. {INGEST_HINT}")
    return collection


def validate_query(query: object) -> str:
    """Return the query without surrounding spaces. Raise ValueError if it is not usable text."""
    if not isinstance(query, str):
        raise ValueError(f"query must be a string, got {type(query).__name__}")
    text = query.strip()
    if not text:
        raise ValueError("query must not be empty")
    return text


def validate_limit(limit: object) -> int:
    """Raise ValueError unless limit is an int from 1 to MAX_LIMIT. bool is rejected."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"limit must be an int, got {type(limit).__name__}")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}, got {limit}")
    return limit


def search_policies(
    collection: Collection,
    query: str,
    limit: int = DEFAULT_LIMIT,
    *,
    max_distance: float = MAX_DISTANCE,
) -> list[PolicyResult]:
    """Return up to `limit` chunks within max_distance of the query, best match first.

    Returns an empty list when no chunk is close enough.
    """
    text = validate_query(query)
    validate_limit(limit)
    if not 0.0 <= max_distance <= 2.0:
        raise ValueError(f"max_distance must be between 0 and 2, got {max_distance}")

    stored = collection.count()
    if stored == 0:
        raise IndexNotBuiltError(f"Collection {collection.name!r} is empty. {INGEST_HINT}")

    response = collection.query(
        query_texts=[text],
        n_results=min(limit, stored),
        include=["documents", "metadatas", "distances"],
    )
    results = [
        PolicyResult(
            chunk_id=chunk_id,
            source=str(metadata["source"]),
            heading=str(metadata["heading"]),
            text=document,
            distance=float(distance),
        )
        for chunk_id, document, metadata, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
        )
    ]
    relevant = [result for result in results if result.distance <= max_distance]
    return sorted(relevant, key=lambda result: (result.distance, result.chunk_id))
