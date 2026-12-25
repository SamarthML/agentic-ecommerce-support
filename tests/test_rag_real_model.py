"""Tests with the real all-MiniLM-L6-v2 model.

Skip them with:  python -m pytest -m "not real_model"
The first run downloads the model (79 MB) to ~/.cache/chroma; later runs are offline.

Known failures are marked xfail(strict=True) with the measured reason. They were
not fixed by changing the cutoff, the questions or the documents. strict=True
means the test goes red if one starts passing, so the mark gets removed.
"""

from pathlib import Path

import pytest
from chromadb import Collection
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.rag.chunking import DEFAULT_POLICIES_DIR, load_chunks
from app.rag.ingest import MODEL_MAX_TOKENS, build_index, load_token_counter
from app.rag.retrieve import MAX_DISTANCE, open_policy_collection, search_policies
from evals.retrieval_cutoff import (
    CHECK_ANSWERABLE,
    CHECK_UNRELATED,
    SENTENCE_PAIRS,
    TUNING_ANSWERABLE,
    TUNING_UNRELATED,
    UNANSWERED_RELATED,
    Question,
    cosine_distance,
    evaluate,
)

pytestmark = pytest.mark.real_model

KNOWN_FAILURES: dict[str, str] = {
    "T1": "top-1 is products#shoes (0.359), which states the 30-day window, but returns.md "
          "was the expected source; returns#return-windows is 2nd (0.560)",
    "C10": "top-1 is returns#cancelled-orders (0.363894), beating the expected "
           "shipping#cancelling-or-changing-an-order (0.364149) by 0.0003",
}
UNANSWERED_REASON = (
    "distance measures topic, not whether the answer is present: related questions "
    "our documents do not answer still pass the cutoff"
)


def with_known_failures(questions: tuple[Question, ...]) -> list:
    return [
        pytest.param(
            q, id=q.qid,
            marks=pytest.mark.xfail(reason=KNOWN_FAILURES[q.qid], strict=True)
            if q.qid in KNOWN_FAILURES else (),
        )
        for q in questions
    ]


@pytest.fixture(scope="module")
def model() -> ONNXMiniLM_L6_V2:
    return ONNXMiniLM_L6_V2()


@pytest.fixture(scope="module")
def chroma_dir(tmp_path_factory: pytest.TempPathFactory, model: ONNXMiniLM_L6_V2) -> Path:
    path = tmp_path_factory.mktemp("real") / "chroma"
    build_index(DEFAULT_POLICIES_DIR, path, model, load_token_counter(model))
    return path


@pytest.fixture(scope="module")
def collection(chroma_dir: Path, model: ONNXMiniLM_L6_V2) -> Collection:
    return open_policy_collection(chroma_dir, model)


# --- Tokens -------------------------------------------------------------------------

def test_model_limit_matches_constant(model: ONNXMiniLM_L6_V2) -> None:
    assert model.max_tokens() == MODEL_MAX_TOKENS == 256


def test_builtin_tokenizer_hides_long_text(model: ONNXMiniLM_L6_V2) -> None:
    """Why we need our own counter: Chroma's tokenizer cuts and pads to 256."""
    long_text = "word " * 400
    model(["load"])
    assert len(model.tokenizer.encode(long_text).ids) == 256
    assert load_token_counter(model)(long_text) == 402  # 400 words + [CLS] + [SEP]


def test_every_chunk_is_within_real_token_limit(model: ONNXMiniLM_L6_V2) -> None:
    count_tokens = load_token_counter(model)
    for chunk in load_chunks():
        assert count_tokens(chunk.text) <= MODEL_MAX_TOKENS, chunk.chunk_id


# --- Ingest -------------------------------------------------------------------------

def test_real_ingest_is_idempotent(chroma_dir: Path, model: ONNXMiniLM_L6_V2) -> None:
    summary = build_index(DEFAULT_POLICIES_DIR, chroma_dir, model, load_token_counter(model))
    assert (summary.stored, summary.removed, summary.total) == (22, 0, 22)


# --- Retrieval quality (the Phase 2 "Done when") ---------------------------------

@pytest.mark.parametrize("question", with_known_failures(TUNING_ANSWERABLE + CHECK_ANSWERABLE))
def test_answerable_question_finds_right_source(collection: Collection, question: Question) -> None:
    result = evaluate(collection, question, MAX_DISTANCE)
    assert result.top1_correct, f"top-1 was {result.top1.chunk_id} ({result.top1.distance:.3f})"
    assert result.within_cutoff, f"top-1 distance {result.top1.distance:.3f} > {MAX_DISTANCE}"


@pytest.mark.parametrize("question", TUNING_UNRELATED + CHECK_UNRELATED, ids=lambda q: q.qid)
def test_unrelated_question_returns_nothing(collection: Collection, question: Question) -> None:
    assert search_policies(collection, question.text) == []


@pytest.mark.xfail(reason=UNANSWERED_REASON, strict=True)
@pytest.mark.parametrize("question", UNANSWERED_RELATED, ids=lambda q: q.qid)
def test_unanswerable_related_question_returns_nothing(
    collection: Collection, question: Question
) -> None:
    assert search_policies(collection, question.text) == []


def test_negation_is_not_separated_by_distance(model: ONNXMiniLM_L6_V2) -> None:
    """Opposite meanings can be close vectors, so the cutoff cannot tell them apart."""
    for first, second in SENTENCE_PAIRS:
        a, b = model([first, second])
        assert cosine_distance(list(a), list(b)) < MAX_DISTANCE
