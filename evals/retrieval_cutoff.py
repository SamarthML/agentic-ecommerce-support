"""Measure retrieval distances, to choose and then check MAX_DISTANCE.

Needs the real index first:  python -m app.rag.ingest
Then:
    python -m evals.retrieval_cutoff tuning      # used to choose MAX_DISTANCE
    python -m evals.retrieval_cutoff check       # held-out set, run after choosing
    python -m evals.retrieval_cutoff unanswered  # related, but our documents have no answer
    python -m evals.retrieval_cutoff pairs       # distance between two sentences

Grading:
- Answerable question passes only if the top result has an expected source
  (or, for match="chunk", is one of the expected chunks) AND is within MAX_DISTANCE.
- Unrelated question passes only if nothing is within MAX_DISTANCE.
- "exact in top 3" reports whether an expected chunk is among the results the
  LLM would receive (top 3 after the cutoff).
"""

import sys
from dataclasses import dataclass

from chromadb import Collection

from app.rag.ingest import get_embedding_function
from app.rag.retrieve import MAX_DISTANCE, PolicyResult, open_policy_collection, search_policies

TOP_K: int = 3


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    expected_chunks: tuple[str, ...] = ()  # empty for unrelated questions
    match: str = "source"  # "source": any chunk of an expected document; "chunk": exact chunk

    @property
    def expected_sources(self) -> set[str]:
        return {f"{chunk_id.split('#')[0]}.md" for chunk_id in self.expected_chunks}


# --- Tuning set: used to choose MAX_DISTANCE -------------------------------------

TUNING_ANSWERABLE: tuple[Question, ...] = (
    Question("T1", "How many days do I have to return a pair of shoes?", ("returns#return-windows",)),
    Question("T2", "Can I return earbuds I bought three weeks ago?",
             ("returns#return-windows", "products#electronics")),
    Question("T3", "Can I return something I bought as final sale?", ("returns#final-sale-items",)),
    Question("T4", "My order was cancelled, can I get a refund?", ("returns#cancelled-orders",)),
    Question("T5", "What does the shipped status mean?", ("shipping#order-statuses",)),
    Question("T6", "When is my order considered late?", ("shipping#late-orders",)),
    Question("T7", "How long is the warranty?", ("warranty#warranty-length",)),
    Question("T8", "Does the warranty cover accidental damage?", ("warranty#what-the-warranty-covers",)),
    Question("T9", "Which category is the Phone Case in?", ("products#electronics",)),
    Question("T10", "Can I change my order after placing it?",
             ("shipping#cancelling-or-changing-an-order",)),
)

TUNING_UNRELATED: tuple[Question, ...] = (
    Question("U1", "Write me a poem about the sea"),
    Question("U2", "What is the capital of France?"),
    Question("U3", "How do I bake sourdough bread?"),
    Question("U4", "Who won the football World Cup in 2018?"),
    Question("U5", "Explain how a car engine works"),
)

# --- Check set: run once after MAX_DISTANCE is fixed ---------------------------

# C8: only chunks whose text states that final-sale items are covered by the
# warranty (checked by tests/test_retrieve.py). warranty#warranty-or-return only
# implies it, so it is not accepted.
C8_CHUNKS: tuple[str, ...] = (
    "warranty#final-sale-items",
    "returns#final-sale-items",
    "products#final-sale-items",
)

CHECK_ANSWERABLE: tuple[Question, ...] = (
    Question("C1", "Is the last day of the return window included?", ("returns#return-windows",)),
    Question("C2", "Who approves my refund?", ("returns#how-refunds-are-approved",)),
    Question("C3", "My refund request was rejected, can I submit it again?",
             ("returns#how-refunds-are-approved",)),
    Question("C4", "Can I send back only part of my order?", ("returns#orders-with-more-than-one-item",)),
    Question("C5", "My package hasn't arrived yet, can I return it?",
             ("returns#orders-that-have-not-arrived-yet",)),
    Question("C6", "I received the wrong item, what should I do?", ("shipping#damaged-or-wrong-items",)),
    Question("C7", "How do I make a warranty claim?", ("warranty#how-to-make-a-warranty-claim",)),
    Question("C8", "Are final-sale items covered by the warranty?", C8_CHUNKS, match="chunk"),
    Question("C9", "What kinds of shoes do you sell?", ("products#shoes",)),
    Question("C10", "Can I cancel my order?", ("shipping#cancelling-or-changing-an-order",)),
)

CHECK_UNRELATED: tuple[Question, ...] = (
    Question("V1", "What's the weather like tomorrow?"),
    Question("V2", "Translate 'good morning' into Spanish"),
    Question("V3", "Recommend a good science fiction novel"),
    Question("V4", "What is 17 times 23?"),
    Question("V5", "How do I fix a flat bicycle tyre?"),
)

# --- Related, but not answered by our documents (reported only) ------------------

UNANSWERED_RELATED: tuple[Question, ...] = (
    Question("R1", "How long does a refund take to reach my bank?"),
    Question("R2", "Do you offer free return shipping?"),
    Question("R3", "Can I exchange my shoes for a different size?"),
)

SENTENCE_PAIRS: tuple[tuple[str, str], ...] = (
    ("You can return this", "You cannot return this"),
)


# --- Evaluation -------------------------------------------------------------------

@dataclass(frozen=True)
class QuestionResult:
    question: Question
    raw_top: tuple[PolicyResult, ...]  # top 3 with no cutoff, best first
    max_distance: float

    @property
    def top1(self) -> PolicyResult:
        return self.raw_top[0]

    @property
    def returned(self) -> tuple[PolicyResult, ...]:
        """What search_policies returns with the cutoff: what the LLM would receive."""
        return tuple(r for r in self.raw_top if r.distance <= self.max_distance)

    @property
    def top1_correct(self) -> bool:
        if self.question.match == "chunk":
            return self.top1.chunk_id in self.question.expected_chunks
        return self.top1.source in self.question.expected_sources

    @property
    def within_cutoff(self) -> bool:
        return self.top1.distance <= self.max_distance

    @property
    def exact_in_top3(self) -> bool:
        return any(r.chunk_id in self.question.expected_chunks for r in self.returned)

    @property
    def passed(self) -> bool:
        if self.question.expected_chunks:          # answerable
            return self.top1_correct and self.within_cutoff
        return not self.returned                   # unrelated: must return nothing


def evaluate(collection: Collection, question: Question, max_distance: float) -> QuestionResult:
    """Search without a cutoff (so distances are visible), then grade with max_distance."""
    raw = search_policies(collection, question.text, TOP_K, max_distance=2.0)
    return QuestionResult(question, tuple(raw), max_distance)


def evaluate_all(
    collection: Collection, questions: tuple[Question, ...], max_distance: float
) -> list[QuestionResult]:
    return [evaluate(collection, question, max_distance) for question in questions]


def yes_no(value: bool) -> str:
    return "yes" if value else "NO"


def print_answerable(results: list[QuestionResult]) -> None:
    print("| ID | Question | Top-1 chunk | Top-1 dist | Correct top-1 | Within cutoff "
          "| Exact chunk in top 3 | 2nd / 3rd dist | Pass |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        others = " / ".join(f"{x.distance:.3f}" for x in r.raw_top[1:])
        print(f"| {r.question.qid} | {r.question.text} | {r.top1.chunk_id} | {r.top1.distance:.3f} "
              f"| {yes_no(r.top1_correct)} | {yes_no(r.within_cutoff)} | {yes_no(r.exact_in_top3)} "
              f"| {others} | {'PASS' if r.passed else 'FAIL'} |")


def print_unrelated(results: list[QuestionResult]) -> None:
    print("| ID | Question | Closest chunk | Closest dist | Results returned | Pass |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r.question.qid} | {r.question.text} | {r.top1.chunk_id} | {r.top1.distance:.3f} "
              f"| {len(r.returned)} | {'PASS' if r.passed else 'FAIL'} |")


def print_summary(answerable: list[QuestionResult], unrelated: list[QuestionResult]) -> None:
    worst_answerable = max(r.top1.distance for r in answerable)
    best_unrelated = min(r.top1.distance for r in unrelated)
    print()
    print(f"Answerable top-1 distance: min {min(r.top1.distance for r in answerable):.3f}, "
          f"max {worst_answerable:.3f}")
    print(f"Unrelated  top-1 distance: min {best_unrelated:.3f}, "
          f"max {max(r.top1.distance for r in unrelated):.3f}")
    print(f"Midpoint (worst answerable, best unrelated): {(worst_answerable + best_unrelated) / 2:.3f}")
    print(f"Answerable passed: {sum(r.passed for r in answerable)}/{len(answerable)}")
    print(f"Unrelated passed:  {sum(r.passed for r in unrelated)}/{len(unrelated)}")


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return 1.0 - dot / (norm_a * norm_b)


def main(argv: list[str]) -> None:
    mode = argv[0] if argv else "tuning"
    print(f"MAX_DISTANCE = {MAX_DISTANCE}")
    if mode == "pairs":
        model = get_embedding_function()
        for first, second in SENTENCE_PAIRS:
            a, b = model([first, second])
            print(f"cosine distance({first!r}, {second!r}) = {cosine_distance(list(a), list(b)):.3f}")
        return

    collection = open_policy_collection()
    if mode == "tuning":
        answerable = evaluate_all(collection, TUNING_ANSWERABLE, MAX_DISTANCE)
        unrelated = evaluate_all(collection, TUNING_UNRELATED, MAX_DISTANCE)
    elif mode == "check":
        answerable = evaluate_all(collection, CHECK_ANSWERABLE, MAX_DISTANCE)
        unrelated = evaluate_all(collection, CHECK_UNRELATED, MAX_DISTANCE)
    elif mode == "unanswered":
        print_unrelated(evaluate_all(collection, UNANSWERED_RELATED, MAX_DISTANCE))
        return
    else:
        raise SystemExit(f"Unknown mode {mode!r}: use tuning, check, unanswered or pairs")

    print_answerable(answerable)
    print()
    print_unrelated(unrelated)
    print_summary(answerable, unrelated)


if __name__ == "__main__":
    main(sys.argv[1:])
