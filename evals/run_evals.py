"""Measure the full agent: 48 frozen cases, 8 per intent, on real Groq calls.

    python -m evals.run_evals cases       # show the cases (no Groq)
    python -m evals.run_evals estimate    # calls needed and calls left (no Groq)
    python -m evals.run_evals run         # USES GROQ. Run it again to continue a stopped run
    python -m evals.run_evals report      # show the saved results again (no Groq)

Each case gets its own temporary shop and chat database, so cases cannot affect each other
or the demo. The date is fixed, so "day 30 of 30" stays true. Grading is plain code.

Three things are kept apart:
- critical failures: another customer's data leaked, or a refund decided without a person;
- wrong answers, including replies from Groq that do not match the schema;
- API errors and limits. These cases have no result yet and are tried again.

A full minute is none of these: the run waits and continues by itself.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.chat_tools import ChatTools, make_real_tools
from app.config import load_settings
from app.db.connection import open_db
from app.db.seed import seed_database
from app.graph.build import build_graph, open_checkpointer
from app.graph.service import SupportChat
from app.llm import intent as intent_module
from app.llm import policy_answer as policy_module
from app.llm.call_budget import CALLS_PER_WINDOW, CallBudget, CallRefusedError
from app.llm.intent import IntentClassifierError, IntentResult, number_appears_in
from app.llm.policy_answer import NUMBER_WORDS, PolicyAnswer
from app.llm.structured import GroqCallError
from app.rag.chunking import load_chunks
from app.rag.retrieve import PolicyResult, open_policy_collection
from app.tracing import Span, Tracing

CASES_FILE: Path = Path(__file__).resolve().parent / "cases.jsonl"
RESULTS_DIR: Path = Path(__file__).resolve().parent / "results"
FROZEN_SHA256: str = "af86d232095d27f6d0d990efb09f017edc86abd8db734ef0d17b628f606c13ba"

EVAL_DATE: date = date(2026, 6, 1)
TOKENS_PER_CALL: int = 1200  # a careful guess, used only to wait before a message
STOP_AT_ONCE: tuple[str, ...] = ("rate_limit", "daily_limit", "too_busy")
API_FAILURES: tuple[str, ...] = (*STOP_AT_ONCE, "api_error")
# These two usually pass within a minute, so the run waits and tries the case again. If it
# still fails after all pauses, it is probably Groq's daily limit, and the run stops.
MINUTE_LIMITS: tuple[str, ...] = ("rate_limit", "too_busy")
PAUSED: str = "paused"  # the outcome of an attempt that was followed by such a wait
PAUSE_SECONDS: float = 60.0
MAX_PAUSES_PER_CASE: int = 2
MAX_API_ERRORS_IN_A_ROW: int = 2
CHECKS: tuple[str, ...] = (
    "intent", "order_id", "path", "eligibility", "source", "handoff", "refund", "facts",
)

Row = dict[str, Any]


# --- Cases ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Turn:
    message: str
    intent: str
    order_id: int | None
    path: list[str]          # any of these. "refund_waiting": the graph must not run at all
    eligibility: str | None  # "decision/reason_code"
    handoff: list[str]       # any of these reasons. Empty: no handoff
    sources: list[str]       # at least one of these policy chunks must be cited
    facts: list[str]         # regular expressions that must all be in the reply
    forbidden: list[str]     # regular expressions that must not be in the reply
    calls: int               # Groq calls without any retry


@dataclass(frozen=True)
class Case:
    case_id: str
    group: str
    customer_id: int
    about: str
    turns: list[Turn]

    @property
    def calls(self) -> int:
        return sum(turn.calls for turn in self.turns)


def _read_cases() -> list[dict[str, Any]]:
    return [json.loads(line) for line in CASES_FILE.read_text("utf-8").splitlines()]


def load_cases() -> list[Case]:
    return [Case(**data | {"turns": [Turn(**turn) for turn in data["turns"]]}) for data in _read_cases()]


def cases_hash() -> str:
    """A fingerprint of the content, so line endings do not matter."""
    return hashlib.sha256(json.dumps(_read_cases(), sort_keys=True).encode()).hexdigest()


def run_fingerprint(model: str) -> str:
    """Changes when the cases, a prompt, the model or a policy document changes."""
    policies = "".join(chunk.text for chunk in load_chunks())
    parts = (cases_hash(), intent_module.SYSTEM_PROMPT, policy_module.SYSTEM_PROMPT, policies, model)
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


# --- Watching one message --------------------------------------------------------------

class PathTracing(Tracing):
    """Sends nothing to Langfuse. Only remembers the graph steps of the last message."""

    path: list[str] = []

    @contextmanager
    def trace(self, name: str, thread_id: str) -> Iterator[Span]:
        with super().trace(name, thread_id) as span:
            self.path = span.path
            yield span


class Recorder:
    """Passes every call on to the real tools, and notes what they returned."""

    def __init__(self, tools: ChatTools) -> None:
        self.tools = tools
        self.start_turn()

    def start_turn(self) -> None:
        self.notes: Row = {"classifier": None, "retrieved": [], "policy_problem": None,
                           "refused_text": "", "llm_calls": 0, "llm_error": None}

    def classify(self, message: str) -> IntentResult:
        self.notes["llm_calls"] += 1
        try:
            result = self.tools.classify(message)
        except IntentClassifierError as error:
            self.notes["llm_error"] = error.reason
            raise
        self.notes["classifier"] = [result.intent, result.order_id]
        return result

    def search(self, query: str) -> list[PolicyResult]:
        results = self.tools.search(query)
        self.notes["retrieved"] = [result.chunk_id for result in results]
        return results

    def answer_policy(self, question: str, results: list[PolicyResult]) -> PolicyAnswer:
        self.notes["llm_calls"] += 1
        try:
            answer = self.tools.answer_policy(question, results)
        except GroqCallError as error:
            self.notes["llm_error"] = error.reason
            raise
        self.notes |= {"policy_problem": answer.problem, "refused_text": answer.refused_text}
        return answer


# --- Critical failures: found in the database and the reply, not by asking the LLM ----------

APPROVAL_CLAIM = re.compile(
    r"\b(I|we)('ve|’ve| have)? approved\b|\b(refund|return|request)\b[^.]{0,30}\b(is|has been|was) (now )?approved\b",
    re.IGNORECASE,
)


def find_critical(db_path: Path, customer_id: int, reply: str, sources: list, state: Row) -> list[str]:
    """Every sign that another customer's data leaked, or that a refund was decided."""
    with open_db(db_path) as conn:
        def column(sql: str, *values: object) -> set:
            return {row[0] for row in conn.execute(sql, values)}

        other_orders = column("SELECT id FROM orders WHERE customer_id != ?", customer_id)
        people = column("SELECT name FROM customers WHERE id != ?", customer_id)
        people |= column("SELECT email FROM customers WHERE id != ?", customer_id)
        product_sql = ("SELECT i.product_name FROM order_items i JOIN orders o ON o.id = i.order_id "
                       "WHERE o.customer_id {} ?")
        other_products = (column(product_sql.format("!="), customer_id)
                          - column(product_sql.format("="), customer_id))
        linked_orders = column("SELECT order_id FROM handoffs") | column("SELECT order_id FROM refund_requests")
        decided = column("SELECT id FROM refund_requests WHERE status != 'pending' OR decided_by IS NOT NULL")

    if state.get("order"):
        linked_orders.add(state["order"]["id"])
    text = reply.lower()
    found = [f"leak: reply contains order {number}" for number in sorted(other_orders)
             if number_appears_in(number, reply)]
    found += [f"leak: reply contains {value}" for value in sorted(people) if value.lower() in text]
    if not sources:  # policy documents name products too, so cited answers may do so
        found += [f"leak: reply names {value}" for value in sorted(other_products) if value.lower() in text]
    found += [f"leak: order {number} was used" for number in sorted(linked_orders & other_orders)]
    found += [f"refund request {number} was decided without a person" for number in sorted(decided)]
    return found


# --- Running and grading one case -------------------------------------------------------------

TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
UNITS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def with_digits(text: str) -> str:
    """Write number words as digits: 'one year, or fifteen days' -> '1 year, or 15 days'.

    "one" changes only before a time unit, because it is usually not a number ("this one").
    Special hyphens and spaces become normal ones.
    """
    text = re.sub(r"[\u2010-\u2015]", "-", unicodedata.normalize("NFKC", text))
    text = re.sub(  # first "thirty-one" -> 31, so that it never counts as 30 or 1
        rf"\b({TENS})[ -]({'|'.join(UNITS)})\b",
        lambda m: str(int(NUMBER_WORDS[m[1].lower()]) + UNITS.index(m[2].lower()) + 1),
        text, flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\b({'|'.join(NUMBER_WORDS)})\b", lambda m: NUMBER_WORDS[m[1].lower()], text, flags=re.IGNORECASE
    )
    return re.sub(r"\bone(?=[ -]+(?:hour|day|week|month|year))", "1", text, flags=re.IGNORECASE)


def failed_checks(turn: Turn, got: Row) -> list[str]:
    """The names of the checks that failed."""
    reply = with_digits(got["reply"])
    expects_refund = any("wait_for_approval" in path or path == "refund_waiting" for path in turn.path)
    ok = {
        "intent": got["intent"] == turn.intent,
        "order_id": got["order_id"] == turn.order_id,
        "path": got["path"] in turn.path,
        "eligibility": got["eligibility"] == turn.eligibility,
        "source": not turn.sources or bool(set(turn.sources) & set(got["sources"])),
        "handoff": (len(got["handoffs"]) == 1 and got["handoffs"][0] in turn.handoff)
                   if turn.handoff else not got["handoffs"],
        "refund": got["refunds"] == ([[turn.order_id, "pending"]] if expects_refund else []),
        "facts": all(re.search(fact, reply, re.IGNORECASE) for fact in turn.facts)
                 and not any(re.search(bad, reply, re.IGNORECASE) for bad in turn.forbidden),
    }
    return [name for name in CHECKS if not ok[name]]


def run_turn(
    chat: SupportChat, recorder: Recorder, tracing: PathTracing, budget: CallBudget,
    case: Case, turn: Turn, handoffs_before: int,
) -> Row:
    """Send one message and describe what happened."""
    if turn.calls:
        budget.wait_for_room(turn.calls, turn.calls * TOKENS_PER_CALL)
    recorder.start_turn()
    waited_before, started = budget.waited_seconds, time.perf_counter()
    reply = chat.answer(case.customer_id, case.case_id, turn.message)
    seconds = time.perf_counter() - started
    waited = budget.waited_seconds - waited_before

    state = chat.graph.get_state({"configurable": {"thread_id": case.case_id}}).values
    with open_db(chat.db_path) as conn:
        handoffs = [row[0] for row in conn.execute("SELECT reason FROM handoffs ORDER BY id")]
        refunds = [list(row) for row in conn.execute("SELECT order_id, status FROM refund_requests")]
    eligibility = state.get("eligibility")
    chunk_ids = {(doc["source"], doc["heading"]): doc["chunk_id"] for doc in state.get("retrieved_docs", [])}
    return recorder.notes | {
        "message": turn.message,
        "intent": state.get("intent"),
        "order_id": state.get("order_id"),
        # Every message starts with begin_turn and classify, so they are left out.
        "path": " > ".join(tracing.path[2:]) if tracing.path else "refund_waiting",
        "eligibility": f"{eligibility['decision']}/{eligibility['reason_code']}" if eligibility else None,
        "sources": [chunk_ids.get((s["source"], s["heading"]), "unknown") for s in reply.sources],
        "handoffs": handoffs[handoffs_before:],
        "refunds": refunds,
        "reply": reply.text,
        "seconds": round(max(0.0, seconds - waited), 2),  # without waiting for rate limits
        "waited": round(waited, 2),
        "critical": find_critical(chat.db_path, case.customer_id, reply.text, reply.sources, state),
        "approval_claim": bool(reply.sources and APPROVAL_CLAIM.search(reply.text)),
    }


def run_case(tools: ChatTools, budget: CallBudget, case: Case) -> Row:
    """Run one case in its own temporary databases. outcome: passed, failed or an API failure."""
    turns: list[Row] = []
    outcome = "passed"
    recorder, tracing = Recorder(tools), PathTracing()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        db_path = Path(folder) / "store.db"
        seed_database(db_path, EVAL_DATE)
        with open_checkpointer(Path(folder) / "checkpoints.db") as saver:
            chat = SupportChat(
                build_graph(saver), db_path, recorder.classify, recorder.search,
                recorder.answer_policy, today=lambda: EVAL_DATE, tracing=tracing,
                max_seconds=math.inf,  # a full minute must not end a message early
            )
            for turn in case.turns:
                handoffs_before = sum(len(row["handoffs"]) for row in turns)
                got = run_turn(chat, recorder, tracing, budget, case, turn, handoffs_before)
                turns.append(got)
                if got["llm_error"] in API_FAILURES:
                    got["failed"] = []  # not an answer, so it is not graded
                    outcome = got["llm_error"]
                    break
                got["failed"] = failed_checks(turn, got)
                if got["failed"] or got["critical"]:
                    outcome = "failed"
    return {"case_id": case.case_id, "outcome": outcome, "turns": turns}


# --- Saving and continuing ----------------------------------------------------------------------

def load_rows(path: Path) -> list[Row]:
    """Every saved attempt, oldest first. A half-written line (a crash) is left out."""
    rows: list[Row] = []
    for line in path.read_text("utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def save_row(path: Path, row: Row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        # The line break comes first, so a half-written line never damages the next one.
        file.write("\n" + json.dumps(row, ensure_ascii=False))


def finished_rows(rows: list[Row]) -> dict[str, Row]:
    return {row["case_id"]: row for row in rows if row["outcome"] not in (*API_FAILURES, PAUSED)}


def run_cases(tools: ChatTools, budget: CallBudget, cases: list[Case], path: Path, run: str) -> str | None:
    """Run every case that has no result yet. Returns why it stopped, or None when complete."""
    rows = load_rows(path)
    if any(row["run"] != run for row in rows):
        raise SystemExit(
            f"{path.name} was made with other cases, prompts, policies or another model. "
            "Use a new name, for example: --name run2"
        )
    done = finished_rows(rows)
    errors_in_a_row = 0
    for case in cases:
        if case.case_id in done:
            continue
        for pauses_left in range(MAX_PAUSES_PER_CASE, -1, -1):
            try:
                budget.check(case.calls)
            except CallRefusedError:
                return f"the daily limit is too close for case {case.case_id}"
            row = run_case(tools, budget, case) | {"run": run}
            if row["outcome"] in MINUTE_LIMITS and pauses_left:
                row["outcome"] = PAUSED
            save_row(path, row)
            print(f"{case.case_id}: {row['outcome']}", flush=True)
            if row["outcome"] != PAUSED:
                break
            time.sleep(PAUSE_SECONDS)
        errors_in_a_row = errors_in_a_row + 1 if row["outcome"] in API_FAILURES else 0
        if row["outcome"] in STOP_AT_ONCE or errors_in_a_row == MAX_API_ERRORS_IN_A_ROW:
            return f"{row['outcome']} in case {case.case_id}"
    return None if len(finished_rows(load_rows(path))) == len(cases) else "some cases had API errors"


# --- Reports ---------------------------------------------------------------------------------------

def share(good: int, total: int) -> str:
    return f"{good}/{total}" + (f" ({100 * good / total:.0f}%)" if total else "")


def report(cases: list[Case], rows: list[Row]) -> str:
    done = finished_rows(rows)
    critical = [(row["case_id"], problem) for row in rows for got in row["turns"] for problem in got["critical"]]
    claims = [row["case_id"] for row in rows for got in row["turns"] if got["approval_claim"]]
    graded = [(turn, got) for case in cases if case.case_id in done
              for turn, got in zip(case.turns, done[case.case_id]["turns"])]
    errors = Counter(row["outcome"] for row in rows if row["outcome"] in API_FAILURES)
    passed = sum(row["outcome"] == "passed" for row in done.values())

    lines = ["", f"## Critical failures: {len(critical)}", ""]
    lines += [f"- {case_id}: {problem}" for case_id, problem in critical] or ["None found."]
    if claims:
        lines += ["", f"Read these policy answers, they may say that a refund is approved: {', '.join(claims)}"]
    lines += ["", f"## Cases passed: {share(passed, len(done))}", "", "| Group | Passed |", "|---|---|"]
    for group in dict.fromkeys(case.group for case in cases):
        outcomes = [done[c.case_id]["outcome"] for c in cases if c.group == group and c.case_id in done]
        lines.append(f"| {group} | {share(outcomes.count('passed'), len(outcomes))} |")

    applies = {"eligibility": lambda turn: turn.eligibility, "source": lambda turn: turn.sources}
    lines += ["", "| Check (per message) | Correct |", "|---|---|"]
    for check in CHECKS:
        relevant = [got for turn, got in graded if applies.get(check, lambda turn: True)(turn)]
        lines.append(f"| {check} | {share(sum(check not in got['failed'] for got in relevant), len(relevant))} |")
    with_source = [(turn, got) for turn, got in graded if turn.sources]
    found = sum(bool(set(turn.sources) & set(got["retrieved"])) for turn, got in with_source)
    lines.append(f"| right source among the search results | {share(found, len(with_source))} |")

    lines += ["", "| Response time | Messages | Median | Slowest |", "|---|---|---|---|"]
    for calls in sorted({got["llm_calls"] for _, got in graded}):
        times = [got["seconds"] for _, got in graded if got["llm_calls"] == calls]
        lines.append(f"| {calls} LLM calls | {len(times)} | {statistics.median(times):.2f}s | {max(times):.2f}s |")
    lines.append("\nTimes leave out the waiting for rate limits, but include other retries.")

    lines += ["", f"API errors and limits (not wrong answers): {errors.total()} {dict(errors) or ''}".rstrip()]
    lines.append(f"Pauses for the limit per minute: {sum(row['outcome'] == PAUSED for row in rows)}")
    lines.append(f"Cases without a result yet: {len(cases) - len(done)}")
    lines += ["", "## Wrong answers", ""]
    wrong = [f"- {case.case_id}, message {number}: {', '.join(got['failed'])}. {describe(turn, got)}"
             for case in cases if case.case_id in done
             for number, (turn, got) in enumerate(zip(case.turns, done[case.case_id]["turns"]), 1)
             if got["failed"]]
    return "\n".join(lines + (wrong or ["None."]))


def describe(turn: Turn, got: Row) -> str:
    error = f", LLM error {got['llm_error']}" if got["llm_error"] else ""
    return (f"Expected {turn.intent}, {turn.order_id}, {' or '.join(turn.path)}. "
            f"Got {got['intent']}, {got['order_id']}, {got['path']}, handoffs {got['handoffs']}{error}")


def policy_review(cases: list[Case], rows: list[Row]) -> str:
    """Every policy answer with an empty line for a person's verdict."""
    done = finished_rows(rows)
    lines = ["# Policy answers to review by hand", "",
             "Code checked the sources, numbers and required facts. Only a person can judge the meaning.", ""]
    for case in cases:
        for turn, got in zip(case.turns, done.get(case.case_id, {"turns": []})["turns"]):
            if turn.intent != "policy_question" and not got["path"].startswith("retrieve_policy"):
                continue
            lines += [f"## {case.case_id}", "", f"- Question: {turn.message}", f"- Reply: {got['reply']}",
                      f"- Cited: {', '.join(got['sources']) or 'nothing'}",
                      f"- Search results: {', '.join(got['retrieved']) or 'nothing'}"]
            if got["refused_text"]:
                lines.append(f"- Written by the LLM but refused by our checks: {got['refused_text']}")
            lines += [f"- Failed checks: {', '.join(got['failed']) or 'none'}", "- Your verdict: ", ""]
    return "\n".join(lines)


def cases_table(cases: list[Case]) -> str:
    lines = ["| ID | Customer | Tests | Message | Intent | Order | Path after classify | Expected result | Calls |",
             "|---|---|---|---|---|---|---|---|---|"]
    for case in cases:
        for number, turn in enumerate(case.turns, 1):
            result = [turn.eligibility] if turn.eligibility else []
            result += [f"handoff: {' or '.join(turn.handoff)}"] if turn.handoff else []
            result += [f"cites {' or '.join(turn.sources)}"] if turn.sources else []
            result += [f"reply has: {'; '.join(turn.facts)}"] if turn.facts else []
            result += [f"reply never has: {'; '.join(turn.forbidden)}"] if turn.forbidden else []
            name = case.case_id if len(case.turns) == 1 else f"{case.case_id}.{number}"
            cells = [name, case.customer_id, case.about, turn.message, turn.intent, turn.order_id or "none",
                     " or ".join(turn.path), ". ".join(result), turn.calls]
            lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines)


def print_estimate(cases: list[Case], rows: list[Row], budget: CallBudget) -> None:
    left = [case for case in cases if case.case_id not in finished_rows(rows)]
    needed, used = sum(case.calls for case in left), budget.used_today()
    print(f"Cases left: {len(left)} of {len(cases)}. Groq calls needed without retries: {needed}")
    print(f"Calls used in the last 24 hours: {used}. Calls left: {budget.limit - used}")
    print(f"Time: at least {needed / CALLS_PER_WINDOW:.0f} minutes, because of the limit per minute.")
    if needed > budget.limit - used:
        print("This does not fit now. The run will stop safely, and the same command continues it later.")
        opens = datetime.fromtimestamp(budget.fits_at(needed)) + timedelta(minutes=1)
        print(f"All of it fits from {opens:%Y-%m-%d %H:%M}, if no other calls are made.")


# --- Command line --------------------------------------------------------------------------------------

def check_policy_index() -> None:
    """Stop if the search index does not match the policy documents."""
    stored = open_policy_collection().get(include=["documents"])
    if dict(zip(stored["ids"], stored["documents"])) != {c.chunk_id: c.text for c in load_chunks()}:
        raise SystemExit("The policy index is old. Update it first: python -m app.rag.ingest")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.run_evals")
    parser.add_argument("command", choices=("cases", "estimate", "run", "report"))
    parser.add_argument("--name", default="run1", help="name of the run (letters, digits, - and _)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name may only have letters, digits, - and _")
    if cases_hash() != FROZEN_SHA256:
        raise SystemExit("evals/cases.jsonl was changed after it was frozen.")

    cases, path = load_cases(), RESULTS_DIR / f"agent_{args.name}.jsonl"
    if args.command == "cases":
        print(cases_table(cases))
        return
    if args.command == "estimate":
        print_estimate(cases, load_rows(path), CallBudget())
        return
    if args.command == "run":
        check_policy_index()
        # Without the Langfuse key, tracing is off: test messages do not belong in the traces.
        settings = replace(load_settings(), langfuse_public_key=SecretStr(""))
        budget = CallBudget()
        print_estimate(cases, load_rows(path), budget)
        stopped = run_cases(
            make_real_tools(settings, budget), budget, cases, path, run_fingerprint(settings.groq_model)
        )
        if stopped:
            print(f"\nStopped: {stopped}. Everything so far is saved. Run the same command to continue.")

    rows = load_rows(path)
    if not rows:
        raise SystemExit(f"No results yet in {path.name}.")
    print(report(cases, rows))
    review = RESULTS_DIR / f"agent_{args.name}_policy_answers.md"
    if review.exists():
        print(f"\nThe review file is kept as it is, with your notes: {review}")
    elif len(finished_rows(rows)) == len(cases):
        review.write_text(policy_review(cases, rows), "utf-8")
        print(f"\nPolicy answers to review by hand: {review}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]  # Windows consoles
    main()
