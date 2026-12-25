"""Terminal commands for the demo. Run from the project root:

    python -m app.cli customers
    python -m app.cli chat --customer 1
    python -m app.cli chat --customer 1 --thread <id>    # continue a chat
    python -m app.cli refunds list
    python -m app.cli refunds approve 1 --by Dana
    python -m app.cli refunds reject 1 --by Dana

Only `chat` calls Groq. --customer stands in for a login, which version 1 does not have.
"""

import argparse
import logging
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.approvals import ApprovalError, decide_refund
from app.chat_tools import ChatTools, make_real_tools
from app.config import MissingSettingError, load_settings
from app.db.connection import DEFAULT_DB_PATH, open_db
from app.db.init_db import create_database
from app.graph.build import DEFAULT_CHECKPOINT_PATH, build_graph, open_checkpointer
from app.graph.replies import format_money, with_sources
from app.graph.service import SupportChat
from app.rag.retrieve import IndexNotBuiltError
from app.tools.refunds import RefundDecision, list_pending_refunds
from app.tools.threads import ThreadAccessError

Read = Callable[[str], str]


class CliError(RuntimeError):
    """A problem to show as one line, without a traceback."""


def tools_from_env() -> ChatTools:
    return make_real_tools(load_settings())


def show(text: str) -> None:
    """Print text without control characters, which could change what the terminal displays."""
    print("".join(char for char in text if char.isprintable() or char == "\n"))


def show_message(message: dict[str, Any]) -> None:
    name = "You" if message["role"] == "user" else "Agent"
    show(f"{name}: {with_sources(message['content'], message.get('sources', []))}")


# --- Commands -----------------------------------------------------------------------

def show_customers(db_path: Path) -> None:
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT c.id, c.name, COUNT(o.id) AS orders FROM customers c "
            "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY c.id"
        ).fetchall()
    for row in rows:
        show(f"{row['id']:>3}  {row['name']}  ({row['orders']} orders)")


def run_chat(chat: SupportChat, customer_id: int, thread_id: str, read: Read = input) -> None:
    """Read messages until /quit. Also shows a refund decision made in another terminal."""
    history = chat.history(customer_id, thread_id)  # refuses another customer's chat
    print(f"Chat {thread_id}. Type /quit to leave.")
    for message in history:
        show_message(message)
    seen = len(history)

    while True:
        try:
            text = read("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        for message in chat.history(customer_id, thread_id)[seen:]:
            show_message(message)
        if text.strip().lower() == "/quit":
            return
        show(f"Agent: {chat.send(customer_id, thread_id, text)}")
        seen = len(chat.history(customer_id, thread_id))


def start_chat(
    db_path: Path, checkpoint_path: Path, customer_id: int, thread_id: str | None,
    make_tools: Callable[[], ChatTools], read: Read,
) -> None:
    with open_db(db_path) as conn:
        if conn.execute("SELECT 1 FROM customers WHERE id = ?", (customer_id,)).fetchone() is None:
            raise CliError(f"Customer {customer_id} does not exist. See: python -m app.cli customers")
    tools = make_tools()
    with open_checkpointer(checkpoint_path) as saver:
        chat = SupportChat(
            build_graph(saver), db_path, tools.classify, tools.search, tools.answer_policy,
            tracing=tools.tracing,
        )
        try:
            run_chat(chat, customer_id, thread_id or uuid.uuid4().hex, read)
        finally:
            tools.tracing.close()


def show_refunds(db_path: Path) -> None:
    with open_db(db_path) as conn:
        requests = list_pending_refunds(conn)
    if not requests:
        print("No refunds are waiting.")
    for request in requests:
        reason = " ".join(request.reason.split())
        show(
            f"Refund {request.id}: order {request.order_id}, customer {request.customer_id}, "
            f"{format_money(request.amount_cents)}, asked {request.created_at}\n"
            f"  Customer wrote: {reason}"
        )


def decide(
    db_path: Path, checkpoint_path: Path, request_id: int, decision: RefundDecision, by: str
) -> None:
    with open_checkpointer(checkpoint_path) as saver:
        result = decide_refund(build_graph(saver), db_path, request_id, decision, by)
    request = result.request
    word = "is now" if result.newly_decided else "was already"
    show(f"Refund {request.id} {word} {request.status} by {request.decided_by} at {request.decided_at}.")
    if result.resumed:
        print("The customer's chat was updated.")
    print("No money was moved: this is a demo.")


# --- Command line ----------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="Support agent demo.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("customers", help="list the demo customers")
    chat = commands.add_parser("chat", help="chat as one demo customer (uses Groq)")
    chat.add_argument("--customer", type=int, required=True)
    chat.add_argument("--thread", help="continue an earlier chat")
    refunds = commands.add_parser("refunds", help="review refunds")
    actions = refunds.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="show refunds that are waiting")
    for name in ("approve", "reject"):
        action = actions.add_parser(name)
        action.add_argument("request_id", type=int)
        action.add_argument("--by", required=True, help="who decides")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    make_tools: Callable[[], ChatTools] = tools_from_env,
    read: Read = input,
) -> int:
    """Run one command. Returns 0, or 1 after printing a problem."""
    args = build_parser().parse_args(argv)
    try:
        if not db_path.exists():
            raise CliError("The shop database is missing. Create it with: python -m app.db.seed")
        create_database(db_path)  # adds tables that an older database does not have yet
        if args.command == "customers":
            show_customers(db_path)
        elif args.command == "chat":
            start_chat(db_path, checkpoint_path, args.customer, args.thread, make_tools, read)
        elif args.action == "list":
            show_refunds(db_path)
        else:
            decision: RefundDecision = "approved" if args.action == "approve" else "rejected"
            decide(db_path, checkpoint_path, args.request_id, decision, args.by)
    except (
        CliError, ApprovalError, ThreadAccessError, MissingSettingError, IndexNotBuiltError, ValueError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Technical errors go to a file, so a customer never sees them in the chat.
    logging.basicConfig(
        filename=DEFAULT_DB_PATH.parent / "agent.log",
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    sys.exit(main())
