"""Connect the nodes into a graph, and open the checkpoint database.

begin_turn -> classify -> one path per intent -> END
Any node that sets handoff_reason goes to create_handoff instead.
There are no loops, so one message can never cause endless calls (design rule 5).
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.db.connection import PROJECT_ROOT
from app.graph import nodes
from app.graph.state import AgentContext, AgentState
from app.tracing import traced_node

DEFAULT_CHECKPOINT_PATH: Path = PROJECT_ROOT / "data" / "checkpoints.db"

NODE_FOR_INTENT: dict[str, str] = {
    "order_status": "order_status",
    "policy_question": "retrieve_policy",
    "return_refund": "check_refund",
    "out_of_scope": "out_of_scope",
    "unclear": "ask_clarification",
}


def after_classify(state: AgentState) -> str:
    if state.get("handoff_reason"):
        return "create_handoff"
    if state.get("reply"):  # the call limit was reached, and the customer already knows
        return END
    # An intent without its own path goes to a person.
    return NODE_FOR_INTENT.get(state["intent"], "create_handoff")


def after_check_refund(state: AgentState) -> str:
    return "save_refund_request" if state.get("refund_ready") else handoff_or_end(state)


def after_save_refund(state: AgentState) -> str:
    return "wait_for_approval" if state.get("refund_request_id") else handoff_or_end(state)


def after_retrieve(state: AgentState) -> str:
    return "create_handoff" if state.get("handoff_reason") else "answer_policy"


def handoff_or_end(state: AgentState) -> str:
    return "create_handoff" if state.get("handoff_reason") else END


def build_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("begin_turn", traced_node("begin_turn", nodes.begin_turn))
    graph.add_node("classify", traced_node("classify", nodes.classify))
    graph.add_node("order_status", traced_node("order_status", nodes.order_status))
    graph.add_node("retrieve_policy", traced_node("retrieve_policy", nodes.retrieve_policy))
    graph.add_node("answer_policy", traced_node("answer_policy", nodes.answer_policy))
    graph.add_node("check_refund", traced_node("check_refund", nodes.check_refund))
    graph.add_node("save_refund_request", traced_node("save_refund_request", nodes.save_refund_request))
    graph.add_node("wait_for_approval", traced_node("wait_for_approval", nodes.wait_for_approval))
    graph.add_node("ask_clarification", traced_node("ask_clarification", nodes.ask_clarification))
    graph.add_node("out_of_scope", traced_node("out_of_scope", nodes.out_of_scope))
    graph.add_node("create_handoff", traced_node("create_handoff", nodes.create_handoff))

    graph.add_edge(START, "begin_turn")
    graph.add_edge("begin_turn", "classify")
    graph.add_conditional_edges(
        "classify", after_classify, [*NODE_FOR_INTENT.values(), "create_handoff", END]
    )
    graph.add_conditional_edges("order_status", handoff_or_end, ["create_handoff", END])
    graph.add_conditional_edges(
        "retrieve_policy", after_retrieve, ["answer_policy", "create_handoff"]
    )
    graph.add_conditional_edges("answer_policy", handoff_or_end, ["create_handoff", END])
    graph.add_conditional_edges(
        "check_refund", after_check_refund, ["save_refund_request", "create_handoff", END]
    )
    graph.add_conditional_edges(
        "save_refund_request", after_save_refund, ["wait_for_approval", "create_handoff", END]
    )
    graph.add_edge("wait_for_approval", END)
    graph.add_edge("ask_clarification", END)
    graph.add_edge("out_of_scope", END)
    graph.add_edge("create_handoff", END)
    return graph.compile(checkpointer=checkpointer)


@contextmanager
def open_checkpointer(path: Path = DEFAULT_CHECKPOINT_PATH) -> Iterator[SqliteSaver]:
    """Open the SQLite file that keeps every conversation, and close it afterwards."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # LangGraph may use the connection from a worker thread. SqliteSaver has its own lock.
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()
