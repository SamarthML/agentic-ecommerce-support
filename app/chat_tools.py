"""Connect the chat to Groq and the policy index. Used by the terminal and the website."""

from collections.abc import Callable
from dataclasses import dataclass, field

from app.config import Settings
from app.llm.call_budget import CallBudget
from app.llm.client import make_groq_client
from app.llm.intent import IntentResult, classify_intent
from app.llm.policy_answer import PolicyAnswer, answer_from_policies
from app.rag.retrieve import PolicyResult, open_policy_collection, search_policies
from app.tracing import Tracing, make_tracing


@dataclass(frozen=True)
class ChatTools:
    classify: Callable[[str], IntentResult]
    search: Callable[[str], list[PolicyResult]]
    answer_policy: Callable[[str, list[PolicyResult]], PolicyAnswer]
    tracing: Tracing = field(default_factory=Tracing)


def make_real_tools(settings: Settings, budget: CallBudget | None = None) -> ChatTools:
    """Every Groq call goes through the shared call counter."""
    client = make_groq_client(settings, (budget or CallBudget()).http_client())
    collection = open_policy_collection()
    return ChatTools(
        classify=lambda message: classify_intent(client, settings.groq_model, message),
        search=lambda query: search_policies(collection, query),
        answer_policy=lambda question, results: answer_from_policies(
            client, settings.groq_model, question, results
        ),
        tracing=make_tracing(settings),
    )
