"""The website's API: sessions, admin access, ownership, limits and errors. No network."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from itsdangerous import URLSafeTimedSerializer
from pydantic import SecretStr

from app.chat_tools import ChatTools
from app.config import MissingSettingError, Settings
from app.db.seed import seed_database
from app.graph import replies
from app.graph.service import MESSAGE_TOO_LONG
from app.llm.intent import IntentClassifierError, IntentResult
from app.llm.policy_answer import PolicyAnswer
from app.main import MAX_BODY_BYTES, create_app
from app.rag.retrieve import PolicyResult
from app.security import COOKIE_NAME, SESSION_SECONDS, SessionSigner
from tests.support import intent, rows

SECRET = "test-session-secret-" + "x" * 20
ADMIN = "test-admin-token-" + "y" * 20
SETTINGS = Settings(SecretStr("fake"), "m", SecretStr(SECRET), SecretStr(ADMIN))
AS_ADMIN = {"Authorization": f"Bearer {ADMIN}"}
SCRIPT = "<script>alert(1)</script><img src=x onerror=alert(1)>"
SOURCE = PolicyResult("returns#return-windows", "returns.md", "Return windows", "30 days", 0.1)
ANSWERS: dict[str, IntentResult | Exception] = {
    "Where is order 1042?": intent("order_status", 1042),
    "Where is order 1043?": intent("order_status", 1043),
    "Refund 1042": intent("return_refund", 1042),
    "How long can I return shoes?": intent("policy_question"),
    "A person please": intent("human_request"),
    "daily limit": IntentClassifierError("daily_limit", "secret detail"),
    SCRIPT: intent("out_of_scope"),
}


@dataclass
class Site:
    client: TestClient
    db_path: Path
    calls: list[str]
    before_answer: Callable[[], None] = lambda: None

    def sign_in(self, customer_id: int = 1) -> None:
        assert self.client.post("/session", json={"customer_id": customer_id}).status_code == 200

    def chat(self, message: str, thread_id: str | None = None):
        body = {"message": message} | ({"thread_id": thread_id} if thread_id else {})
        return self.client.post("/chat", json=body)

    def decide(self, thread_id: str, request_id: int = 1, decision: str = "approved", headers=AS_ADMIN):
        body = {"request_id": request_id, "decision": decision, "decided_by": "Dana"}
        return self.client.post(f"/approvals/{thread_id}", json=body, headers=headers)


@pytest.fixture
def site(tmp_path: Path) -> Iterator[Site]:
    db_path = tmp_path / "store.db"
    seed_database(db_path, date.today())  # the website uses the real date
    calls: list[str] = []

    def classify(message: str) -> IntentResult:
        calls.append(message)
        result.before_answer()
        answer = ANSWERS[message]
        if isinstance(answer, Exception):
            raise answer
        return answer

    tools = ChatTools(
        classify, lambda query: [SOURCE],
        lambda question, found: PolicyAnswer("Within 30 days of delivery.", (SOURCE,)),
    )
    app = create_app(SETTINGS, tools, db_path, tmp_path / "checkpoints.db")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        result = Site(client, db_path, calls)
        yield result


# --- Sessions -----------------------------------------------------------------------------

def test_cookie_is_signed_httponly_and_samesite(site: Site) -> None:
    header = site.client.post("/session", json={"customer_id": 1}).headers["set-cookie"].lower()
    assert "httponly" in header and "samesite=strict" in header
    assert SECRET not in header
    assert site.client.get("/session").json() == {"customer_id": 1}


def test_no_session_no_chat(site: Site) -> None:
    assert site.chat("Where is order 1042?").status_code == 401
    assert site.client.get("/chat/" + "a" * 32).status_code == 401
    assert site.calls == []


def forged(customer_id: object) -> str:
    return URLSafeTimedSerializer("another-secret", salt="customer-session").dumps(customer_id)


@pytest.mark.parametrize("cookie", [
    "1", "", "x.y.z", forged(2),
    SessionSigner(SECRET).sign(1)[:-1],
    forged(2).split(".")[0] + "." + SessionSigner(SECRET).sign(1).split(".", 1)[1],
    URLSafeTimedSerializer(SECRET, salt="something-else").dumps(1),
    SessionSigner(SECRET).sign("1"), SessionSigner(SECRET).sign(True),  # type: ignore[arg-type]
], ids=["plain", "empty", "junk", "wrong secret", "cut", "changed customer", "other salt", "text", "bool"])
def test_tampered_cookie_is_refused(site: Site, cookie: str) -> None:
    site.client.cookies.set(COOKIE_NAME, cookie, domain="127.0.0.1")
    assert site.client.get("/session").status_code == 401
    assert site.chat("Where is order 1042?").status_code == 401


def test_old_cookie_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    signer = SessionSigner(SECRET)
    cookie = signer.sign(1)
    assert signer.read(cookie) == 1
    later = time.time() + SESSION_SECONDS + 2
    monkeypatch.setattr("time.time", lambda: later)
    assert signer.read(cookie) is None


def test_customer_must_exist(site: Site) -> None:
    assert site.client.post("/session", json={"customer_id": 99}).status_code == 404


def test_customer_id_in_chat_is_refused(site: Site) -> None:
    site.sign_in(1)
    body = {"message": "Where is order 1043?", "customer_id": 2}
    assert site.client.post("/chat", json=body).status_code == 422
    assert "could not find" in site.chat("Where is order 1043?").json()["reply"]  # customer 2's order


@pytest.mark.parametrize("name", ["session_secret", "admin_token"])
def test_website_refuses_short_secrets(name: str) -> None:
    with pytest.raises(MissingSettingError, match=name.upper()):
        create_app(replace(SETTINGS, **{name: SecretStr("short")}), None)  # type: ignore[arg-type]


# --- Replies ----------------------------------------------------------------------------------

def test_statuses_and_sources(site: Site) -> None:
    site.sign_in()
    order = site.chat("Where is order 1042?").json()
    assert order["status"] == "answered" and "was delivered" in order["reply"]
    policy = site.chat("How long can I return shoes?", order["thread_id"]).json()
    assert policy["reply"] == "Within 30 days of delivery."
    assert policy["sources"] == [{"source": "returns.md", "heading": "Return windows"}]
    assert site.chat("A person please").json()["status"] == "needs_person"
    limit = site.chat("daily limit").json()
    assert (limit["status"], limit["reply"]) == ("try_later", replies.TRY_AGAIN_LATER)
    history = site.client.get(f"/chat/{order['thread_id']}").json()
    assert len(history["messages"]) == 4 and history["waiting"] is False
    assert history["messages"][-1]["sources"] == policy["sources"]


def test_script_text_is_only_json(site: Site) -> None:
    """The API returns the text unchanged as JSON. The pages insert it as text (test_pages.py)."""
    site.sign_in()
    sent = site.chat(SCRIPT)
    history = site.client.get(f"/chat/{sent.json()['thread_id']}")
    assert history.json()["messages"][0]["content"] == SCRIPT
    for response in (sent, history):
        assert response.headers["content-type"] == "application/json"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "script-src 'self'" in response.headers["content-security-policy"]


# --- Conversations ------------------------------------------------------------------------------

def test_another_customers_chat_looks_missing(site: Site) -> None:
    site.sign_in(1)
    thread_id = site.chat("Where is order 1042?").json()["thread_id"]
    site.sign_in(2)
    calls = len(site.calls)
    for other in (thread_id, "0" * 32, "not-a-thread"):
        read, write = site.client.get(f"/chat/{other}"), site.chat("Where is order 1042?", other)
        assert read.status_code == write.status_code == 404
        assert read.json() == write.json() == {"detail": "This conversation is not available."}
    assert len(site.calls) == calls


def test_two_requests_at_once_on_one_chat(site: Site) -> None:
    """The second request is refused at once. Another chat is not affected."""
    site.sign_in()
    thread_id = site.chat("Where is order 1042?").json()["thread_id"]
    started, may_finish = threading.Event(), threading.Event()

    def hold() -> None:
        started.set()
        assert may_finish.wait(10)

    site.before_answer = hold
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(site.chat, "Where is order 1042?", thread_id)
        assert started.wait(10)
        site.before_answer = lambda: None
        second = site.chat("Where is order 1042?", thread_id)
        other = site.chat("Where is order 1042?")
        may_finish.set()
        assert first.result().status_code == 200
    assert second.status_code == 409 and other.status_code == 200
    assert len(site.client.get(f"/chat/{thread_id}").json()["messages"]) == 4
    assert site.chat("Where is order 1042?", thread_id).status_code == 200  # free again


# --- Approvals ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("header", [
    None, "", ADMIN, "Bearer", "Bearer ", "Bearer wrong", f"Basic {ADMIN}", f"Bearer {ADMIN}x", "Bearer \u00e9",
])
def test_approvals_need_the_admin_token(site: Site, header: str | None) -> None:
    site.sign_in()  # a customer session is not enough
    thread_id = site.chat("Refund 1042").json()["thread_id"]
    headers = {} if header is None else {"Authorization": header.encode("latin-1")}
    assert site.client.get("/approvals", headers=headers).status_code == 401
    assert site.decide(thread_id, headers=headers).status_code == 401
    assert rows(site.db_path, "SELECT status FROM refund_requests") == [{"status": "pending"}]


def test_refund_from_chat_to_approval(site: Site) -> None:
    site.sign_in()
    sent = site.chat("Refund 1042").json()
    assert sent["status"] == "waiting_for_approval"
    thread_id = sent["thread_id"]
    assert site.chat("Where is order 1042?", thread_id).json()["status"] == "waiting_for_approval"
    assert site.client.get(f"/chat/{thread_id}").json()["waiting"] is True

    [request] = site.client.get("/approvals", headers=AS_ADMIN).json()
    assert (request["request_id"], request["thread_id"], request["order_id"]) == (1, thread_id, 1042)
    assert site.decide("0" * 32).status_code == 404  # right request, wrong chat
    assert site.decide(thread_id, request_id=2).status_code == 404

    done = site.decide(thread_id)
    assert done.json() == {"request_id": 1, "status": "approved", "decided_by": "Dana", "chat_updated": True}
    assert site.decide(thread_id).json()["chat_updated"] is False  # the same decision again is harmless
    assert site.decide(thread_id, decision="rejected").status_code == 409
    assert site.client.get("/approvals", headers=AS_ADMIN).json() == []
    history = site.client.get(f"/chat/{thread_id}").json()
    assert history["waiting"] is False
    assert "approved refund request 1" in history["messages"][-1]["content"]


def test_two_decisions_at_once_update_the_chat_once(site: Site) -> None:
    site.sign_in()
    thread_id = site.chat("Refund 1042").json()["thread_id"]
    with ThreadPoolExecutor(2) as pool:
        codes = {r.status_code for r in pool.map(lambda d: site.decide(thread_id, decision=d),
                                                 ["approved", "rejected"])}
    assert codes == {200, 409}
    messages = site.client.get(f"/chat/{thread_id}").json()["messages"]
    assert sum("refund request 1 for order 1042" in m["content"] and "Our support team" in m["content"]
               for m in messages) == 1


# --- Limits and errors -----------------------------------------------------------------------------------

@pytest.mark.parametrize(("body", "code"), [
    ({"message": "x" * 2001}, 422), ({"message": "   "}, 422), ({"message": 5}, 422), ({}, 422),
    ({"message": "\ud800"}, 422), ({"message": "x" * MAX_BODY_BYTES}, 413),
])
def test_bad_messages_never_reach_the_llm(site: Site, body: dict, code: int) -> None:
    site.sign_in()
    content = json.dumps(body)
    response = site.client.post("/chat", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == code
    assert site.calls == [] and set(response.json()) == {"detail"}
    if body.get("message") == "x" * 2001:
        assert response.json()["detail"] == MESSAGE_TOO_LONG


def test_body_without_a_length_is_refused(site: Site) -> None:
    site.sign_in()
    assert site.client.post("/chat", content=iter([b"{}"])).status_code == 411


def test_internal_errors_are_not_shown(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr("app.main.list_pending_refunds", broken)
    response = site.client.get("/approvals", headers=AS_ADMIN)
    assert response.status_code == 500 and "secret" not in response.text
    monkeypatch.setattr("app.main.open_db", broken)
    assert site.client.get("/health").status_code == 503


def test_health_does_not_use_the_llm(site: Site) -> None:
    assert site.client.get("/health").json() == {"status": "ok"}
    assert site.calls == []


def test_other_host_names_are_refused(site: Site) -> None:
    assert site.client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_server_listens_on_this_computer_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as website

    used: dict = {}
    monkeypatch.setattr(website, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(website, "make_real_tools", lambda settings: None)
    monkeypatch.setattr(website, "create_database", lambda path: None)
    monkeypatch.setattr(website, "DEFAULT_DB_PATH", Path(__file__))  # any file that exists
    monkeypatch.setattr(website.uvicorn, "run", lambda app, **options: used.update(options))
    assert website.main() == 0
    assert used["host"] == "127.0.0.1"
