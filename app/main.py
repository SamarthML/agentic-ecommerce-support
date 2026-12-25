"""The website: API and pages. Start it from the project root with:

    python -m app.main

It listens on 127.0.0.1 only, so other computers cannot reach it. Inside Docker it listens
on 0.0.0.0, and compose.yaml publishes the port on 127.0.0.1 only. The sign-in is a demo:
anyone who can open the page can choose any synthetic customer.
"""

import logging
import mimetypes
import re
import sys
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.approvals import ApprovalError, decide_refund
from app.chat_tools import ChatTools, make_real_tools
from app.config import MissingSettingError, Settings, check_server_settings, load_settings
from app.db.connection import DEFAULT_DB_PATH, PROJECT_ROOT, open_db
from app.db.init_db import create_database
from app.graph.build import DEFAULT_CHECKPOINT_PATH, build_graph, open_checkpointer
from app.graph.service import MESSAGE_TOO_LONG, SupportChat
from app.llm.intent import MAX_MESSAGE_CHARS
from app.rag.retrieve import IndexNotBuiltError
from app.security import COOKIE_NAME, SESSION_SECONDS, SessionSigner, is_admin
from app.tools.refunds import get_refund_request, list_pending_refunds
from app.tools.threads import thread_owner

logger = logging.getLogger(__name__)

PORT: int = 8000
STATIC_DIR: Path = PROJECT_ROOT / "app" / "static"
MAX_BODY_BYTES: int = 32_000  # 2,000 characters fit, even if each is written as \uXXXX\uXXXX
THREAD_ID = re.compile(r"[0-9a-f]{32}")

SECURITY_HEADERS: dict[str, str] = {
    # Only our own files may run or load, so injected script could not run even if a
    # page inserted text unsafely.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}

# Windows can have another type registered for .js, and browsers would refuse the file.
mimetypes.add_type("text/javascript", ".js")


# --- Request bodies. Unknown fields such as customer_id in /chat are rejected. -----------

class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class SignIn(Body):
    customer_id: int = Field(ge=1, le=1_000_000)


class ChatMessage(Body):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str | None = None  # None starts a new chat


class Decision(Body):
    request_id: int = Field(ge=1, le=1_000_000_000)
    decision: Literal["approved", "rejected"]
    decided_by: str = Field(min_length=1, max_length=60)


# --- One request at a time per conversation ----------------------------------------------

class BusyThreads:
    """Conversations that are being changed right now, in this process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy: set[str] = set()

    @contextmanager
    def use(self, thread_id: str) -> Iterator[None]:
        """Raise 409 instead of waiting, so a second request cannot block the server."""
        with self._lock:
            if thread_id in self._busy:
                raise HTTPException(409, "This chat is still busy. Please wait a moment and try again.")
            self._busy.add(thread_id)
        try:
            yield
        finally:
            with self._lock:
                self._busy.discard(thread_id)


# --- The app -----------------------------------------------------------------------------

def create_app(
    settings: Settings,
    tools: ChatTools,
    db_path: Path = DEFAULT_DB_PATH,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
) -> FastAPI:
    """Build the website. Tests pass fake tools and temporary databases."""
    check_server_settings(settings)
    signer = SessionSigner(settings.session_secret.get_secret_value())
    admin_token = settings.admin_token.get_secret_value()
    busy = BusyThreads()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with open_checkpointer(checkpoint_path) as saver:
            app.state.chat = SupportChat(
                build_graph(saver), db_path, tools.classify, tools.search, tools.answer_policy,
                tracing=tools.tracing,
            )
            yield
        await run_in_threadpool(tools.tracing.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    # Stops other websites from reaching this server through a domain that points to 127.0.0.1.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    # --- Protection and errors ---

    @app.middleware("http")
    async def protect(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Refuse large bodies before reading them, and add the security headers."""
        size = request.headers.get("content-length", "")
        if request.method == "POST" and not size.isdecimal():
            response: Response = JSONResponse({"detail": "Content-Length is required."}, 411)
        elif request.method == "POST" and int(size[:20]) > MAX_BODY_BYTES:
            response = JSONResponse({"detail": "The request is too large."}, 413)
        else:
            response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        too_long = any(e["type"] == "string_too_long" and "message" in e["loc"] for e in error.errors())
        return JSONResponse(
            {"detail": MESSAGE_TOO_LONG if too_long else "The request is not valid."}, 422
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        logger.error("Request failed: %s", type(error).__name__)
        return JSONResponse({"detail": "Something went wrong. Please try again later."}, 500)

    # --- Who is asking ---

    def current_customer(support_session: Annotated[str, Cookie(alias=COOKIE_NAME)] = "") -> int:
        customer_id = signer.read(support_session)
        if customer_id is None:
            raise HTTPException(401, "Please choose a customer first.")
        return customer_id

    def require_admin(authorization: Annotated[str, Header()] = "") -> None:
        if not is_admin(authorization, admin_token):
            raise HTTPException(401, "The admin token is missing or wrong.")

    Customer = Annotated[int, Depends(current_customer)]

    def require_own_thread(customer_id: int, thread_id: str) -> None:
        """404 for a missing chat and for another customer's chat, so IDs reveal nothing."""
        owner = None
        if THREAD_ID.fullmatch(thread_id):
            with open_db(db_path) as conn:
                owner = thread_owner(conn, thread_id)
        if owner != customer_id:
            raise HTTPException(404, "This conversation is not available.")

    # --- Demo sign-in ---

    @app.get("/customers")
    def customers() -> list[dict[str, Any]]:
        with open_db(db_path) as conn:
            rows = conn.execute("SELECT id, name FROM customers ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    @app.post("/session")
    def sign_in(body: SignIn, response: Response) -> dict[str, int]:
        with open_db(db_path) as conn:
            found = conn.execute("SELECT 1 FROM customers WHERE id = ?", (body.customer_id,)).fetchone()
        if found is None:
            raise HTTPException(404, "This customer does not exist.")
        # No "secure" flag: this demo runs on plain http on this computer.
        response.set_cookie(
            COOKIE_NAME, signer.sign(body.customer_id),
            max_age=SESSION_SECONDS, httponly=True, samesite="strict",
        )
        return {"customer_id": body.customer_id}

    @app.get("/session")
    def session(customer_id: Customer) -> dict[str, int]:
        return {"customer_id": customer_id}

    # --- Chat ---

    @app.post("/chat")
    def chat(body: ChatMessage, customer_id: Customer) -> dict[str, Any]:
        if body.thread_id is not None:
            require_own_thread(customer_id, body.thread_id)
        thread_id = body.thread_id or uuid.uuid4().hex
        with busy.use(thread_id):
            reply = app.state.chat.answer(customer_id, thread_id, body.message)
        return {
            "thread_id": thread_id, "reply": reply.text, "status": reply.status, "sources": reply.sources,
        }

    @app.get("/chat/{thread_id}")
    def chat_history(thread_id: str, customer_id: Customer) -> dict[str, Any]:
        require_own_thread(customer_id, thread_id)
        return {
            "messages": app.state.chat.history(customer_id, thread_id),
            "waiting": app.state.chat.is_waiting(thread_id),
        }

    # --- Approvals ---

    @app.get("/approvals", dependencies=[Depends(require_admin)])
    def approvals() -> list[dict[str, Any]]:
        with open_db(db_path) as conn:
            requests = list_pending_refunds(conn)
        return [
            {
                "request_id": r.id, "thread_id": r.thread_id, "order_id": r.order_id,
                "customer_id": r.customer_id, "amount_cents": r.amount_cents,
                "reason": r.reason, "created_at": r.created_at,
            }
            for r in requests
        ]

    @app.post("/approvals/{thread_id}", dependencies=[Depends(require_admin)])
    def decide(thread_id: str, body: Decision) -> dict[str, Any]:
        """request_id must match, so an old page cannot decide a newer request in the same chat."""
        with open_db(db_path) as conn:
            request = get_refund_request(conn, body.request_id)
        if request is None or request.thread_id != thread_id:
            raise HTTPException(404, "This refund request does not exist.")
        try:
            with busy.use(thread_id):
                result = decide_refund(
                    app.state.chat.graph, db_path, body.request_id, body.decision, body.decided_by,
                    tools.tracing,
                )
        except ApprovalError as error:  # its text is written for staff
            raise HTTPException(409, str(error)) from error
        return {
            "request_id": result.request.id, "status": result.request.status,
            "decided_by": result.request.decided_by, "chat_updated": result.resumed,
        }

    # --- Health and pages ---

    @app.get("/health")
    def health() -> JSONResponse:
        """Checks the database only. It never calls Groq."""
        try:
            with open_db(db_path) as conn:
                conn.execute("SELECT 1 FROM customers LIMIT 1").fetchone()
        except Exception as error:
            logger.error("Health check failed: %s", type(error).__name__)
            return JSONResponse({"status": "error"}, 503)
        return JSONResponse({"status": "ok"})

    @app.get("/")
    def chat_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "chat.html")

    @app.get("/admin")
    def approvals_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "approvals.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main() -> int:
    """Start the website. Returns 1 after printing one line if something is missing."""
    try:
        settings = load_settings()
        check_server_settings(settings)
        if not DEFAULT_DB_PATH.exists():
            raise MissingSettingError("The shop database is missing. Create it with: python -m app.db.seed")
        create_database(DEFAULT_DB_PATH)  # adds tables that an older database does not have yet
        app = create_app(settings, make_real_tools(settings))
    except (MissingSettingError, IndexNotBuiltError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Chat: http://127.0.0.1:{PORT}/   Approvals: http://127.0.0.1:{PORT}/admin")
    uvicorn.run(app, host=settings.host, port=PORT, log_level="warning")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        filename=DEFAULT_DB_PATH.parent / "agent.log",
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    sys.exit(main())
