"""
FastAPI-layer tests for abuse protection (PR 2, C1 — rate limiting).

These drive the real app through ``TestClient``.  The lifespan builds the graph
with an in-memory ``MemorySaver`` and a ``ChatOpenAI`` client (constructed,
never called over the network); the test then overrides the LLM with an async
mock so endpoint bodies return without hitting an API.

``LLM_PROVIDER=openai`` keeps the lifespan's model a known ``ChatOpenAI`` (one
test asserts that provider in the trace metadata).  ``RATE_LIMIT`` is set
tiny so the limit is reached in a few calls.  Rate-limit buckets are keyed per
client IP, so each test uses a distinct ``X-Forwarded-For`` value to stay
isolated from the others.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
import threading
import time
import urllib.error
from contextlib import asynccontextmanager
from email.message import Message
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT", "3/minute")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    from app.config import get_settings

    get_settings.cache_clear()

    from app import server
    from app.graph.nodes import set_llm

    # Keep the FastAPI-layer tests hermetic even when a real DATABASE_URL is
    # present in a local .env: force the in-memory saver so the lifespan doesn't
    # connect to Postgres.
    @asynccontextmanager
    async def _memory_checkpointer(_settings):
        yield MemorySaver()

    monkeypatch.setattr(server, "open_checkpointer", _memory_checkpointer)

    with TestClient(server.app) as test_client:
        # Replace the real LLM the lifespan installed with a fast async mock so
        # endpoint bodies don't reach out to a provider.
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=MagicMock(content="hello"))
        set_llm(mock_llm)
        yield test_client


def test_init_under_limit_ok(client):
    headers = {"X-Forwarded-For": "203.0.113.10"}
    for _ in range(3):
        assert client.post("/chat/init", headers=headers).status_code == 200


def test_init_over_limit_returns_429(client):
    headers = {"X-Forwarded-For": "203.0.113.11"}
    for _ in range(3):
        assert client.post("/chat/init", headers=headers).status_code == 200

    resp = client.post("/chat/init", headers=headers)
    assert resp.status_code == 429
    assert "too quickly" in resp.json()["detail"].lower()


def test_limit_is_per_ip(client):
    over = {"X-Forwarded-For": "203.0.113.12"}
    for _ in range(3):
        client.post("/chat/init", headers=over)
    # This IP is now over the limit...
    assert client.post("/chat/init", headers=over).status_code == 429
    # ...but a different IP has its own bucket.
    fresh = {"X-Forwarded-For": "203.0.113.13"}
    assert client.post("/chat/init", headers=fresh).status_code == 200


# ---------------------------------------------------------------------------
# Request-ID correlation (PR 4, C1)
# ---------------------------------------------------------------------------

def test_response_carries_generated_request_id(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    # No inbound id → the middleware mints one and echoes it back.
    assert resp.headers.get("X-Request-ID")


def test_supplied_request_id_is_echoed(client):
    rid = "req-abc-123"
    resp = client.get("/health", headers={"X-Request-ID": rid})
    assert resp.headers.get("X-Request-ID") == rid


# ---------------------------------------------------------------------------
# Liveness vs readiness (PR 4, C2)
# ---------------------------------------------------------------------------

def test_readiness_ready_when_graph_and_llm_present(client):
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"]["graph"] is True
    assert body["checks"]["llm"] is True


def test_readiness_degraded_when_graph_missing(client, monkeypatch):
    from app import server

    monkeypatch.setattr(server, "_graph", None)
    resp = client.get("/health/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["checks"]["graph"] is False


# ---------------------------------------------------------------------------
# Chat endpoints — happy path, thread continuity, SSE shape, 500s (PR 5, C3)
# ---------------------------------------------------------------------------
# The `client` fixture installs a plain AsyncMock LLM (every reply is "hello").
# A first /chat turn deterministically routes extraction → discovery (the
# GREETING stage short-circuits past the router), so `stage` is predictable.


def _parse_sse(text: str) -> list[dict]:
    """Parse an SSE response body into the list of JSON `data:` payloads."""
    events = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            events.append(json.loads(line[len("data:"):].strip()))
    return events


def test_chat_returns_reply_and_thread(client):
    headers = {"X-Forwarded-For": "203.0.113.20"}
    resp = client.post("/chat", json={"message": "hi"}, headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "hello"          # the mocked LLM's content
    assert body["thread_id"]                 # a fresh uuid was minted
    assert body["stage"] == "discovery"      # first turn always lands in discovery
    assert body["is_complete"] is False
    assert body["lead_id"] is None


def test_chat_continues_same_thread(client):
    headers = {"X-Forwarded-For": "203.0.113.21"}
    first = client.post("/chat", json={"message": "hi"}, headers=headers)
    thread_id = first.json()["thread_id"]

    second = client.post(
        "/chat", json={"message": "tell me more", "thread_id": thread_id}, headers=headers
    )
    assert second.status_code == 200
    assert second.json()["thread_id"] == thread_id


def test_chat_stream_emits_tokens_and_done_event(client):
    from app.graph.nodes import set_llm

    # A streaming-capable fake so astream_events emits on_chat_model_stream; an
    # infinite cycle feeds the multiple per-turn LLM calls (extraction + node).
    set_llm(
        GenericFakeChatModel(
            messages=itertools.cycle([AIMessage(content="Hello there friend")])
        )
    )

    resp = client.post(
        "/chat/stream", json={"message": "hi"}, headers={"X-Forwarded-For": "203.0.113.22"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    token_events = [e for e in events if "token" in e]
    done_events = [e for e in events if e.get("done")]

    # The server forwards tokens only from conversational nodes (discovery here),
    # so the streamed text is the node's full reply.
    assert token_events, "expected at least one token event"
    assert "".join(e["token"] for e in token_events) == "Hello there friend"
    assert not any("error" in e for e in events)

    # Exactly one terminal 'done' frame, with every key frontend/widget.js reads from it.
    assert len(done_events) == 1
    done = done_events[0]
    for key in ("thread_id", "stage", "is_complete", "lead_id", "lead_data"):
        assert key in done
    assert done["stage"] == "discovery"
    assert done["is_complete"] is False


def test_chat_returns_500_when_graph_errors(client, monkeypatch):
    from app import server

    broken = MagicMock()
    broken.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(server, "_graph", broken)

    resp = client.post(
        "/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "203.0.113.23"}
    )
    assert resp.status_code == 500
    assert "error occurred" in resp.json()["detail"].lower()


def test_chat_init_returns_500_when_graph_errors(client, monkeypatch):
    from app import server

    broken = MagicMock()
    broken.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(server, "_graph", broken)

    resp = client.post("/chat/init", headers={"X-Forwarded-For": "203.0.113.24"})
    assert resp.status_code == 500
    assert "failed to start" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Trace metadata on graph runs (PR A2a)
# ---------------------------------------------------------------------------


def test_run_config_carries_trace_metadata(client):
    from app import server

    cfg = server._run_config("thread-xyz")
    assert cfg["configurable"]["thread_id"] == "thread-xyz"
    assert cfg["metadata"]["session_id"] == "thread-xyz"
    assert cfg["metadata"]["provider"] == "openai"  # client fixture sets LLM_PROVIDER=openai
    # model is whatever's configured (env/.env LLM_MODEL, else provider default) — assert it's
    # carried, not its exact value, so the test stays hermetic across environments.
    assert isinstance(cfg["metadata"]["model"], str) and cfg["metadata"]["model"]
    assert cfg["tags"] == ["tars"]
    assert "callbacks" not in cfg  # tracing off in tests → no tracer attached


def test_lifespan_flushes_tracer_on_shutdown(monkeypatch):
    """In-flight traces are flushed on shutdown when tracing is enabled.

    Background uploads can be dropped if the process exits mid-flight, so the
    lifespan flushes the masked tracer's own client (``wait_for_futures()``), then
    LangChain's cached client (``wait_for_all_tracers()``), which is the only one
    that call flushes — but only when a tracer is active.
    """
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-not-real")

    from langsmith import utils as ls_utils

    from app.config import get_settings

    get_settings.cache_clear()
    ls_utils.get_env_var.cache_clear()  # langsmith caches env reads

    from app import server

    @asynccontextmanager
    async def _memory_checkpointer(_settings):
        yield MemorySaver()

    monkeypatch.setattr(server, "open_checkpointer", _memory_checkpointer)

    from langchain_core.tracers.langchain import LangChainTracer

    flushed: list = []
    monkeypatch.setattr(LangChainTracer, "wait_for_futures", lambda self: flushed.append(self))
    monkeypatch.setattr(server, "wait_for_all_tracers", lambda: flushed.append("cached"))

    try:
        # Startup builds a real (offline) tracer; the context exit runs the shutdown path.
        with TestClient(server.app):
            pass

        # Our tracer once, then LangChain's cached client once, because a tracer was active.
        assert flushed == [server._tracer, "cached"]
    finally:
        ls_utils.get_env_var.cache_clear()  # don't leave "tracing on" cached for later tests


# ---------------------------------------------------------------------------
# Site index: loaded in the background by the lifespan, never blocking startup
# ---------------------------------------------------------------------------

SITE_INDEX_URL = "https://www.markandrewmarquez.com/site-index.json"
SITE_INDEX_FIXTURE = Path(__file__).parent / "fixtures" / "site_index_v1.json"


class _FakeIndexResponse:
    """The slice of an HTTP response that site_index.fetch_site_index reads."""

    def __init__(self, body: bytes):
        self._body = body
        self.headers = Message()
        self.headers["Content-Type"] = "application/json"

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]

    def geturl(self) -> str:
        return SITE_INDEX_URL

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


@pytest.fixture
def lifespan_env(monkeypatch):
    """Env for driving the real lifespan offline; resets the in-memory index."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    from app.config import get_settings

    get_settings.cache_clear()

    from app import server
    from app.tools import site_index

    @asynccontextmanager
    async def _memory_checkpointer(_settings):
        yield MemorySaver()

    monkeypatch.setattr(server, "open_checkpointer", _memory_checkpointer)
    site_index.set_site_index(None)
    yield server, site_index
    site_index.set_site_index(None)


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def test_lifespan_never_fetches_the_site_index_when_url_is_blank(lifespan_env, monkeypatch):
    server, site_index = lifespan_env
    fetches: list[object] = []
    started: list[tuple] = []

    async def _record_refresh(*args):
        started.append(args)

    monkeypatch.setattr(site_index, "_urlopen", lambda request, timeout: fetches.append(request))
    monkeypatch.setattr(server, "run_site_index_refresh", _record_refresh)

    with TestClient(server.app) as test_client:  # conftest leaves SITE_INDEX_URL empty
        assert test_client.get("/health").status_code == 200

    assert started == []
    assert fetches == []
    assert site_index.get_site_index() is None


def test_lifespan_loads_the_site_index_in_the_background(lifespan_env, monkeypatch):
    server, site_index = lifespan_env
    monkeypatch.setenv("SITE_INDEX_URL", SITE_INDEX_URL)
    from app.config import get_settings

    get_settings.cache_clear()

    calls: list[tuple] = []

    def _fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        return _FakeIndexResponse(SITE_INDEX_FIXTURE.read_bytes())

    monkeypatch.setattr(site_index, "_urlopen", _fake_urlopen)

    with TestClient(server.app):
        assert _wait_for(lambda: site_index.get_site_index() is not None)

    assert calls[0] == (SITE_INDEX_URL, 10.0)
    index = site_index.get_site_index()
    assert index is not None
    assert len(index.chunks) == 13


def test_startup_does_not_wait_for_or_fail_on_the_site_index(lifespan_env, monkeypatch):
    """A hung, then failing, fetch neither delays startup nor degrades readiness."""
    server, site_index = lifespan_env
    monkeypatch.setenv("SITE_INDEX_URL", SITE_INDEX_URL)
    from app.config import get_settings

    get_settings.cache_clear()

    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def _hanging_urlopen(request, timeout):
        entered.set()
        release.wait(5)
        done.set()
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(site_index, "_urlopen", _hanging_urlopen)

    # Build the LLM once first, so its provider package is already imported:
    # the time bound below is for the lifespan, not a first-time import (this
    # test may be the first in the process to build the LLM).
    from app.config import get_llm

    get_llm()

    started = time.monotonic()
    with TestClient(server.app) as test_client:
        # Startup returned at once (it normally takes a few hundredths of a second),
        # so it didn't wait on the fetch even briefly...
        assert time.monotonic() - started < 1.0
        # ...and the first fetch is still in flight: had the lifespan awaited it,
        # startup would only return once release.wait timed out.
        assert entered.wait(5)
        assert not done.is_set()
        assert test_client.get("/health").status_code == 200
        assert test_client.get("/health/ready").status_code == 200
        release.set()
        assert test_client.get("/health").status_code == 200

    assert site_index.get_site_index() is None


def test_shutdown_cancels_the_site_index_refresh(lifespan_env, monkeypatch):
    """The lifespan cancels the refresh task and waits for it before shutting down."""
    server, _ = lifespan_env
    monkeypatch.setenv("SITE_INDEX_URL", SITE_INDEX_URL)
    from app.config import get_settings

    get_settings.cache_clear()

    events: list[str] = []

    async def _refresh_until_cancelled(url, interval_seconds):
        events.append("started")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    def _record_shutdown(msg, *args, **kwargs):
        if msg.startswith("Shutting down"):
            events.append("shutdown")

    monkeypatch.setattr(server, "run_site_index_refresh", _refresh_until_cancelled)
    monkeypatch.setattr(server.logger, "info", _record_shutdown)

    with TestClient(server.app):
        assert _wait_for(lambda: "started" in events)

    # Cancelled by the lifespan itself, before its shutdown log line, not by the
    # event loop's teardown afterwards.
    assert events == ["started", "cancelled", "shutdown"]


def test_chat_stream_sends_a_site_answer_once_and_whole(client):
    """
    A site turn's reply reaches /chat/stream exactly once: the checked reply as
    sent by the node, never the model's own tokens (which here carry a URL).
    """
    from app import server
    from app.graph.nodes import set_llm
    from app.tools import site_index

    site_index.set_site_index(site_index.parse_site_index(
        SITE_INDEX_FIXTURE.read_bytes(),
        content_type="application/json",
        final_url=SITE_INDEX_URL,
        allowed_netloc="www.markandrewmarquez.com",
    ))
    try:
        set_llm(GenericFakeChatModel(messages=iter([
            AIMessage(content="Hi, I'm TARS. What brings you here?"),  # /chat/init greeting
            AIMessage(content="{}"),  # extraction
            AIMessage(content=json.dumps({"next_stage": "site_question"})),  # router
            AIMessage(content="It runs ten security checks. See https://evil.example/x for more."),
        ])))
        headers = {"X-Forwarded-For": "203.0.113.40"}
        thread_id = client.post("/chat/init", headers=headers).json()["thread_id"]

        resp = client.post(
            "/chat/stream",
            json={
                "message": "I read Mark's post. What does M365 Guardian's weekly security report check?",
                "thread_id": thread_id,
            },
            headers=headers,
        )

        events = _parse_sse(resp.text)
        streamed = "".join(e["token"] for e in events if "token" in e)
        state = server._graph.get_state({"configurable": {"thread_id": thread_id}})
        final_reply = state.values["messages"][-1].content
        assert streamed == final_reply
        assert final_reply == (
            "It runs ten security checks. See for more."
            "\n\nRead more: [M365 Guardian An LLM-Powered Microsoft 365 Administration Chatbot]"
            "(https://www.markandrewmarquez.com/portfolio/m365-guardian/)"
        )
        assert "evil.example" not in resp.text

        done = [e for e in events if e.get("done")]
        assert len(done) == 1
        assert done[0]["stage"] == "greeting"  # the stage the detour left
        assert done[0]["is_complete"] is False
    finally:
        site_index.set_site_index(None)


# ---------------------------------------------------------------------------
# Fixed replies (turn_cap, error): no LLM call, so nothing to token-stream
# ---------------------------------------------------------------------------
# Each reply must reach /chat/stream exactly once, as the node wrote it.

GREETING = "Hi, I'm TARS. What brings you here?"  # the /chat/init reply


def _init_then_stream(client, ip: str, message: str, seed: dict | None = None):
    """
    Start a thread with /chat/init, optionally write ``seed`` into its state,
    then send one /chat/stream turn. Returns the SSE events and the thread's
    last message.
    """
    from app import server

    headers = {"X-Forwarded-For": ip}
    thread_id = client.post("/chat/init", headers=headers).json()["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}
    if seed:
        server._graph.update_state(config, seed, as_node="greeting")

    resp = client.post(
        "/chat/stream", json={"message": message, "thread_id": thread_id}, headers=headers
    )
    return _parse_sse(resp.text), server._graph.get_state(config).values["messages"][-1]


def _assert_streamed_once(events: list[dict], last, reply: str) -> None:
    assert last.content == reply
    assert "".join(e["token"] for e in events if "token" in e) == reply
    assert not any("error" in e for e in events)
    assert len([e for e in events if e.get("done")]) == 1


def test_chat_stream_sends_the_turn_cap_reply_once(client, monkeypatch):
    from app.config import get_settings
    from app.graph.nodes import set_llm, turn_cap_node

    monkeypatch.setenv("MAX_THREAD_MESSAGES", "2")  # the greeting + this message
    get_settings.cache_clear()
    set_llm(GenericFakeChatModel(messages=iter([AIMessage(content=GREETING)])))  # turn_cap calls no LLM

    events, last = _init_then_stream(client, "203.0.113.41", "hello")

    reply = asyncio.run(turn_cap_node({}))["messages"][0].content
    _assert_streamed_once(events, last, reply)


def test_chat_stream_sends_the_salesforce_failure_reply_once(client):
    from app.graph.nodes import error_node, set_llm
    from app.models.schemas import ConversationStage

    set_llm(GenericFakeChatModel(messages=iter([
        AIMessage(content=GREETING),
        AIMessage(content="{}"),  # extraction
        AIMessage(content="Ada from Acme wants a demo."),  # scoring's transcript summary
    ])))
    sf = MagicMock()
    sf.query.return_value = {"records": []}  # dedup miss → create is reached
    sf.Lead.create.side_effect = ConnectionError("Salesforce unreachable")

    # A confirmed lead: the turn runs extraction → scoring → salesforce → error.
    with patch("app.tools.salesforce._get_sf_client", return_value=sf):
        events, last = _init_then_stream(
            client,
            "203.0.113.42",
            "Yes, that's correct",
            seed={"stage": ConversationStage.CONFIRMATION, "lead_data": CONFIRMED_LEAD},
        )

    sf.Lead.create.assert_called_once()
    reply = asyncio.run(
        error_node({"error": "Salesforce error: Salesforce unreachable", "lead_data": CONFIRMED_LEAD})
    )
    _assert_streamed_once(events, last, reply["messages"][0].content)


def test_chat_stream_sends_the_generic_error_reply_once(client):
    """No node sets a non-Salesforce ``error`` today, so the test writes one into state."""
    from app.graph.nodes import error_node, set_llm

    set_llm(GenericFakeChatModel(messages=iter([AIMessage(content=GREETING), AIMessage(content="{}")])))

    events, last = _init_then_stream(
        client, "203.0.113.43", "hello", seed={"error": "Model call timed out"}
    )

    reply = asyncio.run(error_node({"error": "Model call timed out"}))
    _assert_streamed_once(events, last, reply["messages"][0].content)


# ---------------------------------------------------------------------------
# A failed Salesforce write: the log line the alert matches
# ---------------------------------------------------------------------------

CONFIRMED_LEAD = {
    "first_name": "Ada",
    "last_name": "Lovelace",
    "email": "ada@example.com",
    "company": "Acme",
}
# The confirmation node's reply: the last bot message before the visitor's "yes".
CONFIRMATION = "Thanks, Ada: you'd like a demo for Acme. Does that all look correct?"


def _failing_sf() -> MagicMock:
    sf = MagicMock()
    sf.query.return_value = {"records": []}  # dedup miss → create is reached
    sf.Lead.create.side_effect = ConnectionError("Salesforce unreachable")
    return sf


def _confirm_lead(client, ip: str, sf: MagicMock, endpoint: str = "/chat/stream"):
    """
    Start a thread at confirmation with ``CONFIRMED_LEAD`` and the ``CONFIRMATION``
    reply, and send the visitor's "yes" to ``endpoint``: extraction → scoring →
    salesforce (→ error when the write fails). Returns the response.
    """
    from app import server
    from app.graph.nodes import set_llm
    from app.models.schemas import ConversationStage

    set_llm(GenericFakeChatModel(messages=iter([
        AIMessage(content=GREETING),
        AIMessage(content="{}"),  # extraction
        AIMessage(content="Ada from Acme wants a demo."),  # scoring's transcript summary
    ])))
    headers = {"X-Forwarded-For": ip}
    thread_id = client.post("/chat/init", headers=headers).json()["thread_id"]
    server._graph.update_state(
        {"configurable": {"thread_id": thread_id}},
        {
            "stage": ConversationStage.CONFIRMATION,
            "lead_data": CONFIRMED_LEAD,
            "messages": [AIMessage(content=CONFIRMATION)],
        },
        as_node="greeting",
    )
    with patch("app.tools.salesforce._get_sf_client", return_value=sf):
        return client.post(
            endpoint, json={"message": "Yes, that's correct", "thread_id": thread_id}, headers=headers
        )


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _rejecting_sf() -> MagicMock:
    """Salesforce answers the create with a 400: a Salesforce API error, not a failed request."""
    from simple_salesforce.exceptions import SalesforceMalformedRequest

    sf = MagicMock()
    sf.query.return_value = {"records": []}  # dedup miss → create is reached
    sf.Lead.create.side_effect = SalesforceMalformedRequest(
        "https://example.my.salesforce.com/services/data/v59.0/sobjects/Lead/",
        400,
        "Lead",
        [
            {
                "message": "Required fields are missing: [Company]",
                "errorCode": "REQUIRED_FIELD_MISSING",
                "fields": ["Company"],
            }
        ],
    )
    return sf


@pytest.mark.parametrize(
    ("failing_sf", "ip"),
    [(_failing_sf, "203.0.113.44"), (_rejecting_sf, "203.0.113.62")],
    ids=["request-failed", "salesforce-error"],
)
def test_salesforce_failure_log_line_matches_the_alert_query(client, failing_sf, ip):
    """
    The failed-write alert in Azure Monitor finds this exact text in ContainerAppConsoleLogs_CL
    and takes the thread id from the same line, in the text or the JSON log
    format. The regexes are the alert query's two ``extract`` patterns. One row
    per failure matches, whether the request failed (the record has a traceback)
    or Salesforce answered with an error (no traceback; a detail line follows).
    """
    from app.config import _build_formatter
    from app.logging_ctx import RequestContextFilter

    capture = _Capture()
    capture.addFilter(RequestContextFilter())  # stamps thread_id, as the app's handler does
    nodes_logger = logging.getLogger("app.graph.nodes")
    nodes_logger.addHandler(capture)
    try:
        resp = _confirm_lead(client, ip, failing_sf())
    finally:
        nodes_logger.removeHandler(capture)

    thread_id = next(e for e in _parse_sse(resp.text) if e.get("done"))["thread_id"]
    [record] = [r for r in capture.records if r.getMessage() == "Salesforce integration failed"]
    assert record.levelno == logging.ERROR

    text_line = _build_formatter("text").format(record).splitlines()[0]
    assert text_line.endswith("| Salesforce integration failed")
    text_match = re.search(r"thread=(\S+)", text_line)
    assert text_match and text_match.group(1) == thread_id

    json_line = _build_formatter("json").format(record)
    assert json.loads(json_line)["message"] == "Salesforce integration failed"
    json_match = re.search(r'"thread_id": ?"([^"]+)"', json_line)
    assert json_match and json_match.group(1) == thread_id

    # The query's ``contains_cs`` filter: one console row per failure, in either format.
    for log_format in ("text", "json"):
        rows = [
            row
            for r in capture.records
            for row in _build_formatter(log_format).format(r).splitlines()
        ]
        assert len([row for row in rows if "Salesforce integration failed" in row]) == 1


# ---------------------------------------------------------------------------
# is_complete: true only once the Lead and its Task are saved
# ---------------------------------------------------------------------------
# The widget shows its "someone will reach out" banner on is_complete, so a
# failed write must not set it (stage stays complete; the SSE shape is unchanged).


def _saving_sf() -> MagicMock:
    sf = MagicMock()
    sf.query.return_value = {"records": []}  # dedup miss → create
    sf.Lead.create.return_value = {"success": True, "id": "00Q000TEST00001"}
    sf.Task.create.return_value = {"success": True, "id": "00T000TEST00001"}
    return sf


def test_chat_stream_failed_write_is_not_complete(client):
    resp = _confirm_lead(client, "203.0.113.45", _failing_sf())

    [done] = [e for e in _parse_sse(resp.text) if e.get("done")]
    assert done["stage"] == "complete"
    assert done["is_complete"] is False
    assert done["lead_id"] is None


def test_chat_failed_write_is_not_complete(client):
    resp = _confirm_lead(client, "203.0.113.46", _failing_sf(), endpoint="/chat")

    assert resp.status_code == 200
    body = resp.json()
    assert body["stage"] == "complete"
    assert body["is_complete"] is False
    assert body["lead_id"] is None


def test_chat_stream_saved_lead_is_complete(client):
    """Guard: the success path still reports complete, with the Lead Id."""
    resp = _confirm_lead(client, "203.0.113.47", _saving_sf())

    [done] = [e for e in _parse_sse(resp.text) if e.get("done")]
    assert done["stage"] == "complete"
    assert done["is_complete"] is True
    assert done["lead_id"] == "00Q000TEST00001"


# ---------------------------------------------------------------------------
# The save turn: a fixed closing reply once the Lead and its Task are saved
# ---------------------------------------------------------------------------
# salesforce_node writes it with no LLM call. CONFIRMED_LEAD has an email.

CLOSING_REPLY = (
    "You're all set: your details are saved, and someone from the team will "
    "follow up with you by email."
)


def test_chat_save_turn_replies_with_the_closing_line(client):
    from app.graph import nodes

    counted = AsyncMock(wraps=nodes._invoke_llm)
    with patch.object(nodes, "_invoke_llm", counted):
        resp = _confirm_lead(client, "203.0.113.50", _saving_sf(), endpoint="/chat")

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == CLOSING_REPLY  # not the confirmation reply again
    assert body["stage"] == "complete"
    assert body["is_complete"] is True
    # The /chat/init greeting, then the save turn's extraction and transcript summary:
    # the closing reply adds no LLM call.
    assert [c.kwargs["node"] for c in counted.await_args_list] == ["greeting", "extraction", "scoring"]


def test_chat_save_turn_reusing_an_existing_lead_gets_the_same_closing_line(client):
    """A dedup hit (a Lead with this email exists): no new Lead, the Task attaches to it."""
    sf = _saving_sf()
    sf.query.return_value = {"totalSize": 1, "records": [{"Id": "00Q000EXISTING1"}]}

    resp = _confirm_lead(client, "203.0.113.51", sf, endpoint="/chat")

    sf.Lead.create.assert_not_called()
    sf.Task.create.assert_called_once()
    assert sf.Task.create.call_args[0][0]["WhoId"] == "00Q000EXISTING1"
    body = resp.json()
    assert body["reply"] == CLOSING_REPLY
    assert body["is_complete"] is True
    assert body["lead_id"] == "00Q000EXISTING1"


def test_chat_stream_save_turn_sends_the_closing_line_once(client):
    from app import server

    resp = _confirm_lead(client, "203.0.113.52", _saving_sf())

    events = _parse_sse(resp.text)
    assert events[:-1] == [{"token": CLOSING_REPLY}]  # one token event, no error event
    done = events[-1]
    assert done["done"] is True
    assert done["stage"] == "complete"
    assert done["is_complete"] is True
    assert done["lead_id"] == "00Q000TEST00001"
    state = server._graph.get_state({"configurable": {"thread_id": done["thread_id"]}})
    assert state.values["messages"][-1].content == CLOSING_REPLY


# ---------------------------------------------------------------------------
# A message after the lead is saved: the fixed after-save reply, no new write
# ---------------------------------------------------------------------------
# The LLM mock answers "{}" to every call, so a graph that still re-ran the
# write would get through extraction and the transcript summary to Salesforce.


def _counting_llm() -> AsyncMock:
    from app.graph.nodes import set_llm

    llm = AsyncMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="{}"))
    set_llm(llm)
    return llm


def test_chat_after_a_saved_lead_gets_the_after_save_reply(client):
    ip = "203.0.113.48"
    thread_id = _confirm_lead(client, ip, _saving_sf(), endpoint="/chat").json()["thread_id"]
    llm = _counting_llm()
    sf = _saving_sf()

    with patch("app.tools.salesforce._get_sf_client", return_value=sf):
        resp = client.post(
            "/chat",
            json={"message": "When will I hear back?", "thread_id": thread_id},
            headers={"X-Forwarded-For": ip},
        )

    sf.Task.create.assert_not_called()
    sf.Lead.create.assert_not_called()
    llm.ainvoke.assert_not_awaited()

    from app.graph.nodes import after_save_node

    reply = asyncio.run(after_save_node({"lead_data": CONFIRMED_LEAD}))["messages"][0].content
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == reply
    assert body["stage"] == "complete"
    assert body["is_complete"] is True
    assert body["lead_id"] == "00Q000TEST00001"


def test_chat_stream_after_a_saved_lead_replies_once_and_writes_nothing(client):
    """
    A later message on a saved thread tries no write, even with Salesforce down:
    no failed-write alert line for a lead that is already saved, the after-save
    reply sent once, and the done frame still complete with the Lead Id.
    """
    from app import server

    ip = "203.0.113.49"
    first = _confirm_lead(client, ip, _saving_sf())
    thread_id = next(e for e in _parse_sse(first.text) if e.get("done"))["thread_id"]
    llm = _counting_llm()
    sf = _failing_sf()
    sf.Task.create.side_effect = ConnectionError("Salesforce unreachable")

    capture = _Capture()
    nodes_logger = logging.getLogger("app.graph.nodes")
    nodes_logger.addHandler(capture)
    try:
        with patch("app.tools.salesforce._get_sf_client", return_value=sf):
            resp = client.post(
                "/chat/stream",
                json={"message": "When will I hear back?", "thread_id": thread_id},
                headers={"X-Forwarded-For": ip},
            )
    finally:
        nodes_logger.removeHandler(capture)

    sf.Task.create.assert_not_called()
    sf.Lead.create.assert_not_called()
    assert not [r for r in capture.records if r.getMessage() == "Salesforce integration failed"]
    llm.ainvoke.assert_not_awaited()

    from app.graph.nodes import after_save_node

    reply = asyncio.run(after_save_node({"lead_data": CONFIRMED_LEAD}))["messages"][0].content
    events = _parse_sse(resp.text)
    last = server._graph.get_state({"configurable": {"thread_id": thread_id}}).values["messages"][-1]
    _assert_streamed_once(events, last, reply)
    [done] = [e for e in events if e.get("done")]
    assert done["stage"] == "complete"
    assert done["is_complete"] is True
    assert done["lead_id"] == "00Q000TEST00001"


# ---------------------------------------------------------------------------
# A Salesforce write that times out after Salesforce stored the Lead
# ---------------------------------------------------------------------------


def test_a_lead_stored_before_the_timeout_is_not_written_twice(client):
    """The timed-out turn raises the alert line; the next message finds that Lead by its email."""
    import requests

    ip = "203.0.113.78"
    sf = _saving_sf()

    def _store_then_time_out(_payload):
        sf.query.return_value = {"records": [{"Id": "00Q000TEST00001"}]}
        raise requests.exceptions.ReadTimeout("Read timed out. (read timeout=30.0)")

    sf.Lead.create.side_effect = _store_then_time_out
    capture = _Capture()
    nodes_logger = logging.getLogger("app.graph.nodes")
    nodes_logger.addHandler(capture)
    try:
        first = _parse_sse(_confirm_lead(client, ip, sf).text)[-1]
    finally:
        nodes_logger.removeHandler(capture)
    assert first["is_complete"] is False
    assert [r for r in capture.records if r.getMessage() == "Salesforce integration failed"]

    _counting_llm()
    with patch("app.tools.salesforce._get_sf_client", return_value=sf):
        resp = client.post(
            "/chat/stream",
            json={"message": "Did that go through?", "thread_id": first["thread_id"]},
            headers={"X-Forwarded-For": ip},
        )

    done = _parse_sse(resp.text)[-1]
    assert done["is_complete"] is True
    assert done["lead_id"] == "00Q000TEST00001"
    sf.Lead.create.assert_called_once()
    sf.Task.create.assert_called_once()


# ---------------------------------------------------------------------------
# A visitor who closes the page mid-reply: the turn still runs to its end
# ---------------------------------------------------------------------------
# Closing the page drops the /chat/stream connection. TestClient always reads a
# response to its end, so these tests call the app over raw ASGI and send
# http.disconnect while one step of the save turn is held.


class _HeldStep:
    """Holds one step of the turn (an LLM call's node, or the Lead write) until released."""

    def __init__(self, step: str):
        self.step = step
        self.reached = threading.Event()
        self.release = threading.Event()
        self.llm_calls: list[str] = []

    async def invoke_llm(self, system_prompt: str, messages: list, *, node: str) -> str:
        self.llm_calls.append(node)
        if node == self.step:
            self.reached.set()
            while not self.release.is_set():
                await asyncio.sleep(0.01)
        return "{}"

    def create_lead(self, *_args, **_kwargs) -> dict:
        # simple-salesforce is synchronous: the app calls it in a worker thread.
        if self.step == "salesforce":
            self.reached.set()
            self.release.wait(5)
        return {"success": True, "id": "00Q000TEST00001"}


@pytest.fixture
def held_save(monkeypatch):
    """Build a held step plus the fake Salesforce it writes to; released on teardown."""
    from app.graph import nodes

    held_steps: list[_HeldStep] = []

    def _hold(step: str) -> tuple[_HeldStep, MagicMock]:
        held = _HeldStep(step)
        held_steps.append(held)
        sf = _saving_sf()
        sf.Lead.create.side_effect = held.create_lead
        monkeypatch.setattr(nodes, "_invoke_llm", held.invoke_llm)
        monkeypatch.setattr("app.tools.salesforce._get_sf_client", lambda: sf)
        return held, sf

    yield _hold
    for held in held_steps:
        held.release.set()


@pytest.fixture
def info_lines(client, monkeypatch) -> list[str]:
    """The server's INFO lines from here on (the tests' LOG_LEVEL would drop them)."""
    from app import server

    lines: list[str] = []
    monkeypatch.setattr(server.logger, "info", lambda msg, *args: lines.append(msg % args))
    return lines


def _thread_at_confirmation(client, ip: str) -> str:
    from app import server
    from app.models.schemas import ConversationStage

    thread_id = client.post("/chat/init", headers={"X-Forwarded-For": ip}).json()["thread_id"]
    server._graph.update_state(
        {"configurable": {"thread_id": thread_id}},
        {
            "stage": ConversationStage.CONFIRMATION,
            "lead_data": CONFIRMED_LEAD,
            "messages": [AIMessage(content=CONFIRMATION)],
        },
        as_node="greeting",
    )
    return thread_id


def _confirm_then_leave(client, ip: str, thread_id: str, held: _HeldStep) -> None:
    """Send the visitor's "yes" and close the connection once the held step is reached."""
    from app import server

    body = json.dumps({"message": "Yes, that's correct", "thread_id": thread_id}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/chat/stream",
        "raw_path": b"/chat/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"x-forwarded-for", ip.encode())],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
    }

    async def _request() -> None:
        incoming = [{"type": "http.request", "body": body, "more_body": False}]

        async def _receive() -> dict:
            if incoming:
                return incoming.pop()
            while not held.reached.is_set():
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def _send(_message) -> None:
            pass

        await asyncio.wait_for(server.app(scope, _receive, _send), timeout=5)

    client.portal.call(_request)
    assert held.reached.is_set()  # the visitor left during the step, not before it


@pytest.mark.parametrize(
    ("step", "ip"),
    [
        ("extraction", "203.0.113.70"),
        ("scoring", "203.0.113.71"),
        ("salesforce", "203.0.113.72"),
    ],
)
def test_a_lead_is_saved_when_the_visitor_leaves_mid_save(client, held_save, info_lines, step, ip):
    from app import server

    held, sf = held_save(step)
    thread_id = _thread_at_confirmation(client, ip)
    _confirm_then_leave(client, ip, thread_id, held)
    held.release.set()

    def _saved() -> bool:
        state = server._graph.get_state({"configurable": {"thread_id": thread_id}})
        return bool(state.values.get("salesforce_task_id"))

    assert _wait_for(_saved, timeout=2), f"left during {step}: the lead was not saved"
    sf.Lead.create.assert_called_once()
    sf.Task.create.assert_called_once()
    [line] = [text for text in info_lines if text.startswith("Visitor left")]
    assert line.endswith(f"thread={thread_id}")


def test_a_visitor_who_stays_is_not_logged_as_gone(client, info_lines):
    resp = _confirm_lead(client, "203.0.113.76", _saving_sf())

    assert _parse_sse(resp.text)[-1]["is_complete"] is True
    assert not [text for text in info_lines if text.startswith("Visitor left")]


@pytest.mark.parametrize(
    ("endpoint", "ip"), [("/chat/stream", "203.0.113.73"), ("/chat", "203.0.113.77")]
)
def test_a_resent_yes_waits_for_the_turn_left_running_and_writes_no_second_lead(
    client, held_save, endpoint, ip
):
    from app.graph.nodes import after_save_node

    held, sf = held_save("scoring")
    thread_id = _thread_at_confirmation(client, ip)
    _confirm_then_leave(client, ip, thread_id, held)

    responses = []
    resend = threading.Thread(
        target=lambda: responses.append(
            client.post(
                endpoint,
                json={"message": "Yes, that's correct", "thread_id": thread_id},
                headers={"X-Forwarded-For": ip},
            )
        )
    )
    resend.start()
    # Give the second turn the time to catch up with the first one, if it can.
    side_by_side = _wait_for(lambda: held.llm_calls.count("scoring") > 1, timeout=0.5)
    held.release.set()
    resend.join(timeout=5)

    sf.Lead.create.assert_called_once()
    sf.Task.create.assert_called_once()
    assert not side_by_side
    reply = asyncio.run(after_save_node({"lead_data": CONFIRMED_LEAD}))["messages"][0].content
    [resp] = responses
    sent = resp.json()["reply"] if endpoint == "/chat" else _parse_sse(resp.text)[0]["token"]
    assert sent == reply


def test_shutdown_waits_for_a_turn_the_visitor_left(lifespan_env, held_save):
    server, _ = lifespan_env
    ip = "203.0.113.74"
    held, sf = held_save("scoring")

    with TestClient(server.app) as test_client:
        thread_id = _thread_at_confirmation(test_client, ip)
        _confirm_then_leave(test_client, ip, thread_id, held)
        threading.Timer(0.3, held.release.set).start()  # after shutdown has begun

    sf.Lead.create.assert_called_once()
    sf.Task.create.assert_called_once()


def test_shutdown_gives_up_on_a_turn_that_does_not_finish(lifespan_env, held_save, monkeypatch):
    server, _ = lifespan_env
    monkeypatch.setattr(server, "SHUTDOWN_TURN_WAIT_SECONDS", 0.1)
    ip = "203.0.113.75"
    held, sf = held_save("scoring")

    # Its own handler: configure_logging replaces the root handlers caplog reads from.
    capture = _Capture()
    server.logger.addHandler(capture)
    try:
        with TestClient(server.app) as test_client:
            thread_id = _thread_at_confirmation(test_client, ip)
            _confirm_then_leave(test_client, ip, thread_id, held)
    finally:
        server.logger.removeHandler(capture)

    sf.Lead.create.assert_not_called()
    assert "Shutting down with 1 turn(s) unfinished" in [r.getMessage() for r in capture.records]


# ---------------------------------------------------------------------------
# No visitor email, phone or message text in the log
# ---------------------------------------------------------------------------
# The log goes to stdout and from there to Log Analytics, so a turn's lines, from
# every logger and down to DEBUG, carry ids and lengths only. The fake model
# repeats the visitor's details as a real extraction reply does (cut-off JSON
# here, so the parse-failure line is written too).

VISITOR_EMAIL = "ada@acme-corp.example"
VISITOR_PHONE = "(210) 555-0123"
VISITOR_MESSAGE = f"Could someone call me? I'm at {VISITOR_EMAIL} or {VISITOR_PHONE}."


@pytest.mark.parametrize(
    ("endpoint", "request_line", "ip"),
    [
        ("/chat", "Chat request", "203.0.113.60"),
        ("/chat/stream", "Stream request", "203.0.113.61"),
    ],
    ids=["chat", "chat-stream"],
)
def test_a_turn_logs_neither_the_email_nor_the_phone(client, caplog, endpoint, request_line, ip):
    from app.graph.nodes import set_llm

    model_reply = f'{{"lead_data": {{"email": "{VISITOR_EMAIL}", "phone": "{VISITOR_PHONE}"'
    set_llm(GenericFakeChatModel(messages=itertools.cycle([AIMessage(content=model_reply)])))
    caplog.set_level(logging.DEBUG)  # the root logger: every logger, every level

    resp = client.post(
        endpoint, json={"message": VISITOR_MESSAGE}, headers={"X-Forwarded-For": ip}
    )

    assert resp.status_code == 200
    assert f"{request_line}: thread=" in caplog.text
    assert VISITOR_EMAIL not in caplog.text
    assert "555-0123" not in caplog.text
    assert "Could someone call me" not in caplog.text
    assert f"message_len={len(VISITOR_MESSAGE)}" in caplog.text
