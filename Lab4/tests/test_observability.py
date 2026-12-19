"""Tests for tracing, feedback and the Langfuse connection settings.

The offline tests run the real Langfuse SDK and capture its HTTP requests. The
``live`` tests use the self-hosted server and are skipped if it is not running.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import replace

import httpx
import pytest
from conftest import FakeLLM, decide, grounded
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.config import Settings, load_settings, validate_langfuse_host
from app.graph import NO_INFORMATION, build_graph, create_default_graph
from app.observability import (
    FeedbackError,
    Observability,
    is_valid_trace_id,
    new_trace_id,
    pseudonymous_user_id,
)
from app.ui import make_rate, make_respond, run_turn
from scripts.init_env import fill_template

CHUNK = {"section": "Parking", "content": "Parking\nParking is free.", "score": 0.9}
SETTINGS = Settings(
    langfuse_public_key="pk-lf-test",
    langfuse_secret_key="sk-lf-test",
    router_version="v1",
    router_model="test-model",
    user_id_salt="salt",
)


class FakeServer:
    """In-memory Langfuse server that records what the SDK sends."""

    def __init__(self):
        self.events = []
        self.scores = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/ingestion"):
            self.events += body["batch"]
            results = [{"id": event["id"], "status": 201} for event in body["batch"]]
            return httpx.Response(207, json={"successes": results, "errors": []})
        if request.url.path.endswith("/scores"):
            self.scores.append(body)
            return httpx.Response(200, json={"id": body["id"]})
        return httpx.Response(404, json={})

    def bodies(self, kind: str) -> list[dict]:
        """Return the payloads of all events of one type."""
        return [event["body"] for event in self.events if event["type"] == kind]


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def observability(server):
    return Observability(SETTINGS, server.transport)


@pytest.fixture
def offline():
    """Observability whose server cannot be reached."""

    def refuse(request):
        raise httpx.ConnectError("connection refused")

    settings = replace(SETTINGS, langfuse_max_retries=1)
    return Observability(settings, httpx.MockTransport(refuse))


def rag_graph(*answers):
    """Graph with scripted models that always takes the RAG route."""
    answers = answers or (grounded("It is free.", "Parking is free."),)
    router = FakeLLM(*[decide("rag")] * len(answers))
    return build_graph(FakeLLM(*answers), router, lambda q: [CHUNK])


def chat(graph, observability, query="Is parking free?", session=None):
    """Send one message through the UI handler; return the last update."""
    return list(make_respond(graph, observability)(query, [], None, session))[-1]


# --- Trace ids -------------------------------------------------------------


def test_trace_ids_are_unique_uuids():
    ids = {new_trace_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(str(uuid.UUID(value, version=4)) == value for value in ids)


@pytest.mark.parametrize(
    "value", [None, "", "  ", "abc", 42, uuid.uuid4().hex, "{" + str(uuid.uuid4())]
)
def test_malformed_trace_ids_are_detected(value):
    assert not is_valid_trace_id(value)


def test_turn_is_traced_under_the_id_shown_in_the_ui(server, observability):
    update = chat(rag_graph(), observability)
    observability.flush()
    trace_id = update["trace_id"]
    assert is_valid_trace_id(trace_id)
    assert {trace["id"] for trace in server.bodies("trace-create")} == {trace_id}
    assert {span["traceId"] for span in server.bodies("span-create")} == {trace_id}
    assert any(trace_id in message["content"] for message in update["chatbot"])


# --- Trace content ---------------------------------------------------------


def test_graph_nodes_are_nested_spans(server, observability):
    chat(rag_graph(), observability)
    observability.flush()
    spans = {span["name"]: span for span in server.bodies("span-create")}
    root = spans["LangGraph"]["id"]
    assert spans["routing_node"]["parentObservationId"] == root
    assert spans["rag_agent_node"]["parentObservationId"] == root
    agent = spans["rag_agent_node"]["id"]
    assert spans["policy_retriever"]["parentObservationId"] == agent
    assert "general_agent_node" not in spans


def test_trace_has_session_user_and_route(server, observability):
    session = str(uuid.uuid4())
    chat(rag_graph(), observability, session=session)
    observability.flush()
    start, *_, end = server.bodies("trace-create")
    assert start["sessionId"] == session
    assert start["userId"] == pseudonymous_user_id("unknown", "salt")
    assert start["tags"] == ["v1-router-test-model"]
    assert end["tags"] == ["v1-router-test-model", "route:rag"]
    assert end["metadata"]["route_taken"] == "rag"
    assert end["output"] == "It is free."


def test_evidence_score_tells_answers_from_refusals(server, observability):
    chat(rag_graph(), observability)
    update = chat(rag_graph(grounded("Parking costs $5.")), observability)
    observability.flush()
    assert update["chatbot"][-1]["content"] == NO_INFORMATION
    assert [score["value"] for score in server.bodies("score-create")] == [1, 0]


def test_user_id_is_stable_and_hides_the_identity():
    first = pseudonymous_user_id("an@example.com", "salt")
    assert first == pseudonymous_user_id("an@example.com", "salt")
    assert first != pseudonymous_user_id("an@example.com", "other salt")
    assert "an@" not in first


def test_failed_turn_is_traced_as_error(server, observability, monkeypatch):
    monkeypatch.setattr("app.ui.gr.Warning", lambda *args, **kwargs: None)
    chat(rag_graph(RuntimeError("model crashed")), observability)
    observability.flush()
    end = server.bodies("trace-create")[-1]
    assert "error" in end["tags"]
    assert "model crashed" in end["output"]
    levels = {span.get("level") for span in server.bodies("span-update")}
    assert "ERROR" in levels


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        # Custom flat price: cached tokens must not become free.
        (0.15, {"input": 451, "output": 53, "total": 504}),
        # Built-in price: Langfuse has its own rate for cached tokens.
        (None, {"input": 24, "input_cache_read": 427, "output": 53, "total": 504}),
    ],
)
def test_cached_prompt_tokens_are_counted(server, price, expected):
    settings = replace(SETTINGS, model_input_price=price, model_output_price=price)
    observability = Observability(settings, server.transport)
    usage = {
        "input_tokens": 451,
        "output_tokens": 53,
        "total_tokens": 504,
        "input_token_details": {"cache_read": 427},
    }
    reply = AIMessage("hi", usage_metadata=usage)
    turn = observability.start_turn("q", user="u", session_id="s", thread_id="t")
    llm = GenericFakeChatModel(messages=iter([reply]))
    llm.invoke("q", config={"callbacks": turn.callbacks})
    observability.flush()
    (generation,) = server.bodies("generation-update")
    assert generation["usageDetails"] == expected
    assert reply.usage_metadata == usage, "the caller's message must stay intact"


# --- Feedback --------------------------------------------------------------


@pytest.mark.parametrize("trace_id", [None, "", "not-a-uuid"])
def test_feedback_without_a_valid_trace_is_rejected(
    server, observability, monkeypatch, trace_id
):
    shown = []
    monkeypatch.setattr("app.ui.gr.Warning", shown.append)
    with pytest.raises(FeedbackError):
        observability.record_feedback(trace_id, helpful=True)
    make_rate(observability, helpful=True)(trace_id)
    assert shown == ["There is no answer to rate yet."]
    assert server.scores == []


def test_feedback_buttons_store_one_and_zero(server, observability):
    trace_id = new_trace_id()
    *_, up_status = make_rate(observability, helpful=True)(trace_id)
    *_, down_status = make_rate(observability, helpful=False)(trace_id)
    assert [score["value"] for score in server.scores] == [1.0, 0.0]
    assert {score["traceId"] for score in server.scores} == {trace_id}
    assert {score["name"] for score in server.scores} == {"helpfulness"}
    assert len({score["id"] for score in server.scores}) == 1, "must replace"
    assert "1.0" in up_status
    assert "0.0" in down_status


# --- Connection ------------------------------------------------------------


def test_chat_works_while_langfuse_is_down(offline):
    update = chat(rag_graph(), offline)
    assert update["chatbot"][-1]["content"] == "It is free."
    with pytest.raises(FeedbackError, match="could not be saved"):
        offline.record_feedback(update["trace_id"], helpful=True)
    assert offline.connect() is False


def test_chat_works_without_langfuse_keys():
    observability = Observability(Settings())
    assert not observability.enabled
    update = chat(rag_graph(), observability)
    assert update["chatbot"][-1]["content"] == "It is free."
    assert update["feedback"]["visible"] is False
    with pytest.raises(FeedbackError, match="not configured"):
        observability.record_feedback(update["trace_id"], helpful=True)


@pytest.mark.parametrize(
    "host",
    [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://192.168.1.20:3000",
        "http://[::1]:3000",
        "http://langfuse:3000",
        "https://langfuse.corp.internal",
    ],
)
def test_internal_hosts_are_accepted(host):
    assert validate_langfuse_host(host + "/") == host


@pytest.mark.parametrize(
    "host",
    [
        "https://cloud.langfuse.com",
        "https://us.cloud.langfuse.com",
        "http://8.8.8.8:3000",
        "http://localhost.example.com",
        "http://localhost@example.com",
        "localhost:3000",
        "ftp://localhost",
        "http://localhost:99999",
        "http://",
    ],
)
def test_public_and_malformed_hosts_are_rejected(host):
    with pytest.raises(ValueError, match="LANGFUSE_HOST"):
        validate_langfuse_host(host)


def test_host_check_is_applied_to_the_environment(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example.com")
    with pytest.raises(ValueError, match="public host"):
        load_settings()
    monkeypatch.setenv("LANGFUSE_ALLOWED_HOSTS", "other.test, langfuse.example.com")
    assert load_settings().langfuse_host == "https://langfuse.example.com"


def test_connection_limits_are_applied(monkeypatch):
    monkeypatch.setenv("LANGFUSE_MAX_CONNECTIONS", "3")
    monkeypatch.setenv("LANGFUSE_TIMEOUT", "7")
    settings = load_settings()
    client = Observability(
        replace(settings, langfuse_public_key="pk", langfuse_secret_key="sk")
    ).http_client
    assert client.timeout == httpx.Timeout(7)
    assert client._transport._pool._max_connections == 3


@pytest.mark.parametrize(
    "name", ["LANGFUSE_MAX_CONNECTIONS", "LANGFUSE_TIMEOUT", "LANGFUSE_MAX_RETRIES"]
)
@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_invalid_connection_limits_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        load_settings()


def test_generated_secrets_are_complete_and_distinct():
    template = "A=pk-lf-<generated>\nB=sk-lf-<generated>\nC=<generated>\nD=<generated>"
    values = [line.split("=")[1] for line in fill_template(template).splitlines()]
    assert "<generated>" not in "".join(values)
    assert values[0].startswith("pk-lf-")
    assert values[1].startswith("sk-lf-")
    assert values[0][6:] != values[1][6:]
    assert values[2] != values[3]


# --- Self-hosted server ----------------------------------------------------


@pytest.fixture(scope="module")
def langfuse():
    """Connection to the running Langfuse server from docker-compose.yml.

    Langfuse 2 cannot delete traces, so the test traces stay in the project. Their
    router tag starts with ``test`` so that they can be filtered out.
    """
    observability = Observability(replace(load_settings(), router_version="test"))
    if not observability.connect():
        pytest.skip("The self-hosted Langfuse server is not reachable")
    return observability


@pytest.mark.live
def test_live_trace_has_nested_generations_cost_and_feedback(
    langfuse, live_settings, tmp_path
):
    """One real turn arrives completely on the self-hosted server."""
    graph = create_default_graph(replace(live_settings, chroma_dir=tmp_path))
    query = "What is the meal allowance per day?"
    turn = langfuse.start_turn(query, user="pytest", session_id="pytest", thread_id="t")
    turn.finish(run_turn(graph, query, [], "t", turn.callbacks))
    langfuse.flush()
    langfuse.record_feedback(turn.trace_id, helpful=False)
    langfuse.record_feedback(turn.trace_id, helpful=True)

    api = langfuse.client.client
    for _ in range(20):  # The server processes events asynchronously.
        trace = api.trace.get(turn.trace_id)
        if trace.total_cost and len(trace.scores) == 2:
            break
        time.sleep(0.5)

    assert {"route:rag", f"test-router-{live_settings.router_model}"} <= set(trace.tags)
    assert trace.metadata["route_taken"] == "rag"
    assert trace.session_id == "pytest"
    scores = {score.name: score.value for score in trace.scores}
    assert scores == {"helpfulness": 1.0, "policy_evidence_found": 1.0}

    by_id = {item.id: item for item in trace.observations}
    ancestors = []
    for generation in trace.observations:
        if generation.type != "GENERATION":
            continue
        assert generation.usage.input > 0
        assert generation.usage.output > 0
        assert generation.calculated_total_cost > 0
        names, item = set(), generation
        while item := by_id.get(item.parent_observation_id):
            names.add(item.name)
        ancestors.append(names)
    assert len(ancestors) == 2
    assert any("routing_node" in names for names in ancestors)
    assert any("rag_agent_node" in names for names in ancestors)
