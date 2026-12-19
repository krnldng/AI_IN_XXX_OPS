"""Tests for the Gradio event handler."""

from __future__ import annotations

import httpx
import openai
import pytest
from conftest import FakeLLM, decide, grounded

from app.config import Settings
from app.graph import build_graph
from app.observability import Observability
from app.ui import create_ui, make_respond

CHUNK = {"section": "Parking", "content": "Parking\nParking is free.", "score": 0.9}


def make_chat(graph):
    """Return a function that sends one message and returns all UI updates.

    The component values are carried over from call to call, as in the browser.
    """
    respond = make_respond(graph, Observability(Settings()))
    ui = {"chatbot": [], "thread_id": None, "session_id": None}

    def send(query):
        steps = []
        for update in respond(query, ui["chatbot"], ui["thread_id"], ui["session_id"]):
            ui.update(update)
            steps.append(update)
        return steps

    send.ui = ui
    return send


@pytest.fixture
def warnings(monkeypatch):
    """Collect the notifications that would be shown in the browser."""
    shown = []
    monkeypatch.setattr(
        "app.ui.gr.Warning", lambda message, **kwargs: shown.append(message)
    )
    return shown


def offline_error():
    """Error raised by the client when the model server is down."""
    return openai.APIConnectionError(request=httpx.Request("POST", "http://llm"))


def titles(history):
    """Return the metadata titles in a chat history."""
    return [m["metadata"]["title"] for m in history if m.get("metadata")]


@pytest.mark.parametrize(
    ("route", "label"),
    [("general", "[Routed via General Agent]"), ("rag", "[Routed via RAG Agent]")],
)
def test_every_turn_shows_its_route(route, label):
    reply = grounded("answer", "Parking is free.") if route == "rag" else "answer"
    graph = build_graph(FakeLLM(reply), FakeLLM(decide(route)), lambda q: [CHUNK])
    pending, final = make_chat(graph)("question")
    assert pending["chatbot"][-1]["metadata"]["status"] == "pending"
    history = final["chatbot"]
    assert label in titles(history)[0]
    assert history[0]["content"] == "question"
    assert history[-1]["content"] == "answer"
    assert ("> Parking is free." in history[1]["content"]) == (route == "rag")


def test_empty_message_is_rejected_without_calling_the_graph(warnings):
    graph = build_graph(FakeLLM(), FakeLLM(), lambda q: [])
    assert make_chat(graph)("   ") == []
    assert warnings == ["Please enter a message first."]


@pytest.mark.parametrize("failing", ["router", "agent"])
def test_failed_turn_is_reported_and_can_be_retried(warnings, failing):
    router_replies = [decide("general")] * 3
    chat_replies = ["first answer", "recovered"]
    if failing == "router":
        router_replies[1] = offline_error()
    else:
        chat_replies.insert(1, offline_error())
    llm = FakeLLM(*chat_replies)
    chat = make_chat(build_graph(llm, FakeLLM(*router_replies), lambda q: []))
    first = chat("first")[-1]

    failed = chat("second")[-1]
    assert "Cannot reach the language model server" in warnings[0]
    assert failed["chatbot"] == first["chatbot"]
    assert failed["textbox"]["value"] == "second"
    assert failed["textbox"]["interactive"] is True

    final = chat("second")[-1]
    assert final["chatbot"][-1]["content"] == "recovered"
    sent = [message.content for message in llm.calls[-1][1:]]
    assert sent == ["first", "first answer", "second"], "failed turn left traces"


def test_cleared_chat_starts_a_new_conversation():
    llm = FakeLLM("Hello An", "I do not know")
    graph = build_graph(llm, FakeLLM(*[decide("general")] * 2), lambda q: [])
    chat = make_chat(graph)
    chat("I am An")
    session_id = chat.ui["session_id"]
    chat.ui["chatbot"] = []
    chat("Who am I?")
    assert chat.ui["session_id"] == session_id, "the tab session must not change"
    assert [message.content for message in llm.calls[1][1:]] == ["Who am I?"]


def test_conversation_is_restored_when_the_server_lost_its_memory():
    first = build_graph(FakeLLM("Hello An"), FakeLLM(decide("general")), lambda q: [])
    before = make_chat(first)
    before("I am An")

    llm = FakeLLM("You are An")
    restarted = build_graph(llm, FakeLLM(decide("general")), lambda q: [])
    after = make_chat(restarted)
    after.ui.update(before.ui)
    after("Who am I?")
    sent = [message.content for message in llm.calls[0][1:]]
    assert sent == ["I am An", "Hello An", "Who am I?"]


def test_ui_can_be_built():
    graph = build_graph(FakeLLM(), FakeLLM(), lambda q: [])
    assert create_ui(graph, Observability(Settings())).title
