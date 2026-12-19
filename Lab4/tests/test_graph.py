"""Tests for the compiled workflow and its agents."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import FakeLLM, decide, grounded
from langchain_core.messages import HumanMessage

from app.graph import (
    NO_INFORMATION,
    build_graph,
    create_default_graph,
    recent_messages,
)

CHUNK = {"section": "Parking", "content": "Parking\nParking is free.", "score": 0.9}


def ask(graph, text, thread="t1"):
    """Send one user message on a conversation thread."""
    config = {"configurable": {"thread_id": thread}}
    return graph.invoke({"messages": [HumanMessage(text)]}, config)


def executed_nodes(graph, text):
    """Return the node names executed for one message, in order."""
    config = {"configurable": {"thread_id": "trace"}}
    updates = graph.stream(
        {"messages": [HumanMessage(text)]}, config, stream_mode="updates"
    )
    return [name for update in updates for name in update]


def test_general_route_runs_only_the_general_agent():
    graph = build_graph(FakeLLM("Hi!"), FakeLLM(decide("general")), lambda q: [CHUNK])
    assert executed_nodes(graph, "hello") == ["routing_node", "general_agent_node"]


def test_rag_route_runs_only_the_rag_agent():
    graph = build_graph(
        FakeLLM(grounded("Free.")), FakeLLM(decide("rag")), lambda q: [CHUNK]
    )
    assert executed_nodes(graph, "parking?") == ["routing_node", "rag_agent_node"]


def test_rag_agent_prompt_contains_context_and_constraint():
    llm = FakeLLM(grounded("It is free.", "parking  is free."))
    graph = build_graph(llm, FakeLLM(decide("rag")), lambda q: [CHUNK])
    state = ask(graph, "Is parking free?")
    system, question = llm.calls[0]
    assert "ONLY using the provided retrieved context" in system.content
    assert "Parking is free." in system.content
    assert question.content == "Is parking free?"
    assert state["context"] == [CHUNK]
    assert state["response"] == state["messages"][-1].content == "It is free."


def test_rag_agent_uses_the_original_and_the_rewritten_question():
    """A distorted rewrite must not hide what the user really asked."""
    other = {"section": "Trains", "content": "Trains\nSecond class.", "score": 0.95}
    results = {"and parking?": [CHUNK], "rewritten question": [other, CHUNK]}
    llm = FakeLLM("Hello!", grounded("It is free.", "Parking is free."))
    router = FakeLLM(decide("general"), decide("rag"))
    graph = build_graph(llm, router, results.__getitem__)
    ask(graph, "hello")
    state = ask(graph, "and parking?")
    question = llm.calls[1][-1].content
    assert question.startswith("and parking?")
    assert "rewritten question" in question
    assert state["context"] == [other, CHUNK], "merged, best first, no duplicates"


@pytest.mark.parametrize(
    "output",
    [
        grounded("Parking costs $5."),
        grounded("Parking costs $5.", "Parking costs $5 per day."),
        grounded("Parking costs $5.", " "),
        ValueError("not valid JSON"),
    ],
    ids=["no quote", "invented quote", "blank quote", "invalid output"],
)
def test_answer_without_real_evidence_is_replaced_by_refusal(output):
    graph = build_graph(FakeLLM(output), FakeLLM(decide("rag")), lambda q: [CHUNK])
    state = ask(graph, "What does parking cost?")
    assert state["response"] == NO_INFORMATION
    assert state["quotes"] == []


def test_memory_keeps_history_per_thread():
    llm = FakeLLM("Nice to meet you, An.", "You are An.", "I do not know.")
    router = FakeLLM(*[decide("general")] * 3)
    graph = build_graph(llm, router, lambda q: [])

    ask(graph, "I am An.", "first")
    state = ask(graph, "Who am I?", "first")
    assert [m.content for m in state["messages"]] == [
        "I am An.",
        "Nice to meet you, An.",
        "Who am I?",
        "You are An.",
    ]
    assert [m.content for m in llm.calls[1][1:]] == [
        "I am An.",
        "Nice to meet you, An.",
        "Who am I?",
    ]

    other = ask(graph, "Who am I?", "second")
    assert len(other["messages"]) == 2
    assert [m.content for m in llm.calls[2][1:]] == ["Who am I?"]


def test_context_does_not_leak_into_the_next_turn():
    graph = build_graph(
        FakeLLM(grounded("Free.", "Parking is free."), "Welcome!"),
        FakeLLM(decide("rag"), decide("general")),
        lambda q: [CHUNK],
    )
    assert ask(graph, "parking?")["context"] == [CHUNK]
    state = ask(graph, "thanks")
    assert state["context"] == []
    assert state["quotes"] == []


def test_history_window_starts_with_a_user_message():
    graph = build_graph(
        FakeLLM("a1", "a2"), FakeLLM(*[decide("general")] * 2), lambda q: []
    )
    ask(graph, "q1")
    messages = ask(graph, "q2")["messages"]
    assert [m.content for m in recent_messages(messages, 3)] == ["q2", "a2"]
    assert recent_messages(messages, 0) == []


@pytest.fixture(scope="module")
def live_graph(live_settings, tmp_path_factory):
    """The real application graph with a fresh vector store."""
    chroma_dir = tmp_path_factory.mktemp("chroma")
    return create_default_graph(replace(live_settings, chroma_dir=chroma_dir))


@pytest.mark.live
@pytest.mark.parametrize(
    ("query", "section", "fact"),
    [
        ("What is the meal allowance per day?", "Business Travel", "150"),
        ("What is the hotel limit per night in Tokyo?", "Accommodation", "320"),
        ("When do I become eligible for remote work?", "Remote Work", "6 months"),
        ("How often is my laptop replaced?", "Equipment", "3 years"),
        ("Who approves a refund of $500?", "Customer Support", "Team Lead"),
        # The rule has to be applied to the user's situation.
        ("Am I eligible for remote work after 4 months?", "Remote Work", "6 months"),
        ("By when must I return my laptop when I leave?", "Equipment", "5 business"),
        ("Can I work from Spain for a whole month?", "Remote Work", "20"),
    ],
)
def test_live_rag_answers_from_the_policy(live_graph, query, section, fact):
    state = ask(live_graph, query, thread=query)
    assert state["route"] == "rag"
    assert any(chunk["section"].startswith(section) for chunk in state["context"])
    assert fact in state["response"]
    assert NO_INFORMATION not in state["response"]


@pytest.mark.live
@pytest.mark.parametrize(
    "query",
    [
        "Does the company offer paid parental leave?",
        "What is our policy on bringing pets to the office?",
        "How much does the company match in my pension plan?",
        "What is the dress code?",
        "Do we get free parking?",
    ],
)
def test_live_rag_declines_unknown_policies(live_graph, query):
    state = ask(live_graph, query, thread=query)
    assert state["route"] == "rag"
    assert NO_INFORMATION in state["response"]
