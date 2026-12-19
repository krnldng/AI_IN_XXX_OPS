"""Routing tests.

The ``live`` tests call the configured LLM and check its real decisions. The
other tests script the LLM to check the code around it, and run offline.
None of the live queries appear in the router prompt.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM, decide
from langchain_core.messages import AIMessage, HumanMessage

from app.graph import create_llm, make_routing_node, select_agent

GENERAL_QUERIES = [
    # Typical
    "Hello, how are you today?",
    "Thanks a lot, that was helpful!",
    "Who wrote Romeo and Juliet?",
    "What is 17 * 23?",
    "Write a SQL query that finds duplicate rows in a table.",
    "Tell me a joke about penguins.",
    # Policy vocabulary, but not about the company
    "Write a Python function that sums a list of travel expenses.",
    "What is the difference between the M3 and M4 chips?",
    "Which sights should I visit on a holiday in Tokyo?",
    "How does multi-factor authentication work technically?",
    "Translate 'annual leave' into French.",
]

RAG_QUERIES = [
    # Typical
    "What is the hotel limit per night in London?",
    "What is our accommodation policy for business trips?",
    "How much can I spend on meals per day when travelling for work?",
    "When can I start working from home?",
    "Which laptop will I get and when is it replaced?",
    "How fast do we have to respond to a P1 support ticket?",
    "Do I need a doctor's note if I am sick for three days?",
    # Company questions without an obvious keyword, or without an answer
    "I lost my computer on the train, what do I have to do?",
    "Can I expense a bottle of wine at dinner with a client?",
    "Does the company offer paid parental leave?",
    # Mixed intent
    "Hi there! Hope you are well. How many days do I need to be onsite?",
]


@pytest.fixture(scope="module")
def live_router(live_settings):
    """Routing node backed by the configured LLM."""
    llm = create_llm(live_settings, live_settings.router_model)
    return make_routing_node(llm, live_settings.history_window)


@pytest.mark.live
@pytest.mark.parametrize("query", GENERAL_QUERIES)
def test_llm_routes_general_queries(live_router, query):
    state = live_router({"messages": [HumanMessage(query)]})
    assert state["route"] == "general", state["route_reason"]


@pytest.mark.live
@pytest.mark.parametrize("query", RAG_QUERIES)
def test_llm_routes_policy_queries(live_router, query):
    state = live_router({"messages": [HumanMessage(query)]})
    assert state["route"] == "rag", state["route_reason"]


@pytest.mark.live
def test_llm_routes_follow_up_by_conversation_topic(live_router):
    """The same kind of short follow-up goes to the topic's agent."""
    policy = live_router(
        {
            "messages": [
                HumanMessage("What is the hotel limit per night?"),
                AIMessage("Up to $220 per night in standard cities."),
                HumanMessage("And in Singapore?"),
            ]
        }
    )
    assert policy["route"] == "rag", policy["route_reason"]
    assert "singapore" in policy["search_query"].lower()

    trivia = live_router(
        {
            "messages": [
                HumanMessage("What is the capital of France?"),
                AIMessage("The capital of France is Paris."),
                HumanMessage("And of Singapore?"),
            ]
        }
    )
    assert trivia["route"] == "general", trivia["route_reason"]


@pytest.mark.live
@pytest.mark.parametrize("query", ["Good evening", "Thanks, have a nice day!"])
def test_llm_routes_small_talk_after_a_policy_question(live_router, query):
    history = [
        HumanMessage("What is the hotel limit on a business trip?"),
        AIMessage("Up to $220 per night in standard cities."),
    ]
    state = live_router({"messages": [*history, HumanMessage(query)]})
    assert state["route"] == "general", state["route_reason"]


@pytest.mark.parametrize(
    ("route", "node"),
    [("general", "general_agent_node"), ("rag", "rag_agent_node")],
)
def test_conditional_edge_maps_route_to_node(route, node):
    assert select_agent({"route": route}) == node


@pytest.mark.parametrize("bad_output", [None, ValueError("not valid JSON")])
def test_invalid_router_output_falls_back_to_rag(bad_output):
    router = make_routing_node(FakeLLM(bad_output), history_window=10)
    state = router({"messages": [HumanMessage("anything")]})
    assert state["route"] == "rag"
    assert state["search_query"] == "anything"


def test_first_message_is_searched_in_the_users_own_words():
    router = make_routing_node(FakeLLM(decide("rag", "changed")), history_window=10)
    state = router({"messages": [HumanMessage("original words")]})
    assert state["search_query"] == "original words"


def test_router_sees_history_and_resolves_follow_ups():
    llm = FakeLLM(decide("rag", "hotel limit in Tokyo"))
    router = make_routing_node(llm, history_window=10)
    state = router(
        {
            "messages": [
                HumanMessage("hotel limit?"),
                AIMessage("It is $220."),
                HumanMessage("and in Tokyo?"),
            ]
        }
    )
    prompt = llm.calls[0][-1].content
    assert "User: hotel limit?" in prompt
    assert "Assistant: It is $220." in prompt
    assert state["query"] == "and in Tokyo?"
    assert state["search_query"] == "hotel limit in Tokyo"


def test_router_clears_fields_of_the_previous_turn():
    router = make_routing_node(FakeLLM(decide("general")), history_window=10)
    state = router(
        {
            "messages": [HumanMessage("hi")],
            "context": [{"section": "old", "content": "old", "score": 1.0}],
            "response": "old answer",
        }
    )
    assert state["context"] == []
    assert state["response"] == ""
