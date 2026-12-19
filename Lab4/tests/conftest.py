"""Shared fixtures: offline stand-ins and the connection to the real model."""

from __future__ import annotations

import re
import zlib

import openai
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from app.config import load_settings
from app.graph import GroundedAnswer, RouteDecision


class WordEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings that need no model."""

    def __init__(self):
        self.document_calls = 0

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 512
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self.embed_query(text) for text in texts]


class FakeLLM:
    """Chat model stand-in that replays scripted replies.

    A reply that is an exception is raised instead. ``calls`` records the
    messages of every request.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def with_structured_output(self, schema):
        assert schema in (RouteDecision, GroundedAnswer)
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(reply) if isinstance(reply, str) else reply


def decide(route: str, search_query: str = "rewritten question") -> RouteDecision:
    """Shorthand for a router decision."""
    return RouteDecision(reason="because", search_query=search_query, route=route)


def grounded(answer: str, *quotes: str) -> GroundedAnswer:
    """Shorthand for a RAG agent output."""
    return GroundedAnswer(quotes=list(quotes), answer=answer)


@pytest.fixture(scope="session")
def live_settings():
    """Settings of a reachable model server; skips the test if there is none."""
    settings = load_settings()
    client = openai.OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=5,
        max_retries=0,
    )
    try:
        available = {model.id.removesuffix(":latest") for model in client.models.list()}
    except openai.OpenAIError as error:
        pytest.skip(f"No model server at {settings.llm_base_url}: {error}")
    wanted = {settings.router_model, settings.chat_model, settings.embedding_model}
    missing = {name.removesuffix(":latest") for name in wanted} - available
    if missing:
        pytest.skip(f"Models not available on the server: {sorted(missing)}")
    return settings
