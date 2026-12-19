"""Tests for chunking, indexing and retrieval."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import WordEmbeddings

from app.config import Settings
from app.database import PolicyDatabase


@pytest.fixture
def settings(tmp_path):
    """Default settings with a private vector store and policy copy."""
    defaults = Settings()
    policies = tmp_path / "policies.txt"
    policies.write_text(
        defaults.policies_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return replace(defaults, policies_path=policies, chroma_dir=tmp_path / "chroma")


def test_chunks_respect_size_and_keep_their_heading(settings):
    chunks = PolicyDatabase(settings, WordEmbeddings()).load_chunks()
    for chunk in chunks:
        heading, body = chunk.page_content.split("\n", 1)
        assert heading == chunk.metadata["section"]
        assert 0 < len(body) <= settings.chunk_size
    sections = [chunk.metadata["section"] for chunk in chunks]
    assert len(sections) > len(set(sections)), "no section was long enough to split"


def test_retrieve_returns_best_matches_first(settings):
    database = PolicyDatabase(settings, WordEmbeddings())
    hits = database.retrieve("sick leave medical certificate absence", k=3)
    assert len(hits) == 3
    assert hits[0]["section"] == "Sick Leave"
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_unchanged_document_is_not_indexed_twice(settings):
    first = PolicyDatabase(settings, WordEmbeddings())
    embeddings = WordEmbeddings()
    second = PolicyDatabase(settings, embeddings)
    assert embeddings.document_calls == 0
    assert second.count() == first.count() == len(first.load_chunks())


def test_changed_document_is_indexed_again(settings):
    PolicyDatabase(settings, WordEmbeddings())
    settings.policies_path.write_text(
        "# Parking\nParking spaces are free.\n", encoding="utf-8"
    )
    database = PolicyDatabase(settings, WordEmbeddings())
    assert database.count() == 1
    assert database.retrieve("parking")[0]["section"] == "Parking"


def test_document_without_headings_is_rejected(settings):
    settings.policies_path.write_text("just text", encoding="utf-8")
    with pytest.raises(ValueError, match="Heading"):
        PolicyDatabase(settings, WordEmbeddings())
