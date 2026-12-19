"""Knowledge base: document chunking, embedding and vector search."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import TypedDict

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings

logger = logging.getLogger(__name__)

COLLECTION_PREFIX = "policies-"


class RetrievedChunk(TypedDict):
    """A knowledge base chunk returned for a query."""

    section: str
    content: str
    score: float


def create_embeddings(settings: Settings) -> Embeddings:
    """Create the embedding client for the configured endpoint."""
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.request_timeout,
        # Send plain text: only OpenAI itself accepts pre-tokenised input.
        check_embedding_ctx_length=False,
    )


class PolicyDatabase:
    """Persistent Chroma index over the company policy document.

    The collection name contains a fingerprint of the document, the chunking
    parameters and the embedding model. An unchanged document is therefore
    reused between runs, and any change triggers a rebuild.
    """

    def __init__(self, settings: Settings, embeddings: Embeddings | None = None):
        """Open the index, building it first when it is missing or outdated."""
        self._settings = settings
        self._embeddings = embeddings or create_embeddings(settings)
        self._store = self._open_or_build()

    def load_chunks(self) -> list[Document]:
        """Read the policy file and split it into overlapping chunks.

        The file is split at its ``# Heading`` lines first. Each chunk then
        repeats its heading, so that the second half of a long section still
        says what it is about.

        Raises:
            ValueError: If the file has no ``# Heading`` section.
        """
        text = self._settings.policies_path.read_text(encoding="utf-8")
        sections = re.findall(
            r"^# (.+?)\n(.*?)(?=^# |\Z)", text, flags=re.MULTILINE | re.DOTALL
        )
        if not sections:
            raise ValueError(
                f"No '# Heading' sections found in {self._settings.policies_path}"
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",
        )
        return [
            Document(
                page_content=f"{title.strip()}\n{piece}",
                metadata={"section": title.strip()},
            )
            for title, body in sections
            for piece in splitter.split_text(body.strip())
        ]

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        """Return the ``k`` chunks closest to ``query``, best match first.

        ``score`` is the cosine similarity between the query and the chunk.
        """
        hits = self._store.similarity_search_with_score(
            query, k=k or self._settings.retrieval_k
        )
        return [
            RetrievedChunk(
                section=document.metadata["section"],
                content=document.page_content,
                score=round(1.0 - distance, 3),
            )
            for document, distance in hits
        ]

    def count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._store.get(include=[])["ids"])

    def _collection_name(self, chunks: list[Document]) -> str:
        """Derive the collection name from chunk contents and embedding model."""
        digest = hashlib.sha256(self._settings.embedding_model.encode("utf-8"))
        for chunk in chunks:
            digest.update(b"\0" + chunk.page_content.encode("utf-8"))
        return COLLECTION_PREFIX + digest.hexdigest()[:16]

    def _open_or_build(self) -> Chroma:
        """Reuse the matching collection or index the document from scratch."""
        chunks = self.load_chunks()
        name = self._collection_name(chunks)
        client = chromadb.PersistentClient(
            path=str(self._settings.chroma_dir),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        store = Chroma(
            client=client,
            collection_name=name,
            embedding_function=self._embeddings,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        # Fixed ids make this safe to repeat after an interrupted build.
        ids = [f"chunk-{index}" for index in range(len(chunks))]
        if len(store.get(include=[])["ids"]) != len(chunks):
            logger.info("Indexing %d policy chunks into %s", len(chunks), name)
            store.add_documents(chunks, ids=ids)

        for collection in client.list_collections():
            if (
                collection.name.startswith(COLLECTION_PREFIX)
                and collection.name != name
            ):
                client.delete_collection(collection.name)
        return store
