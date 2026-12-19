"""Environment-based configuration.

Every setting is read from environment variables, optionally loaded from a
``.env`` file in the project root. The defaults target a local Ollama server,
so no API key is needed. Any OpenAI-compatible endpoint works by changing
``LLM_BASE_URL``, ``LLM_API_KEY`` and the model names.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings of the chatbot."""

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    chat_model: str = "qwen2.5:7b"
    router_model: str = "qwen2.5:7b"
    embedding_model: str = "nomic-embed-text"
    request_timeout: float = 180.0

    policies_path: Path = PROJECT_ROOT / "data" / "company_policies.txt"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 4

    history_window: int = 10

    server_name: str = "127.0.0.1"
    server_port: int = 7860


def _resolve(path: str) -> Path:
    """Return ``path`` as absolute, reading relative paths from the project root."""
    return (PROJECT_ROOT / path).resolve()


def load_settings() -> Settings:
    """Build :class:`Settings` from the environment.

    Unset or empty variables keep their default. ``ROUTER_MODEL`` falls back to
    ``CHAT_MODEL``.

    Raises:
        ValueError: If a numeric variable does not contain a number.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    defaults = Settings()

    def read(name: str, default, cast=str):
        raw = os.getenv(name, "").strip()
        if not raw:
            return default
        try:
            return cast(raw)
        except ValueError as exc:
            raise ValueError(f"{name} has an invalid value: {raw!r}") from exc

    chat_model = read("CHAT_MODEL", defaults.chat_model)
    return Settings(
        llm_base_url=read("LLM_BASE_URL", defaults.llm_base_url),
        llm_api_key=read("LLM_API_KEY", defaults.llm_api_key),
        chat_model=chat_model,
        router_model=read("ROUTER_MODEL", chat_model),
        embedding_model=read("EMBEDDING_MODEL", defaults.embedding_model),
        request_timeout=read("REQUEST_TIMEOUT", defaults.request_timeout, float),
        policies_path=read("POLICIES_PATH", defaults.policies_path, _resolve),
        chroma_dir=read("CHROMA_DIR", defaults.chroma_dir, _resolve),
        chunk_size=read("CHUNK_SIZE", defaults.chunk_size, int),
        chunk_overlap=read("CHUNK_OVERLAP", defaults.chunk_overlap, int),
        retrieval_k=read("RETRIEVAL_K", defaults.retrieval_k, int),
        history_window=read("HISTORY_WINDOW", defaults.history_window, int),
        server_name=read("SERVER_NAME", defaults.server_name),
        server_port=read("SERVER_PORT", defaults.server_port, int),
    )
