"""Environment-based configuration.

Every setting is read from environment variables, optionally loaded from a
``.env`` file in the project root. The defaults target a local Ollama server,
so no API key is needed. Any OpenAI-compatible endpoint works by changing
``LLM_BASE_URL``, ``LLM_API_KEY`` and the model names.

Traces go to a self-hosted Langfuse server. :func:`validate_langfuse_host`
refuses public hosts, because no telemetry may leave the internal network.
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERNAL_SUFFIXES = (".internal", ".local", ".lan", ".localhost")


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

    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_timeout: int = 5
    langfuse_max_retries: int = 2
    langfuse_max_connections: int = 5

    router_version: str = "v2"
    user_id_salt: str = ""
    model_input_price: float | None = None
    model_output_price: float | None = None

    @property
    def router_tag(self) -> str:
        """Trace tag naming the active router, e.g. ``v1-router-gpt-4o-mini``."""
        return f"{self.router_version}-router-{self.router_model}"


def _resolve(path: str) -> Path:
    """Return ``path`` as absolute, reading relative paths from the project root."""
    return (PROJECT_ROOT / path).resolve()


def validate_langfuse_host(host: str, allowed_hosts: tuple[str, ...] = ()) -> str:
    """Return ``host`` without a trailing slash if it is an internal address.

    Accepted are loopback and private IP addresses, single-label names such as
    ``localhost`` or a Docker service name, internal domain suffixes, and the
    names in ``allowed_hosts``.

    Raises:
        ValueError: If the URL is malformed or the host is public.
    """
    parts = urlsplit(host)
    try:
        valid = parts.scheme in ("http", "https") and parts.hostname
        _ = parts.port  # Raises ValueError when the port is out of range.
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"LANGFUSE_HOST is not a valid http(s) URL: {host!r}")

    name = parts.hostname
    try:
        address = ipaddress.ip_address(name)
        internal = address.is_private and not address.is_unspecified
    except ValueError:
        internal = "." not in name or name.endswith(INTERNAL_SUFFIXES)
    if not internal and name not in allowed_hosts:
        raise ValueError(
            f"LANGFUSE_HOST points to the public host {name!r}. Traces must stay in "
            "the internal network. Add the name to LANGFUSE_ALLOWED_HOSTS if it is "
            "a trusted internal server."
        )
    return host.rstrip("/")


def _positive_int(raw: str) -> int:
    """Parse an integer that must be at least 1."""
    value = int(raw)
    if value < 1:
        raise ValueError("must be at least 1")
    return value


def load_settings() -> Settings:
    """Build :class:`Settings` from the environment.

    Unset or empty variables keep their default. ``ROUTER_MODEL`` falls back to
    ``CHAT_MODEL`` and ``LLM_API_KEY`` to ``OPENAI_API_KEY``.

    Raises:
        ValueError: If a variable has an invalid value or ``LANGFUSE_HOST`` is
            a public address.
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
    allowed_hosts = tuple(
        name.strip().lower()
        for name in read("LANGFUSE_ALLOWED_HOSTS", "").split(",")
        if name.strip()
    )
    return Settings(
        llm_base_url=read("LLM_BASE_URL", defaults.llm_base_url),
        llm_api_key=read("LLM_API_KEY", read("OPENAI_API_KEY", defaults.llm_api_key)),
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
        langfuse_host=validate_langfuse_host(
            read("LANGFUSE_HOST", defaults.langfuse_host), allowed_hosts
        ),
        langfuse_public_key=read("LANGFUSE_PUBLIC_KEY", defaults.langfuse_public_key),
        langfuse_secret_key=read("LANGFUSE_SECRET_KEY", defaults.langfuse_secret_key),
        langfuse_timeout=read(
            "LANGFUSE_TIMEOUT", defaults.langfuse_timeout, _positive_int
        ),
        langfuse_max_retries=read(
            "LANGFUSE_MAX_RETRIES", defaults.langfuse_max_retries, _positive_int
        ),
        langfuse_max_connections=read(
            "LANGFUSE_MAX_CONNECTIONS",
            defaults.langfuse_max_connections,
            _positive_int,
        ),
        router_version=read("ROUTER_VERSION", defaults.router_version),
        user_id_salt=read("USER_ID_SALT", defaults.user_id_salt),
        model_input_price=read("MODEL_INPUT_PRICE", None, float),
        model_output_price=read("MODEL_OUTPUT_PRICE", None, float),
    )
