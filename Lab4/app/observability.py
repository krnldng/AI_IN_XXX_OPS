"""Langfuse tracing, cost tracking and user feedback.

Tracing must never break the chat: if Langfuse is not configured or cannot be
reached, turns still work and only the telemetry is lost. Feedback is different,
because the user is told whether it was stored. It is therefore sent
synchronously and reports failures.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import re
import uuid
from dataclasses import dataclass

import httpx
from langchain_core.outputs import LLMResult
from langfuse import Langfuse
from langfuse.api import CreateModelRequest, CreateScoreRequest
from langfuse.api.core import ApiError
from langfuse.callback import CallbackHandler
from langfuse.client import StatefulTraceClient

from app.config import Settings
from app.graph import ChatState

logger = logging.getLogger(__name__)

TRACE_NAME = "chat-turn"
FEEDBACK_SCORE = "helpfulness"
EVIDENCE_SCORE = "policy_evidence_found"


class FeedbackError(Exception):
    """Feedback could not be stored. The message is suitable for the user."""


def new_trace_id() -> str:
    """Return a random UUID to identify one conversation turn."""
    return str(uuid.uuid4())


def is_valid_trace_id(trace_id: object) -> bool:
    """Tell whether ``trace_id`` is a UUID in its canonical text form."""
    try:
        return str(uuid.UUID(trace_id)) == trace_id
    except (AttributeError, TypeError, ValueError):
        return False


def pseudonymous_user_id(identity: str, salt: str) -> str:
    """Return a stable identifier that does not reveal ``identity``."""
    digest = hmac.new(salt.encode("utf-8"), identity.encode("utf-8"), hashlib.sha256)
    return f"user-{digest.hexdigest()[:12]}"


class FlatPriceCallbackHandler(CallbackHandler):
    """Callback handler for models with one input and one output price.

    The SDK books tokens read from the prompt cache separately and subtracts them
    from the input. A custom price has no rate for them, so they would cost
    nothing. Ollama reports such tokens, which made repeated prompts almost free.
    This handler drops the breakdown, so every token is charged.
    """

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """Remove the token breakdown before the usage is recorded."""
        response = response.model_copy(deep=True)
        for generation in (item for batch in response.generations for item in batch):
            usage = getattr(
                getattr(generation, "message", None), "usage_metadata", None
            )
            if usage:
                usage.pop("input_token_details", None)
                usage.pop("output_token_details", None)
        super().on_llm_end(response, **kwargs)


@dataclass(frozen=True)
class Turn:
    """Tracing handles of one conversation turn."""

    trace_id: str
    trace: StatefulTraceClient | None = None
    tags: tuple[str, ...] = ()
    flat_price: bool = False

    @property
    def callbacks(self) -> list[CallbackHandler]:
        """Callbacks to pass to the graph; empty when tracing is off."""
        if self.trace is None:
            return []
        handler = FlatPriceCallbackHandler if self.flat_price else CallbackHandler
        return [handler(stateful_client=self.trace)]

    def finish(self, state: ChatState) -> None:
        """Record the answer, the route and the evidence check."""
        if self.trace is None:
            return
        route = state["route"]
        self.trace.update(
            output=state["response"],
            tags=[*self.tags, f"route:{route}"],
            metadata={
                "route_taken": route,
                "route_reason": state["route_reason"],
                "search_query": state["search_query"],
            },
        )
        if route == "rag":
            self.trace.score(
                name=EVIDENCE_SCORE,
                value=1 if state["quotes"] else 0,
                data_type="BOOLEAN",
                comment="Does a verified policy quote support the answer?",
            )

    def fail(self, error: Exception) -> None:
        """Mark the trace as failed."""
        if self.trace is not None:
            self.trace.update(
                output=f"{type(error).__name__}: {error}",
                tags=[*self.tags, "error"],
            )


class Observability:
    """Connection of the chatbot to the self-hosted Langfuse server."""

    def __init__(
        self, settings: Settings, transport: httpx.BaseTransport | None = None
    ):
        """Create the client, or disable tracing when no API keys are set.

        ``transport`` replaces the network connection in tests.
        """
        self._settings = settings
        self.http_client: httpx.Client | None = None
        self.client: Langfuse | None = None
        if not (settings.langfuse_public_key and settings.langfuse_secret_key):
            return
        self.http_client = httpx.Client(
            timeout=settings.langfuse_timeout,
            limits=httpx.Limits(
                max_connections=settings.langfuse_max_connections,
                max_keepalive_connections=settings.langfuse_max_connections,
            ),
            transport=transport,
        )
        self.client = Langfuse(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            timeout=settings.langfuse_timeout,
            max_retries=settings.langfuse_max_retries,
            httpx_client=self.http_client,
        )

    @property
    def enabled(self) -> bool:
        """Whether API keys are configured."""
        return self.client is not None

    def start_turn(
        self, query: str, *, user: str, session_id: str, thread_id: str
    ) -> Turn:
        """Open the trace of one user message.

        Args:
            query: The user message.
            user: Name or address of the user; only a keyed hash is logged.
            session_id: Identifier of the browser tab.
            thread_id: Identifier of the conversation in the checkpointer.
        """
        trace_id = new_trace_id()
        if self.client is None:
            return Turn(trace_id)
        tags = (self._settings.router_tag,)
        trace = self.client.trace(
            id=trace_id,
            name=TRACE_NAME,
            input=query,
            user_id=pseudonymous_user_id(user, self._settings.user_id_salt),
            session_id=session_id,
            tags=list(tags),
            metadata={
                "thread_id": thread_id,
                "chat_model": self._settings.chat_model,
                "router_model": self._settings.router_model,
            },
        )
        return Turn(trace_id, trace, tags, flat_price=self._custom_price is not None)

    def record_feedback(self, trace_id: str | None, helpful: bool) -> float:
        """Store a user rating for a trace and return the score value.

        The score id is derived from the trace, so a changed opinion replaces
        the earlier rating instead of adding a second one.

        Raises:
            FeedbackError: If there is no valid trace or Langfuse did not store
                the score.
        """
        if not is_valid_trace_id(trace_id):
            raise FeedbackError("There is no answer to rate yet.")
        if self.client is None:
            raise FeedbackError("Feedback is off because Langfuse is not configured.")
        value = 1.0 if helpful else 0.0
        try:
            self.client.client.score.create(
                request=CreateScoreRequest(
                    id=f"{trace_id}-{FEEDBACK_SCORE}",
                    trace_id=trace_id,
                    name=FEEDBACK_SCORE,
                    value=value,
                    data_type="NUMERIC",
                    comment="User feedback from the chat interface",
                )
            )
        except (httpx.HTTPError, ApiError) as error:
            logger.warning("Feedback for trace %s was not stored: %r", trace_id, error)
            raise FeedbackError(
                "Your feedback could not be saved. Please try again later."
            ) from error
        return value

    def connect(self) -> bool:
        """Check the API keys and register the model price.

        Returns:
            Whether traces will reach Langfuse. Problems are logged, not raised.
        """
        if self.client is None:
            logger.warning("Tracing is off: LANGFUSE_PUBLIC_KEY/SECRET_KEY not set.")
            return False
        host = self._settings.langfuse_host
        try:
            projects = self.client.client.projects.get().data
            for model in {self._settings.chat_model, self._settings.router_model}:
                self._register_price(model)
        except (httpx.HTTPError, ApiError) as error:
            logger.warning("Langfuse at %s is not usable: %r", host, error)
            return False
        logger.info("Tracing to %s, project %s", host, projects[0].name)
        return True

    @property
    def _custom_price(self) -> tuple[float, float] | None:
        """Configured input and output price in USD per token, if any."""
        price_in = self._settings.model_input_price
        price_out = self._settings.model_output_price
        if price_in is None or price_out is None:
            return None
        return price_in / 1_000_000, price_out / 1_000_000

    def _register_price(self, model: str) -> None:
        """Add the configured price of ``model`` to the local pricing table."""
        wanted = self._custom_price
        if wanted is None:
            return  # Rely on the prices that ship with Langfuse.

        models = self.client.client.models
        page, total_pages = 1, 1
        while page <= total_pages:
            result = models.list(page=page, limit=100)
            total_pages = result.meta.total_pages
            for known in result.data:
                if known.model_name != model or known.is_langfuse_managed:
                    continue
                current = (known.input_price or 0, known.output_price or 0)
                if all(map(math.isclose, current, wanted)):
                    return
                models.delete(known.id)
            page += 1
        models.create(
            request=CreateModelRequest(
                model_name=model,
                match_pattern=f"(?i)^({re.escape(model)})$",
                unit="TOKENS",
                input_price=wanted[0],
                output_price=wanted[1],
            )
        )
        logger.info("Registered the price of %s in Langfuse", model)

    def flush(self) -> None:
        """Send all queued telemetry now."""
        if self.client is not None:
            self.client.flush()
