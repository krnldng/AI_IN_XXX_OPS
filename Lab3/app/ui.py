"""Gradio chat interface for the LangGraph workflow."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

import gradio as gr
import openai
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
)
from langgraph.graph.state import CompiledStateGraph

from app.graph import ChatState

logger = logging.getLogger(__name__)

TITLE = "Enterprise Knowledge & Support Assistant"
ROUTE_LABELS = {
    "general": "💬 [Routed via General Agent]",
    "rag": "📚 [Routed via RAG Agent]",
}
EXAMPLES = [
    "Hello! What can you help me with?",
    "What is the daily meal allowance on a business trip?",
    "Am I eligible for remote work after 4 months?",
    "Write a Python function that reverses a string.",
    "Does the company pay for a gym membership?",
]


def content_text(content) -> str:
    """Return the plain text of a Gradio message content value."""
    if isinstance(content, str):
        return content
    parts = content if isinstance(content, list) else [content]
    return "\n".join(
        part if isinstance(part, str) else part.get("text", "") for part in parts
    )


def history_to_messages(history: list[dict]) -> list[AnyMessage]:
    """Convert Gradio chat history to LangChain messages.

    Route indicators (messages with a metadata title) are display-only and are
    left out.
    """
    messages: list[AnyMessage] = []
    for entry in history:
        if (entry.get("metadata") or {}).get("title"):
            continue
        text = content_text(entry["content"])
        is_user = entry["role"] == "user"
        messages.append(HumanMessage(text) if is_user else AIMessage(text))
    return messages


def route_message(state: ChatState) -> dict:
    """Build the collapsible indicator showing how the graph handled a turn."""
    details = [f"**Why:** {state['route_reason']}"]
    if state["route"] == "rag":
        details.append(f"**Searched for:** {state['search_query']}")
        if state["quotes"]:
            details.append("**Evidence used:**")
            details.extend(f"> {quote}" for quote in state["quotes"])
        details.append("**Retrieved context:**")
        details.extend(
            f"- **{chunk['section']}** (similarity {chunk['score']:.2f}): "
            + chunk["content"].split("\n", 1)[-1]
            for chunk in state["context"]
        )
    return {
        "role": "assistant",
        "content": "\n\n".join(details),
        "metadata": {"title": ROUTE_LABELS[state["route"]], "status": "done"},
    }


def describe_error(error: Exception) -> str:
    """Translate an exception into a message the user can act on."""
    if isinstance(error, openai.APITimeoutError):
        return "The language model took too long to answer. Please try again."
    if isinstance(error, openai.APIConnectionError):
        return "Cannot reach the language model server. Check that it is running."
    if isinstance(error, openai.AuthenticationError):
        return "The language model rejected the API key. Check LLM_API_KEY."
    if isinstance(error, openai.NotFoundError):
        return "The configured model is not available. Check the model names."
    if isinstance(error, openai.RateLimitError):
        return "The language model is rate limited. Please wait and try again."
    return "Something went wrong while answering. See the server log for details."


def run_turn(
    graph: CompiledStateGraph, query: str, history: list[dict], thread_id: str
) -> ChatState:
    """Run one conversation turn and return the final graph state.

    Earlier turns normally come from the checkpointer. If it does not know the
    thread, for example because the server was restarted while the browser tab
    stayed open, the conversation is restored from the displayed history.

    A failed turn is removed from the checkpoint again, so that a retry does not
    leave a duplicate question in the conversation.
    """
    config = {"configurable": {"thread_id": thread_id}}
    known = bool(graph.get_state(config).values.get("messages"))
    restored = [] if known else history_to_messages(history)
    question = HumanMessage(content=query, id=str(uuid.uuid4()))
    try:
        return graph.invoke({"messages": [*restored, question]}, config)
    except Exception:
        stored = graph.get_state(config).values.get("messages", [])
        if any(message.id == question.id for message in stored):
            graph.update_state(
                config,
                {"messages": [RemoveMessage(id=question.id)]},
                as_node="general_agent_node",
            )
        raise


def make_respond(graph: CompiledStateGraph):
    """Create the event handler that answers a submitted message."""

    def respond(
        query: str, history: list[dict] | None, thread_id: str | None
    ) -> Iterator[tuple]:
        """Yield updates for (chatbot, textbox, send button, thread id)."""
        history = history or []
        if not thread_id or not history:
            # An empty chat is a new conversation, also when it was emptied with
            # the trash icon of the chatbot component.
            thread_id = str(uuid.uuid4())
        query = (query or "").strip()
        if not query:
            gr.Warning("Please enter a message first.")
            yield history, gr.update(), gr.update(), thread_id
            return

        shown = [*history, {"role": "user", "content": query}]
        pending = {
            "role": "assistant",
            "content": "Choosing an agent and preparing the answer...",
            "metadata": {"title": "Working on it", "status": "pending"},
        }
        yield (
            [*shown, pending],
            gr.update(value="", interactive=False),
            gr.update(interactive=False),
            thread_id,
        )

        try:
            state = run_turn(graph, query, history, thread_id)
        except Exception as error:  # UI boundary: report every failure.
            logger.exception("Turn failed")
            gr.Warning(describe_error(error), title="Error", duration=10)
            # Put the question back so that the user can simply retry.
            yield (
                history,
                gr.update(value=query, interactive=True),
                gr.update(interactive=True),
                thread_id,
            )
            return

        yield (
            [
                *shown,
                route_message(state),
                {"role": "assistant", "content": state["response"]},
            ],
            gr.update(interactive=True),
            gr.update(interactive=True),
            thread_id,
        )

    return respond


def create_ui(graph: CompiledStateGraph) -> gr.Blocks:
    """Build the Gradio Blocks application around a compiled graph."""
    with gr.Blocks(title=TITLE, analytics_enabled=False, fill_height=True) as demo:
        gr.Markdown(
            f"# {TITLE}\n"
            "Ask about company policies or anything else. Each answer shows which "
            "agent handled it. Open the label to see why, and which policy "
            "sections were used."
        )
        thread_id = gr.State(None)
        chatbot = gr.Chatbot(
            show_label=False,
            min_height=420,
            scale=1,
            buttons=["copy"],
            feedback_options=None,
            placeholder="Send a message to start the conversation.",
        )
        with gr.Row():
            textbox = gr.Textbox(
                placeholder="Type a message",
                show_label=False,
                autofocus=True,
                scale=8,
            )
            send = gr.Button("Send", variant="primary", scale=1, min_width=90)
            clear = gr.Button("New chat", scale=1, min_width=90)
        gr.Examples(EXAMPLES, inputs=textbox, label="Try one of these")

        turn = gr.on(
            [textbox.submit, send.click],
            make_respond(graph),
            inputs=[textbox, chatbot, thread_id],
            outputs=[chatbot, textbox, send, thread_id],
            concurrency_limit=4,
            api_name="chat",
        )
        # Dropping the thread id starts a new conversation in the checkpointer.
        clear.click(
            lambda: (
                [],
                gr.update(value="", interactive=True),
                gr.update(interactive=True),
                None,
            ),
            outputs=[chatbot, textbox, send, thread_id],
            cancels=[turn],
            api_name=False,
        )
    return demo
