"""Entry point: build the workflow and start the Gradio server."""

from __future__ import annotations

import logging
import sys

import gradio as gr
import openai

from app.config import load_settings
from app.graph import create_default_graph
from app.observability import Observability
from app.ui import create_ui, describe_error


def main() -> int:
    """Start the web interface and return the process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        settings = load_settings()
    except ValueError as error:
        print(f"Invalid configuration: {error}", file=sys.stderr)
        return 1
    try:
        graph = create_default_graph(settings)
    except openai.OpenAIError as error:
        print(
            f"Could not build the knowledge base: {describe_error(error)}\n"
            f"  LLM_BASE_URL    = {settings.llm_base_url}\n"
            f"  EMBEDDING_MODEL = {settings.embedding_model}\n"
            "See the setup section of README.md.",
            file=sys.stderr,
        )
        return 1

    observability = Observability(settings)
    observability.connect()
    create_ui(graph, observability).launch(
        server_name=settings.server_name,
        server_port=settings.server_port,
        theme=gr.themes.Soft(),
    )
    observability.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
