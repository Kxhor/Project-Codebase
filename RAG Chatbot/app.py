"""Gradio interface for the Local RAG Chatbot Using Ollama, Gemma 3 and FAISS."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, List

import gradio as gr

from rag_pipeline import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_KNOWLEDGE_FILE,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    LocalRAGPipeline,
    check_ollama_status,
)


def create_pipeline() -> LocalRAGPipeline:
    """Instantiate and index the local RAG pipeline from knowledge.txt."""
    knowledge_path = Path(os.getenv("KNOWLEDGE_FILE", str(DEFAULT_KNOWLEDGE_FILE)))
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)

    pipeline = LocalRAGPipeline(
        knowledge_file=knowledge_path,
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
    )
    chunk_count = pipeline.build_index()
    print(
        f"[RAG] Loaded '{knowledge_path.name}' -> {chunk_count} chunks indexed in FAISS "
        f"(dim={pipeline.embedding_dim}, model={DEFAULT_EMBEDDING_MODEL})."
    )
    return pipeline


def make_chat_handler(pipeline: LocalRAGPipeline):
    """Create the Gradio ChatInterface callback bound to a RAG pipeline."""

    def respond(message: str, history: List[Any]) -> str:
        del history  # Ground every response directly on the retrieved knowledge context.
        try:
            answer, _ = pipeline.answer_question(message)
            return answer
        except RuntimeError as exc:
            return f"Error: {exc}"
        except Exception as exc:  # pragma: no cover - safety net for UI
            return f"Unexpected error while generating answer: {exc}"

    return respond


def build_demo(pipeline: LocalRAGPipeline) -> gr.ChatInterface:
    """Build the Gradio chatbot interface."""
    is_ready, status_message, _ = check_ollama_status(
        model_name=pipeline.ollama_model,
        base_url=pipeline.ollama_base_url,
    )
    status_badge = "Ready" if is_ready else "Ollama Setup Required"
    description = (
        f"Ask questions about `{pipeline.knowledge_file.name}`. "
        f"Retrieves context locally with **all-MiniLM + FAISS** and generates answers with "
        f"**Gemma 3 ({pipeline.ollama_model})** via **Ollama** (no external API keys).\n\n"
        f"**Local Model Status ({status_badge}):** {status_message}"
    )

    examples = [
        "When was NovaTech Robotics founded and who are its founders?",
        "What is the battery life and recharge time of Atlas-2?",
        "How much does the Enterprise 24/7 Plan cost?",
        "Does the warranty cover forklift collisions?",
        "What is the stock ticker of NovaTech Robotics?",
    ]

    return gr.ChatInterface(
        fn=make_chat_handler(pipeline),
        title="Local RAG Chatbot Using Ollama, Gemma 3 and FAISS",
        description=description,
        examples=examples,
    )


def main() -> None:
    """Preflight check, build FAISS index, and launch the local Gradio chatbot."""
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)

    is_ready, status_message, _ = check_ollama_status(
        model_name=ollama_model,
        base_url=ollama_base_url,
    )
    if is_ready:
        print(f"[Ollama] {status_message}")
    else:
        print(f"[Ollama WARNING] {status_message}", file=sys.stderr)
        print(
            "[Ollama WARNING] The Gradio UI will still start, but answering questions requires "
            f"Ollama running with '{ollama_model}' installed.",
            file=sys.stderr,
        )

    pipeline = create_pipeline()
    demo = build_demo(pipeline)

    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    demo.launch(server_name=server_name, server_port=server_port, share=False)


if __name__ == "__main__":
    main()
