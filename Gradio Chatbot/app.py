"""Gradio web interface for the Interactive Chatbot Using Gradio and Sentence Transformers."""

from __future__ import annotations

import gradio as gr

from chatbot import SemanticChatbot

EXAMPLE_QUESTIONS = [
    "Which city is India's capital?",
    "Who invented Python?",
    "Explain how cosine similarity measures closeness.",
    "Why is Mars called the Red Planet?",
    "What is the temperature when water starts boiling?",
]


def create_app(chatbot: SemanticChatbot | None = None) -> gr.ChatInterface:
    """Create the Gradio ChatInterface backed by the precomputed SemanticChatbot."""
    bot = chatbot if chatbot is not None else SemanticChatbot()

    def respond(message: str, history: list) -> str:
        del history  # Each question is matched independently against stored Q&A embeddings.
        return bot.reply(message)

    return gr.ChatInterface(
        fn=respond,
        title="Interactive Chatbot Using Gradio and Sentence Transformers",
        description=(
            "Ask a question in your own words. The chatbot embeds your question with "
            "Sentence Transformers, computes cosine similarity against precomputed "
            "stored question embeddings, and returns the closest stored answer."
        ),
        examples=EXAMPLE_QUESTIONS,
    )


def main() -> None:
    """Initialize the chatbot and launch the Gradio web application."""
    demo = create_app()
    demo.launch()


if __name__ == "__main__":
    main()
