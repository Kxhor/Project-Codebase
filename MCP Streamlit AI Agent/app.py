"""Streamlit web GUI for the MovieLens 25M LangChain + MCP AI Agent."""

from __future__ import annotations

import streamlit as st

import agent
import database
import ollama_utils
import session_store
from config import OLLAMA_MODEL

st.set_page_config(
    page_title="AI Agent with MCP and Streamlit GUI",
    page_icon="🎬",
    layout="centered",
)

EXAMPLE_QUESTIONS = [
    "How many movies are in the database?",
    "How many comedy movies are available?",
    "How many ratings does Forrest Gump have?",
    "How many ratings does Toy Story have?",
    "How many total ratings are in the database?",
    "What is the average rating of Forrest Gump?",
]


def _render_sidebar(session_id: str, db_status: dict, ollama_status: dict) -> None:
    """Render compact session controls and startup diagnostics in the sidebar."""
    with st.sidebar:
        st.header("Session")
        st.caption(f"Session ID: `{session_id}`")
        st.caption("Each browser session keeps an independent chat history.")

        if st.button("Clear Conversation", use_container_width=True):
            session_store.clear_session(st.session_state)
            st.rerun()

        st.divider()
        st.subheader("System Status")

        if db_status["ok"]:
            st.success(f"SQLite DB Ready ({db_status['total_movies']:,} movies)")
        else:
            st.error(f"Database Error: {db_status['error']}")

        if ollama_status["ok"]:
            st.success(f"Ollama Ready (`{ollama_status['model_name']}`)")
        else:
            st.error(f"Ollama Model Unavailable (`{ollama_status['model_name']}`)")

        st.divider()
        st.subheader("Sample Questions")
        for idx, sample in enumerate(EXAMPLE_QUESTIONS):
            if st.button(sample, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = sample
                st.rerun()


def _handle_user_prompt(prompt: str) -> None:
    """Process one natural-language question inside the active Streamlit session."""
    prior_history = session_store.to_agent_history(st.session_state)
    session_store.add_message(st.session_state, "user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Querying MovieLens database via MCP..."):
            try:
                response = agent.ask_agent(prompt, chat_history=prior_history)
                answer = response.answer
            except Exception as exc:  # noqa: BLE001
                answer = (
                    f"Unable to complete the database query: {exc}\n\n"
                    f"Please confirm Ollama is running with `{OLLAMA_MODEL}`."
                )
        st.markdown(answer)

    session_store.add_message(st.session_state, "assistant", answer)


def main() -> None:
    """Entry point for the Streamlit chatbot application."""
    session_id = session_store.ensure_session(st.session_state)

    db_status = database.verify_database()
    ollama_status = ollama_utils.check_ollama_status()

    _render_sidebar(session_id, db_status, ollama_status)

    st.title("AI Agent with MCP and Streamlit GUI")
    st.caption(
        "Ask natural-language questions about the MovieLens 25M SQLite database "
        f"using LangChain, FastMCP, and local Ollama (`{OLLAMA_MODEL}`)."
    )

    if not db_status["ok"]:
        st.error(
            f"MovieLens database verification failed: {db_status['error']}\n\n"
            f"Expected database path: `{db_status['db_path']}`"
        )
        return

    if not ollama_status["ok"]:
        st.error(ollama_status["error"])
        st.code(ollama_status["install_instructions"], language="bash")
        return

    for message in session_store.get_messages(st.session_state):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    pending_prompt = st.session_state.pop("pending_prompt", None)
    user_input = st.chat_input("Ask a question about MovieLens movies or ratings...")
    prompt = pending_prompt or user_input

    if prompt and prompt.strip():
        _handle_user_prompt(prompt.strip())


if __name__ == "__main__":
    main()
