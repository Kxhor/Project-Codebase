"""Streamlit UI for querying the shared MovieLens 25M SQLite database via MCP + LangChain."""

from __future__ import annotations

import streamlit as st

from agent import AgentResponse, ask_agent_sync
from config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    EXAMPLE_QUERIES,
    get_db_path,
    get_missing_db_instructions,
)

st.set_page_config(
    page_title="MovieLens MCP Assistant",
    page_icon="🎬",
    layout="centered",
)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _render_tool_calls(tool_invocations: list[dict]) -> None:
    if not tool_invocations:
        return
    with st.expander(f"MCP Tool Calls ({len(tool_invocations)})", expanded=False):
        for idx, call in enumerate(tool_invocations, start=1):
            succeeded = call.get("succeeded", True)
            badge = "" if succeeded else " — failed"
            st.markdown(f"**{idx}. `{call['name']}`{badge}**")
            st.caption("Arguments")
            st.json(call.get("args", {}))
            st.caption("Database Result" if succeeded else "Error")
            output = call.get("output")
            if isinstance(output, (dict, list)):
                st.json(output)
            else:
                st.code(str(output))


def main() -> None:
    _init_session_state()

    st.title("Connect an Existing Database to MCP Using LangChain")
    st.caption(
        "Ask natural-language questions about the MovieLens 25M SQLite database "
        "through a FastMCP server, MultiServerMCPClient, LangChain, and local Ollama."
    )

    db_path = get_db_path()
    db_exists = db_path.is_file()

    with st.sidebar:
        st.header("Configuration")

        if db_exists:
            st.success("Shared MovieLens database connected (read-only)")
            st.code(str(db_path), language="text")
        else:
            st.error("Shared MovieLens database not found")
            st.code(str(db_path), language="text")

        model_name = st.text_input(
            "Ollama Model",
            value=DEFAULT_OLLAMA_MODEL,
            help="Local Ollama model supporting tool calling (default: qwen2.5:1.5b).",
        ).strip() or DEFAULT_OLLAMA_MODEL

        ollama_url = st.text_input(
            "Ollama Base URL",
            value=DEFAULT_OLLAMA_BASE_URL,
            help="URL of the locally running Ollama server.",
        ).strip() or DEFAULT_OLLAMA_BASE_URL

        st.divider()
        st.subheader("Example Queries")
        for idx, sample in enumerate(EXAMPLE_QUERIES):
            if st.button(sample, key=f"example_{idx}", use_container_width=True, disabled=not db_exists):
                st.session_state.pending_question = sample

        st.divider()
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

    if not db_exists:
        st.error("The shared MovieLens SQLite database is missing.")
        st.code(get_missing_db_instructions(db_path), language="text")
        st.stop()

    # Render conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("tool_invocations"):
                _render_tool_calls(message["tool_invocations"])

    user_input = st.chat_input("Ask a question about MovieLens movies or ratings...")
    question = st.session_state.pending_question or user_input
    if st.session_state.pending_question:
        st.session_state.pending_question = None

    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    history_for_agent = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Querying MovieLens MCP server via LangChain agent..."):
            try:
                response: AgentResponse = ask_agent_sync(
                    question,
                    chat_history=history_for_agent,
                    model_name=model_name,
                    ollama_base_url=ollama_url,
                    db_path=db_path,
                )
            except Exception as exc:
                error_msg = (
                    f"Unable to complete request: `{exc}`\n\n"
                    f"Make sure Ollama is running (`ollama serve`) and the model "
                    f"`{model_name}` is installed (`ollama pull {model_name}`)."
                )
                st.error(error_msg)
                st.session_state.messages.append({"role": "user", "content": question})
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "tool_invocations": []}
                )
                return

        serialized_calls = [
            {
                "name": c.name,
                "args": c.args,
                "output": c.output,
                "succeeded": c.succeeded,
                "error": c.error,
            }
            for c in response.tool_invocations
        ]
        st.markdown(response.answer)
        _render_tool_calls(serialized_calls)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "tool_invocations": serialized_calls,
        }
    )


if __name__ == "__main__":
    main()
