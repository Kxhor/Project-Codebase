"""Tests for multi-user Streamlit session isolation and conversation clearing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import agent
import ollama_utils
import session_store

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_session_store_isolation_and_clear() -> None:
    session_a: dict = {}
    session_b: dict = {}

    id_a = session_store.ensure_session(session_a)
    id_b = session_store.ensure_session(session_b)
    assert id_a != id_b

    session_store.add_message(session_a, "user", "How many movies are in the database?")
    session_store.add_message(session_a, "assistant", "There are 62,423 movies.")
    session_store.add_message(session_a, "user", "How many comedy movies are available?")
    session_store.add_message(session_a, "assistant", "There are 16,870 comedy movies.")

    session_store.add_message(session_b, "user", "How many ratings does Toy Story have?")
    session_store.add_message(session_b, "assistant", "Toy Story has 57,309 ratings.")

    msgs_a = session_store.get_messages(session_a)
    msgs_b = session_store.get_messages(session_b)

    assert len(msgs_a) == 4
    assert len(msgs_b) == 2
    assert all("Toy Story" not in m["content"] for m in msgs_a)
    assert all("62,423" not in m["content"] for m in msgs_b)

    # Clearing session A must leave session B completely untouched.
    session_store.clear_session(session_a)
    assert session_store.get_messages(session_a) == []
    assert len(session_store.get_messages(session_b)) == 2
    assert session_store.get_messages(session_b)[0]["content"] == (
        "How many ratings does Toy Story have?"
    )


def test_streamlit_multi_session_ui_isolation() -> None:
    """Simulate two independent browser sessions interacting with app.py concurrently."""
    fake_ollama_ok = {
        "ok": True,
        "ollama_running": True,
        "model_available": True,
        "model_name": "qwen2.5:1.5b",
        "base_url": "http://localhost:11434",
        "available_models": ["qwen2.5:1.5b"],
        "error": None,
        "pull_command": "ollama pull qwen2.5:1.5b",
        "install_instructions": "",
    }

    def fake_ask_agent(prompt: str, chat_history=None, **_kwargs) -> agent.AgentResponse:
        return agent.AgentResponse(
            answer=f"Answer for: {prompt} (history_len={len(chat_history or [])})",
            tool_calls=[],
        )

    with (
        patch.object(ollama_utils, "check_ollama_status", return_value=fake_ollama_ok),
        patch.object(agent, "ask_agent", side_effect=fake_ask_agent),
    ):
        session_a = AppTest.from_file(APP_PATH, default_timeout=15)
        session_b = AppTest.from_file(APP_PATH, default_timeout=15)

        session_a.run()
        session_b.run()
        assert not session_a.exception
        assert not session_b.exception
        assert session_a.session_state["session_id"] != session_b.session_state["session_id"]

        # Session A asks two questions.
        session_a.chat_input[0].set_value("How many movies are in the database?").run()
        session_a.chat_input[0].set_value("How many comedy movies are available?").run()

        # Session B independently asks a different question.
        session_b.chat_input[0].set_value("How many ratings does Forrest Gump have?").run()

        msgs_a = session_a.session_state["messages"]
        msgs_b = session_b.session_state["messages"]

        assert len(msgs_a) == 4
        assert len(msgs_b) == 2
        assert msgs_a[0]["content"] == "How many movies are in the database?"
        assert msgs_a[2]["content"] == "How many comedy movies are available?"
        assert "history_len=2" in msgs_a[3]["content"]
        assert msgs_b[0]["content"] == "How many ratings does Forrest Gump have?"
        assert "history_len=0" in msgs_b[1]["content"]

        # Confirm zero message leakage between sessions.
        assert all("Forrest Gump" not in m["content"] for m in msgs_a)
        assert all("comedy" not in m["content"].lower() for m in msgs_b)

        # Clear Session A via its sidebar button and verify Session B keeps its history.
        clear_btn_a = [
            btn for btn in session_a.sidebar.button if btn.label == "Clear Conversation"
        ][0]
        clear_btn_a.click().run()

        assert session_a.session_state["messages"] == []
        session_b.run()
        assert len(session_b.session_state["messages"]) == 2
        assert session_b.session_state["messages"][0]["content"] == (
            "How many ratings does Forrest Gump have?"
        )


def test_streamlit_four_consecutive_live_questions_in_one_session() -> None:
    """Run the exact 4-question screenshot sequence inside ONE live Streamlit session."""
    session = AppTest.from_file(APP_PATH, default_timeout=90)
    session.run()
    assert not session.exception

    sequence = [
        ("How many movies are in the database?", "62423", {"1234", "16870", "81491", "57309"}),
        ("How many comedy movies are available?", "16870", {"1234", "62423", "81491", "57309"}),
        ("How many ratings does Forrest Gump have?", "81491", {"1234", "62423", "16870", "57309"}),
        ("How many ratings does Toy Story have?", "57309", {"1234", "62423", "16870", "81491"}),
    ]

    for turn_idx, (question, expected_digits, forbidden_digits) in enumerate(sequence, start=1):
        session.chat_input[0].set_value(question).run()
        assert not session.exception

        messages = session.session_state["messages"]
        assert len(messages) == turn_idx * 2
        assert messages[-2]["role"] == "user"
        assert messages[-2]["content"] == question
        assert messages[-1]["role"] == "assistant"

        answer = messages[-1]["content"]
        normalized_answer = answer.replace(",", "")
        assert expected_digits in normalized_answer, (
            f"Turn {turn_idx} ({question}) expected {expected_digits}, got: {answer}"
        )
        for forbidden in forbidden_digits:
            assert forbidden not in normalized_answer, (
                f"Turn {turn_idx} ({question}) leaked/fabricated {forbidden}: {answer}"
            )
