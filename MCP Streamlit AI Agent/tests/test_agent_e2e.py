"""End-to-end tests for Ollama availability and the LangChain + MCP + Qwen2.5 1.5B agent."""

from __future__ import annotations

import re

import pytest

import agent
import ollama_utils


def _contains_number(text: str, expected: int) -> bool:
    """Return True if text contains the integer with or without thousand separators."""
    plain = str(expected)
    formatted = f"{expected:,}"
    digits_only_tokens = re.findall(r"\d[\d,]*", text)
    normalized_tokens = {token.replace(",", "") for token in digits_only_tokens}
    return plain in normalized_tokens or formatted in text


def test_ollama_startup_check_reports_missing_model_instructions() -> None:
    status = ollama_utils.check_ollama_status(model_name="nonexistent-model-xyz:99b")
    assert status["ok"] is False
    assert "ollama pull nonexistent-model-xyz:99b" in status["pull_command"]
    assert "ollama serve" in status["install_instructions"]


def test_ollama_qwen25_model_available() -> None:
    status = ollama_utils.check_ollama_status()
    assert status["ok"] is True, (
        f"Ollama or qwen2.5:1.5b unavailable: {status['error']}\n"
        f"{status['install_instructions']}"
    )


@pytest.mark.parametrize(
    ("question", "expected_tool", "expected_number"),
    [
        ("How many movies are in the database?", "get_total_movie_count", 62_423),
        ("How many comedy movies are available?", "get_movie_count_by_genre", 16_870),
        ("How many ratings does Forrest Gump have?", "get_movie_rating_count", 81_491),
        ("How many ratings does Toy Story have?", "get_movie_rating_count", 57_309),
    ],
)
def test_agent_required_database_queries(
    question: str, expected_tool: str, expected_number: int
) -> None:
    response = agent.ask_agent(question)
    called_tools = [call["name"] for call in response.tool_calls]
    assert expected_tool in called_tools, (
        f"Expected tool '{expected_tool}' to be called for '{question}', "
        f"got {called_tools}. Answer: {response.answer}"
    )
    assert _contains_number(response.answer, expected_number), (
        f"Expected {expected_number:,} in answer for '{question}', got: {response.answer}"
    )
    assert not _contains_number(response.answer, 1_234), (
        f"Fabricated placeholder 1,234 appeared in answer: {response.answer}"
    )


def test_agent_six_turn_sequential_session_no_contamination() -> None:
    """Verify a 6-turn sequential session with live Ollama Qwen2.5 1.5B + FastMCP."""
    turns = [
        ("How many movies are in the database?", "get_total_movie_count", "62423", {"1234"}),
        (
            "How many comedy movies are available?",
            "get_movie_count_by_genre",
            "16870",
            {"1234", "62423"},
        ),
        (
            "How many ratings does Forrest Gump have?",
            "get_movie_rating_count",
            "81491",
            {"1234", "62423", "16870"},
        ),
        (
            "How many ratings does Toy Story have?",
            "get_movie_rating_count",
            "57309",
            {"1234", "62423", "16870", "81491"},
        ),
        (
            "How many total ratings are in the database?",
            "get_total_rating_count",
            "25000095",
            {"1234", "62423", "16870", "81491", "57309"},
        ),
        (
            "What is the average rating of Forrest Gump?",
            "get_average_movie_rating",
            "4.048",
            {"1234", "62423", "16870", "57309", "25000095"},
        ),
    ]

    history: list[dict[str, str]] = []
    for idx, (question, expected_tool, expected_fragment, forbidden_tokens) in enumerate(
        turns, start=1
    ):
        response = agent.ask_agent(question, chat_history=history)
        called_tools = [call["name"] for call in response.tool_calls if call.get("succeeded")]
        assert expected_tool in called_tools, (
            f"Turn {idx} ({question}): expected succeeded tool '{expected_tool}', "
            f"got {response.tool_calls}"
        )

        normalized = response.answer.replace(",", "")
        assert expected_fragment in normalized, (
            f"Turn {idx} ({question}): expected '{expected_fragment}' in: {response.answer}"
        )
        for bad in forbidden_tokens:
            assert bad not in normalized, (
                f"Turn {idx} ({question}): cross-turn or fabricated '{bad}' in: {response.answer}"
            )

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": response.answer})
