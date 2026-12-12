"""Unit and integration tests for MCP schema sanitization, error rejection, and grounding."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

import agent


def test_sanitize_args_zero_arg_tool_strips_extra_arguments() -> None:
    zero_arg_schema = {"type": "object", "properties": {}}
    sanitized, is_valid = agent._sanitize_args_for_schema(
        {"query": "Toy Story", "extra": 123}, zero_arg_schema
    )
    assert sanitized == {}
    assert is_valid is True


def test_sanitize_args_maps_aliases_and_rejects_missing_required() -> None:
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }
    sanitized, is_valid = agent._sanitize_args_for_schema(
        {"movie_title": "Forrest Gump", "bogus": "ignored"}, schema
    )
    assert sanitized == {"title": "Forrest Gump"}
    assert is_valid is True

    empty_sanitized, empty_valid = agent._sanitize_args_for_schema(
        {"title": "   "}, schema
    )
    assert empty_sanitized == {"title": "   "}
    assert empty_valid is False


def test_classify_tool_output_rejects_errors_and_validation_failures() -> None:
    ok, err = agent._classify_tool_output({"status": "error", "error": "Empty title"})
    assert ok is False
    assert "Empty title" in (err or "")

    ok2, err2 = agent._classify_tool_output(
        "Validation error for get_movie_rating_count: Field required",
        msg_status="error",
    )
    assert ok2 is False
    assert err2

    ok3, _ = agent._classify_tool_output({"status": "ok", "total_movies": 62423})
    assert ok3 is True


def test_grounding_rejects_fabricated_placeholder_and_cross_turn_counts() -> None:
    comedy_call = [
        {
            "name": "get_movie_count_by_genre",
            "args": {"genre": "Comedy"},
            "output": {"status": "ok", "genre": "Comedy", "movie_count": 16870},
            "succeeded": True,
            "error": None,
            "retried_from_args": None,
        }
    ]
    # Fabricated placeholder count instead of real count -> rejected
    assert not agent._is_answer_grounded(
        "There are 1,234 comedy movies available.",
        comedy_call,
        question="How many comedy movies are available?",
    )
    # Cross-turn count contamination (e.g. previous turn's 62,423 mixed in) -> rejected
    assert not agent._is_answer_grounded(
        "Out of 62,423 movies, there are 16,870 comedy movies.",
        comedy_call,
        question="How many comedy movies are available?",
    )
    # Clean grounded answer -> accepted
    assert agent._is_answer_grounded(
        "There are 16,870 comedy movies available in the database.",
        comedy_call,
        question="How many comedy movies are available?",
    )


def test_grounding_rejects_failed_tool_calls_and_formats_clear_error() -> None:
    failed_call = [
        {
            "name": "get_movie_rating_count",
            "args": {"title": ""},
            "output": {"status": "error", "error": "Movie title must not be empty."},
            "succeeded": False,
            "error": "Movie title must not be empty.",
            "retried_from_args": None,
        }
    ]
    assert not agent._is_answer_grounded(
        "The movie has 1,234 ratings.",
        failed_call,
        question="How many ratings does it have?",
    )
    formatted = agent._format_grounded_tool_response(failed_call)
    assert "failed" in formatted.lower()
    assert "Movie title must not be empty." in formatted
    assert "1,234" not in formatted


def test_recover_failed_tool_calls_retries_with_sanitized_schema_args() -> None:
    async def _run() -> None:
        tools = await agent.load_mcp_tools()
        tools_by_name = {t.name: t for t in tools}

        failed_calls = [
            {
                "name": "get_total_movie_count",
                "args": {"unexpected": "bad"},
                "output": "Error executing tool: unexpected keyword argument",
                "succeeded": False,
                "error": "unexpected keyword argument",
                "retried_from_args": None,
            },
            {
                "name": "get_movie_rating_count",
                "args": {"movie_title": "Toy Story"},
                "output": "Validation error: title field required",
                "succeeded": False,
                "error": "title field required",
                "retried_from_args": None,
            },
        ]

        recovered, any_recovered = await agent._recover_failed_tool_calls(
            failed_calls, tools_by_name
        )
        assert any_recovered is True
        assert recovered[0]["succeeded"] is True
        assert recovered[0]["args"] == {}
        assert recovered[0]["output"]["total_movies"] == 62_423

        assert recovered[1]["succeeded"] is True
        assert recovered[1]["args"] == {"title": "Toy Story"}
        assert recovered[1]["output"]["movies"][0]["rating_count"] == 57_309

    asyncio.run(_run())


def test_no_tool_invocation_never_displays_fabricated_counts() -> None:
    """If an LLM skips MCP tools and returns fabricated prose (1,234), reject it."""
    fake_compiled = MagicMock()
    fake_compiled.ainvoke = AsyncMock(
        return_value={
            "messages": [
                HumanMessage(content="How many comedy movies are available?"),
                AIMessage(content="There are 1,234 comedy movies available."),
            ]
        }
    )

    with patch.object(agent, "create_agent", return_value=fake_compiled):
        resp = agent.ask_agent("How many comedy movies are available?")

    assert resp.tool_calls == []
    assert resp.grounded_fallback_used is True
    assert "1,234" not in resp.answer
    assert "no movielens mcp database tool was invoked" in resp.answer.lower()
