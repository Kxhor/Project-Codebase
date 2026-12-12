"""Regression tests for compound queries, schema validation, grounding, and Streamlit workflow."""

from __future__ import annotations

import re
import sqlite3
import urllib.request
from pathlib import Path

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from streamlit.testing.v1 import AppTest

from agent import (
    MCP_SERVER_NAME,
    ToolInvocation,
    _build_system_prompt,
    _classify_tool_output,
    _detect_requested_intents,
    _format_grounded_tool_response,
    _is_answer_grounded,
    _parse_tool_output,
    _recover_failed_tool_calls,
    _sanitize_args_for_schema,
    ask_agent,
    build_mcp_server_config,
)
from config import DEFAULT_OLLAMA_BASE_URL, EXAMPLE_QUERIES, PROJECT_DIR


def _ollama_is_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{DEFAULT_OLLAMA_BASE_URL}/api/tags", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _query_shared_ground_truth(shared_db_path: Path) -> dict[str, object]:
    """Read live SQLite ground-truth values (never hardcoded)."""
    conn = sqlite3.connect(f"{shared_db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        total_movies = int(conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0])
        total_ratings = int(conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0])
        comedy_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM movies WHERE ('|' || lower(genres) || '|') LIKE '%|comedy|%'"
            ).fetchone()[0]
        )
        batman_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM movies WHERE lower(title) LIKE '%batman%'"
            ).fetchone()[0]
        )
        fg_avg = float(
            conn.execute(
                """
                SELECT AVG(r.rating)
                FROM movies m JOIN ratings r ON m.movie_id = r.movie_id
                WHERE m.title = 'Forrest Gump (1994)'
                """
            ).fetchone()[0]
        )
        ts_count = int(
            conn.execute(
                """
                SELECT COUNT(r.rating)
                FROM movies m JOIN ratings r ON m.movie_id = r.movie_id
                WHERE m.title = 'Toy Story (1995)'
                """
            ).fetchone()[0]
        )
    finally:
        conn.close()

    return {
        "total_movies": total_movies,
        "total_ratings": total_ratings,
        "comedy_count": comedy_count,
        "batman_count": batman_count,
        "fg_avg": fg_avg,
        "ts_count": ts_count,
    }


def test_grounding_validator_rejects_hallucinated_numbers():
    rating_call = ToolInvocation(
        name="get_rating_count",
        args={},
        output={"status": "ok", "total_ratings": 25000095},
    )
    assert not _is_answer_grounded("There are 22,444,778 ratings.", [rating_call])
    assert _is_answer_grounded("There are 25,000,095 ratings.", [rating_call])

    genre_call = ToolInvocation(
        name="get_genre_count",
        args={"genre": "Comedy"},
        output={"status": "ok", "genre": "Comedy", "movie_count": 16870},
    )
    assert not _is_answer_grounded("There are 1,234 comedy movies.", [genre_call])
    assert _is_answer_grounded("There are 16,870 comedy movies.", [genre_call])

    dist_call = ToolInvocation(
        name="get_rating_distribution",
        args={"movie_title": "Toy Story"},
        output={
            "status": "ok",
            "scope": "movie",
            "movie": {"movie_id": 1, "title": "Toy Story (1995)", "genres": "Animation"},
            "total_ratings": 57309,
            "distribution": [
                {"rating": 0.5, "count": 406, "percentage": 0.71, "percentage_label": "0.71%"},
            ],
        },
    )
    assert not _is_answer_grounded(
        "Toy Story (1995) has 1,234 ratings: 0.5 -> 406 (7.1%).", [dist_call]
    )
    assert not _is_answer_grounded(
        "Toy Story (1995) has 57,309 ratings: 0.5 -> 406 (7.1%).", [dist_call]
    )
    assert _is_answer_grounded(
        "Toy Story (1995) has 57,309 ratings: 0.5 -> 406 (0.71%).", [dist_call]
    )


def test_grounding_validator_rejects_fabricated_search_ratings():
    search_call = ToolInvocation(
        name="search_movies",
        args={"query": "Batman"},
        output={
            "status": "ok",
            "query": "Batman",
            "total_matches": 34,
            "returned": 1,
            "movies": [{"movie_id": 592, "title": "Batman (1989)", "genres": "Action"}],
        },
    )
    assert not _is_answer_grounded(
        "Found 34 movies: Batman (1989) - Rating: 4.5/5", [search_call]
    )
    assert not _is_answer_grounded(
        "Here are 2 movies: Batman (1989)", [search_call]
    )
    formatted = _format_grounded_tool_response([search_call])
    assert "34" in formatted
    assert "Batman (1989)" in formatted
    assert _is_answer_grounded(formatted, [search_call])


def test_failed_validation_tool_never_produces_fabricated_or_reused_numbers():
    """Regression test D: invalid MCP tool arguments must never reuse another tool's count."""
    validation_err = (
        "1 validation error for call[get_rating_count]\nquery\n  "
        "Unexpected keyword argument [type=unexpected_keyword_argument]"
    )
    succeeded, error = _classify_tool_output(validation_err)
    assert not succeeded
    assert error and "validation error" in error.lower()

    failed_rating = ToolInvocation(
        name="get_rating_count",
        args={"query": "Batman"},
        output=validation_err,
        succeeded=False,
        error=error,
    )
    ok_search = ToolInvocation(
        name="search_movies",
        args={"query": "Batman"},
        output={
            "status": "ok",
            "query": "Batman",
            "total_matches": 34,
            "returned": 1,
            "movies": [{"movie_id": 592, "title": "Batman (1989)", "genres": "Action"}],
        },
        succeeded=True,
    )

    question = "How many ratings are available? Search for movies containing the word Batman."
    # LLM erroneously reuses 34 as the rating count when get_rating_count failed.
    bad_answer = "There are 34 ratings available. Matching movies: Batman (1989)."
    assert not _is_answer_grounded(bad_answer, [failed_rating, ok_search], question=question)

    # Fallback formatting explicitly reports the failure and does not fabricate a rating count.
    formatted = _format_grounded_tool_response([failed_rating, ok_search])
    assert "get_rating_count" in formatted
    assert "failed" in formatted.lower()
    assert "34 ratings" not in formatted.lower()
    assert "Batman (1989)" in formatted


def test_cross_tool_number_contamination_rejected():
    """When both tools succeed, misattributing search count as rating count must fail grounding."""
    ok_rating = ToolInvocation(
        name="get_rating_count",
        args={},
        output={"status": "ok", "total_ratings": 25000095},
        succeeded=True,
    )
    ok_search = ToolInvocation(
        name="search_movies",
        args={"query": "Batman"},
        output={
            "status": "ok",
            "query": "Batman",
            "total_matches": 34,
            "returned": 1,
            "movies": [{"movie_id": 592, "title": "Batman (1989)", "genres": "Action"}],
        },
        succeeded=True,
    )
    question = "How many ratings are available? Search for movies containing the word Batman."
    contaminated = (
        "There are 34 ratings available (25,000,095). "
        "Found 34 Batman movies: Batman (1989)."
    )
    assert not _is_answer_grounded(contaminated, [ok_rating, ok_search], question=question)

    clean = _format_grounded_tool_response([ok_rating, ok_search])
    assert _is_answer_grounded(clean, [ok_rating, ok_search], question=question)


def test_sanitize_args_for_schema_handles_zero_arg_and_required_params():
    zero_arg_schema = {"type": "object", "properties": {}, "additionalProperties": False}
    sanitized, valid = _sanitize_args_for_schema({"query": "Batman"}, zero_arg_schema)
    assert sanitized == {}
    assert valid is True

    search_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    }
    sanitized, valid = _sanitize_args_for_schema({"title": "Batman", "limit": "10", "extra": 1}, search_schema)
    assert sanitized == {"query": "Batman", "limit": 10}
    assert valid is True

    sanitized_missing, valid_missing = _sanitize_args_for_schema({}, search_schema)
    assert valid_missing is False
    assert sanitized_missing == {}


def test_detect_requested_intents_for_compound_query():
    intents = _detect_requested_intents(
        "How many ratings are available? Search for movies containing the word Batman."
    )
    assert "get_rating_count" in intents
    assert "search_movies" in intents


@pytest.mark.asyncio
async def test_invalid_tool_args_retried_and_unrecoverable_reported_via_mcp(sample_db_path: Path):
    """Verify invalid zero-arg calls recover via MCP retry while missing required args stay failed."""
    client = MultiServerMCPClient(build_mcp_server_config(db_path=sample_db_path))
    async with client.session(MCP_SERVER_NAME) as session:
        tools = await load_mcp_tools(session)
        tools_by_name = {t.name: t for t in tools}

        # 1. Deliberately reproduce the exact Pydantic validation failure on get_rating_count.
        raw_bad = await tools_by_name["get_rating_count"].ainvoke({"query": "Batman"})
        parsed_bad = _parse_tool_output(raw_bad)
        ok_bad, err_bad = _classify_tool_output(parsed_bad)
        assert not ok_bad
        assert err_bad and "validation error" in err_bad.lower()

        failed_call = ToolInvocation(
            name="get_rating_count",
            args={"query": "Batman"},
            output=parsed_bad,
            succeeded=False,
            error=err_bad,
        )

        # 2. Recover via schema-guided MCP retry -> executes get_rating_count({}) on FastMCP server.
        recovered, any_recovered = await _recover_failed_tool_calls([failed_call], tools_by_name)
        assert any_recovered is True
        assert len(recovered) == 1
        assert recovered[0].succeeded is True
        assert recovered[0].args == {}
        assert recovered[0].output == {"status": "ok", "total_ratings": 12}

        # 3. Unrecoverable missing required parameter on search_movies({}) stays explicitly failed.
        raw_missing = await tools_by_name["search_movies"].ainvoke({})
        parsed_missing = _parse_tool_output(raw_missing)
        ok_missing, err_missing = _classify_tool_output(parsed_missing)
        assert not ok_missing

        unrecoverable = ToolInvocation(
            name="search_movies",
            args={},
            output=parsed_missing,
            succeeded=False,
            error=err_missing,
        )
        still_failed, recovered_flag = await _recover_failed_tool_calls(
            [unrecoverable], tools_by_name
        )
        assert recovered_flag is False
        assert still_failed[0].succeeded is False
        formatted = _format_grounded_tool_response(still_failed)
        assert "failed" in formatted.lower()


def test_build_system_prompt_keeps_context_read_only():
    prompt = _build_system_prompt(
        [
            {"role": "user", "content": "How many movies are in the database?"},
            {"role": "assistant", "content": "There are 62,423 movies."},
        ],
        max_history_messages=4,
    )
    assert "MUST still call an MCP tool" in prompt
    assert "How many movies are in the database?" in prompt


@pytest.mark.asyncio
async def test_live_compound_and_standalone_queries_with_ollama(shared_db_path: Path | None):
    """Regression tests A, B, and C against real shared_data/movielens.db + local Ollama."""
    if shared_db_path is None:
        pytest.skip("Shared database ../shared_data/movielens.db is not accessible.")
    if not _ollama_is_reachable():
        pytest.skip("Local Ollama server is not reachable.")

    gt = _query_shared_ground_truth(shared_db_path)
    expected_ratings = int(gt["total_ratings"])
    expected_batman = int(gt["batman_count"])

    # A. Compound query: ratings count + Batman search in one message.
    compound_q = "How many ratings are available? Search for movies containing the word Batman."
    compound_resp = await ask_agent(compound_q, db_path=shared_db_path)

    invoked_by_name = {c.name: c for c in compound_resp.tool_invocations if c.succeeded}
    assert "get_rating_count" in invoked_by_name
    assert "search_movies" in invoked_by_name
    assert invoked_by_name["get_rating_count"].args == {}
    assert invoked_by_name["get_rating_count"].output["total_ratings"] == expected_ratings
    assert invoked_by_name["search_movies"].output["total_matches"] == expected_batman
    assert invoked_by_name["search_movies"].output["returned"] == 10

    assert f"{expected_ratings:,}" in compound_resp.answer or str(expected_ratings) in compound_resp.answer
    assert str(expected_batman) in compound_resp.answer
    assert not re.search(rf"\b{expected_batman}\s+ratings\b", compound_resp.answer, flags=re.IGNORECASE)
    for movie in invoked_by_name["search_movies"].output["movies"]:
        assert movie["title"].lower() in compound_resp.answer.lower()

    # B. Standalone rating-count query.
    rating_resp = await ask_agent("How many ratings are available?", db_path=shared_db_path)
    assert any(c.name == "get_rating_count" and c.succeeded and c.args == {} for c in rating_resp.tool_invocations)
    assert f"{expected_ratings:,}" in rating_resp.answer or str(expected_ratings) in rating_resp.answer

    # C. Standalone Batman search.
    batman_resp = await ask_agent("Search for movies containing the word Batman.", db_path=shared_db_path)
    batman_calls = [c for c in batman_resp.tool_invocations if c.name == "search_movies" and c.succeeded]
    assert batman_calls
    assert batman_calls[0].output["total_matches"] == expected_batman
    assert batman_calls[0].output["returned"] == 10
    assert str(expected_batman) in batman_resp.answer


def test_streamlit_multi_turn_workflow_against_shared_database(shared_db_path: Path | None):
    """End-to-end regression test driving all 6 queries sequentially inside one Streamlit session."""
    if shared_db_path is None:
        pytest.skip("Shared database ../shared_data/movielens.db is not accessible.")
    if not _ollama_is_reachable():
        pytest.skip("Local Ollama server is not reachable.")

    gt = _query_shared_ground_truth(shared_db_path)
    expected_movies = int(gt["total_movies"])
    expected_ratings = int(gt["total_ratings"])
    expected_comedy = int(gt["comedy_count"])
    expected_batman = int(gt["batman_count"])
    fg_avg = float(gt["fg_avg"])
    ts_count = int(gt["ts_count"])

    at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, at.exception

    # Execute all 6 example queries sequentially in the SAME Streamlit session.
    for query in EXAMPLE_QUERIES:
        at.chat_input[0].set_value(query).run()
        assert not at.exception, at.exception

    messages = at.session_state["messages"]
    assert len(messages) == len(EXAMPLE_QUERIES) * 2

    assistant_msgs = [m for m in messages if m["role"] == "assistant"]
    assert len(assistant_msgs) == 6

    # Every single turn MUST have invoked at least one real MCP tool successfully.
    for idx, msg in enumerate(assistant_msgs):
        assert msg["tool_invocations"], f"Turn {idx + 1} skipped MCP tool invocation!"
        assert all(c.get("succeeded", True) for c in msg["tool_invocations"])

    # Verify exact grounded numbers across all 6 turns.
    assert f"{expected_movies:,}" in assistant_msgs[0]["content"] or str(expected_movies) in assistant_msgs[0]["content"]
    assert str(expected_batman) in assistant_msgs[1]["content"]
    assert "batman" in assistant_msgs[1]["content"].lower()
    assert f"{expected_ratings:,}" in assistant_msgs[2]["content"] or str(expected_ratings) in assistant_msgs[2]["content"]
    assert f"{fg_avg:.3f}" in assistant_msgs[3]["content"]
    assert f"{ts_count:,}" in assistant_msgs[4]["content"] or str(ts_count) in assistant_msgs[4]["content"]
    assert f"{expected_comedy:,}" in assistant_msgs[5]["content"] or str(expected_comedy) in assistant_msgs[5]["content"]
