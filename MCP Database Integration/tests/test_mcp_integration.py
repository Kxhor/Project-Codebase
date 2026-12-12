"""Integration tests for MultiServerMCPClient connectivity, tool discovery, and live queries."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from agent import MCP_SERVER_NAME, _parse_tool_output, build_mcp_server_config

EXPECTED_TOOLS = {
    "search_movies",
    "get_movie_count",
    "get_rating_count",
    "get_average_rating",
    "get_rating_distribution",
    "get_genre_count",
}


async def _invoke_tool(
    tools_by_name: dict[str, Any], name: str, args: dict[str, Any]
) -> dict[str, Any]:
    raw = await tools_by_name[name].ainvoke(args)
    parsed = _parse_tool_output(raw)
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    assert isinstance(parsed, dict), f"Expected JSON dict from {name}, got: {type(parsed)}"
    return parsed


@pytest.mark.asyncio
async def test_mcp_client_tool_discovery_and_execution(sample_db_path: Path):
    """Connect to FastMCP server via MultiServerMCPClient and exercise all 6 tools."""
    client = MultiServerMCPClient(build_mcp_server_config(db_path=sample_db_path))

    async with client.session(MCP_SERVER_NAME) as session:
        tools = await load_mcp_tools(session)
        tools_by_name = {tool.name: tool for tool in tools}

        assert set(tools_by_name.keys()) == EXPECTED_TOOLS
        for tool in tools:
            assert tool.description, f"Tool {tool.name} is missing a description"

        movie_count = await _invoke_tool(tools_by_name, "get_movie_count", {})
        assert movie_count == {"status": "ok", "total_movies": 6}

        rating_count = await _invoke_tool(tools_by_name, "get_rating_count", {})
        assert rating_count == {"status": "ok", "total_ratings": 12}

        batman = await _invoke_tool(
            tools_by_name, "search_movies", {"query": "Batman", "limit": 5}
        )
        assert batman["status"] == "ok"
        assert batman["total_matches"] == 2

        avg = await _invoke_tool(
            tools_by_name, "get_average_rating", {"movie_title": "Forrest Gump"}
        )
        assert avg["status"] == "ok"
        assert avg["movie"]["title"] == "Forrest Gump (1994)"
        assert avg["average_rating"] == pytest.approx(4.25)

        dist = await _invoke_tool(
            tools_by_name, "get_rating_distribution", {"movie_title": "Toy Story"}
        )
        assert dist["status"] == "ok"
        assert dist["movie"]["title"] == "Toy Story (1995)"
        assert dist["total_ratings"] == 5

        comedy = await _invoke_tool(
            tools_by_name, "get_genre_count", {"genre": "Comedy"}
        )
        assert comedy["status"] == "ok"
        assert comedy["movie_count"] == 3


@pytest.mark.asyncio
async def test_shared_movielens_database_queries_via_mcp(shared_db_path: Path | None):
    """Regression test: verify all 6 MCP tools against the real shared MovieLens 25M DB."""
    if shared_db_path is None:
        pytest.skip(
            "Shared database ../shared_data/movielens.db is not accessible in this environment."
        )

    # Compute ground-truth directly from SQLite in read-only mode (never hardcoded).
    conn = sqlite3.connect(f"{shared_db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        expected_movies = int(conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0])
        expected_ratings = int(conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0])
        expected_comedy = int(
            conn.execute(
                "SELECT COUNT(*) FROM movies WHERE ('|' || lower(genres) || '|') LIKE '%|comedy|%'"
            ).fetchone()[0]
        )
        expected_batman = int(
            conn.execute(
                "SELECT COUNT(*) FROM movies WHERE lower(title) LIKE '%batman%'"
            ).fetchone()[0]
        )
        fg_row = conn.execute(
            """
            SELECT COUNT(r.rating), AVG(r.rating)
            FROM movies m
            JOIN ratings r ON m.movie_id = r.movie_id
            WHERE m.title = 'Forrest Gump (1994)'
            """
        ).fetchone()
        expected_fg_count = int(fg_row[0])
        expected_fg_avg = round(float(fg_row[1]), 4)

        ts_rows = conn.execute(
            """
            SELECT r.rating, COUNT(*)
            FROM movies m
            JOIN ratings r ON m.movie_id = r.movie_id
            WHERE m.title = 'Toy Story (1995)'
            GROUP BY r.rating
            ORDER BY r.rating ASC
            """
        ).fetchall()
        expected_ts_dist = {float(r[0]): int(r[1]) for r in ts_rows}
        expected_ts_total = sum(expected_ts_dist.values())
    finally:
        conn.close()

    client = MultiServerMCPClient(build_mcp_server_config(db_path=shared_db_path))
    async with client.session(MCP_SERVER_NAME) as session:
        tools = await load_mcp_tools(session)
        tools_by_name = {tool.name: tool for tool in tools}
        assert set(tools_by_name.keys()) == EXPECTED_TOOLS

        # 1. get_movie_count
        movie_count = await _invoke_tool(tools_by_name, "get_movie_count", {})
        assert movie_count == {"status": "ok", "total_movies": expected_movies}

        # 2. get_rating_count
        rating_count = await _invoke_tool(tools_by_name, "get_rating_count", {})
        assert rating_count == {"status": "ok", "total_ratings": expected_ratings}

        # 3. search_movies (Batman)
        batman = await _invoke_tool(
            tools_by_name, "search_movies", {"query": "Batman", "limit": 10}
        )
        assert batman["status"] == "ok"
        assert batman["total_matches"] == expected_batman
        assert batman["returned"] == min(10, expected_batman)
        assert all("batman" in m["title"].lower() for m in batman["movies"])

        batman_all = await _invoke_tool(
            tools_by_name, "search_movies", {"query": "Batman", "limit": 50}
        )
        assert batman_all["total_matches"] == expected_batman
        assert batman_all["returned"] == expected_batman

        # 4. get_average_rating (Forrest Gump)
        forrest = await _invoke_tool(
            tools_by_name, "get_average_rating", {"movie_title": "Forrest Gump"}
        )
        assert forrest["status"] == "ok"
        assert forrest["movie"]["title"] == "Forrest Gump (1994)"
        assert forrest["rating_count"] == expected_fg_count
        assert forrest["average_rating"] == pytest.approx(expected_fg_avg, abs=1e-4)

        # 5. get_rating_distribution (Toy Story + full database)
        toy_story = await _invoke_tool(
            tools_by_name, "get_rating_distribution", {"movie_title": "Toy Story"}
        )
        assert toy_story["status"] == "ok"
        assert toy_story["scope"] == "movie"
        assert toy_story["movie"]["title"] == "Toy Story (1995)"
        assert toy_story["total_ratings"] == expected_ts_total
        actual_ts_dist = {
            float(item["rating"]): int(item["count"]) for item in toy_story["distribution"]
        }
        assert actual_ts_dist == expected_ts_dist

        db_dist = await _invoke_tool(tools_by_name, "get_rating_distribution", {})
        assert db_dist["status"] == "ok"
        assert db_dist["scope"] == "database"
        assert db_dist["total_ratings"] == expected_ratings

        # 6. get_genre_count (Comedy)
        comedy = await _invoke_tool(
            tools_by_name, "get_genre_count", {"genre": "Comedy"}
        )
        assert comedy["status"] == "ok"
        assert comedy["movie_count"] == expected_comedy
