"""Tests for FastMCP server tool registration and connectivity via MultiServerMCPClient."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import agent

EXPECTED_TOOL_NAMES = {
    "search_movies_by_title",
    "get_total_movie_count",
    "get_total_rating_count",
    "get_movie_count_by_genre",
    "get_movie_rating_count",
    "get_average_movie_rating",
    "get_rating_distribution",
}


def _parse_tool_output(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw
        )
        return json.loads(text)
    if isinstance(raw, dict):
        return raw
    raise AssertionError(f"Unexpected tool output type: {type(raw)} -> {raw!r}")


def test_mcp_tools_discovery_and_execution() -> None:
    async def _run() -> None:
        tools = await agent.load_mcp_tools()
        tools_by_name = {tool.name: tool for tool in tools}
        assert EXPECTED_TOOL_NAMES.issubset(tools_by_name.keys())

        total_payload = _parse_tool_output(
            await tools_by_name["get_total_movie_count"].ainvoke({})
        )
        assert total_payload["status"] == "ok"
        assert total_payload["total_movies"] == 62_423

        total_ratings_payload = _parse_tool_output(
            await tools_by_name["get_total_rating_count"].ainvoke({})
        )
        assert total_ratings_payload["status"] == "ok"
        assert total_ratings_payload["total_ratings"] == 25_000_095

        comedy_payload = _parse_tool_output(
            await tools_by_name["get_movie_count_by_genre"].ainvoke({"genre": "Comedy"})
        )
        assert comedy_payload["status"] == "ok"
        assert comedy_payload["movie_count"] == 16_870

        fg_payload = _parse_tool_output(
            await tools_by_name["get_movie_rating_count"].ainvoke(
                {"title": "Forrest Gump"}
            )
        )
        assert fg_payload["status"] == "ok"
        assert fg_payload["movies"][0]["title"] == "Forrest Gump (1994)"
        assert fg_payload["movies"][0]["rating_count"] == 81_491

        ts_payload = _parse_tool_output(
            await tools_by_name["get_movie_rating_count"].ainvoke(
                {"title": "Toy Story"}
            )
        )
        assert ts_payload["status"] == "ok"
        assert ts_payload["movies"][0]["title"] == "Toy Story (1995)"
        assert ts_payload["movies"][0]["rating_count"] == 57_309

        empty_title_payload = _parse_tool_output(
            await tools_by_name["get_movie_rating_count"].ainvoke({"title": "   "})
        )
        assert empty_title_payload["status"] == "error"

        search_payload = _parse_tool_output(
            await tools_by_name["search_movies_by_title"].ainvoke(
                {"title": "Toy Story", "limit": 5}
            )
        )
        assert search_payload["movies"][0]["title"] == "Toy Story (1995)"

        avg_payload = _parse_tool_output(
            await tools_by_name["get_average_movie_rating"].ainvoke(
                {"title": "Forrest Gump"}
            )
        )
        assert avg_payload["movies"][0]["rating_count"] == 81_491
        assert avg_payload["movies"][0]["average_rating"] is not None

        dist_payload = _parse_tool_output(
            await tools_by_name["get_rating_distribution"].ainvoke(
                {"title": "Toy Story"}
            )
        )
        assert dist_payload["total_ratings"] == 57_309

    asyncio.run(_run())
