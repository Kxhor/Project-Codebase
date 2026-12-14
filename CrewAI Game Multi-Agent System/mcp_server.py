"""FastMCP server exposing SQLite game search tools over Model Context Protocol."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from config import DB_PATH, DEFAULT_SEARCH_LIMIT
from database import GameDatabase

# Keep stdout clean for MCP stdio JSON-RPC framing; send all logs to stderr.
logging.basicConfig(
    level=logging.WARNING,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

mcp = FastMCP(
    name="GameDatabaseMCPServer",
    instructions=(
        "Provides read-only search access to the local SQLite game database "
        "built from the public RAWG Video Games Dataset."
    ),
)


def _get_database() -> GameDatabase:
    configured_path = os.environ.get("GAME_DB_PATH", str(DB_PATH))
    return GameDatabase(db_path=Path(configured_path))


@mcp.tool(
    name="search_games",
    description=(
        "Search the SQLite game database by game title. "
        "Returns structured JSON with status, query, match_count, total_matches, "
        "dataset source metadata, and matching game records."
    ),
)
def search_games(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict[str, Any]:
    """Query the SQLite game database for games matching the provided title query."""
    try:
        db = _get_database()
        return db.search_games(query=query, limit=limit)
    except Exception as exc:
        return {
            "status": "error",
            "error": f"Unexpected MCP server error during search_games: {exc}",
            "query": "" if query is None else str(query),
            "normalized_query": "",
            "match_count": 0,
            "total_matches": 0,
            "records": [],
        }


def run_server() -> None:
    """Start the FastMCP server over stdio transport."""
    try:
        mcp.run(transport="stdio", show_banner=False)
    except TypeError:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    run_server()
