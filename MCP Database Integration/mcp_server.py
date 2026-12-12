"""FastMCP server exposing read-only SQLite tools for the MovieLens 25M database."""

from __future__ import annotations

import logging
import sys
from typing import Any

from fastmcp import FastMCP

from db import (
    query_average_rating,
    query_genre_count,
    query_movie_count,
    query_rating_count,
    query_rating_distribution,
    query_search_movies,
)

# Send all logging to stderr so stdout remains reserved for MCP JSON-RPC frames.
logging.basicConfig(
    level=logging.WARNING,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("movielens_mcp_server")

mcp = FastMCP(
    name="MovieLens Database MCP Server",
    instructions=(
        "Read-only Model Context Protocol server connected to the shared "
        "MovieLens 25M SQLite database. Use these tools to search movies, "
        "count movies or ratings, inspect average ratings and rating "
        "distributions, and count movies by genre."
    ),
)


def _handle_error(tool_name: str, exc: Exception) -> dict[str, Any]:
    logger.warning("Tool '%s' failed: %s", tool_name, exc)
    return {
        "status": "error",
        "tool": tool_name,
        "error": str(exc),
    }


@mcp.tool()
def search_movies(query: str, limit: int = 10) -> dict[str, Any]:
    """Search for movies in the MovieLens database whose title matches a query.

    Args:
        query: Title or keyword to search for (case-insensitive), e.g. 'Batman'.
        limit: Maximum number of matching movie records to return (1 to 50, default 10).

    Returns:
        Structured dictionary containing total_matches, returned count, and a list
        of matching movies with movie_id, title, genres, and genre_list.
    """
    try:
        return query_search_movies(query=query, limit=limit)
    except Exception as exc:
        return _handle_error("search_movies", exc)


@mcp.tool()
def get_movie_count() -> dict[str, Any]:
    """Return the total number of movies stored in the MovieLens database.

    Returns:
        Structured dictionary with status and total_movies integer count.
    """
    try:
        return query_movie_count()
    except Exception as exc:
        return _handle_error("get_movie_count", exc)


@mcp.tool()
def get_rating_count() -> dict[str, Any]:
    """Return the total number of user ratings stored in the MovieLens database.

    Returns:
        Structured dictionary with status and total_ratings integer count.
    """
    try:
        return query_rating_count()
    except Exception as exc:
        return _handle_error("get_rating_count", exc)


@mcp.tool()
def get_average_rating(movie_title: str) -> dict[str, Any]:
    """Calculate the average rating and summary rating statistics for a movie.

    Args:
        movie_title: Movie title with or without release year, e.g. 'Forrest Gump'
            or 'Forrest Gump (1994)'.

    Returns:
        Structured dictionary with matched movie metadata, rating_count,
        average_rating, min_rating, and max_rating.
    """
    try:
        return query_average_rating(movie_title=movie_title)
    except Exception as exc:
        return _handle_error("get_average_rating", exc)


@mcp.tool()
def get_rating_distribution(movie_title: str | None = None) -> dict[str, Any]:
    """Return the distribution of rating values for a movie or the entire database.

    Args:
        movie_title: Optional movie title (e.g. 'Toy Story'). If omitted or empty,
            computes the rating distribution across all ratings in the database.

    Returns:
        Structured dictionary with scope ('movie' or 'database'), total_ratings,
        optional matched movie metadata, and distribution entries containing
        rating, count, and percentage.
    """
    try:
        return query_rating_distribution(movie_title=movie_title)
    except Exception as exc:
        return _handle_error("get_rating_distribution", exc)


@mcp.tool()
def get_genre_count(genre: str) -> dict[str, Any]:
    """Return the number of movies belonging to a specified genre.

    Args:
        genre: Genre name (case-insensitive), e.g. 'Comedy', 'Action', 'Sci-Fi'.

    Returns:
        Structured dictionary with the requested genre and exact movie_count.
    """
    try:
        return query_genre_count(genre=genre)
    except Exception as exc:
        return _handle_error("get_genre_count", exc)


def main() -> None:
    """Start the FastMCP server over stdio transport."""
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
