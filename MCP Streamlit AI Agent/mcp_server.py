"""FastMCP server exposing read-only MovieLens 25M SQLite database tools."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

import database

mcp = FastMCP(
    name="movielens-database",
    instructions=(
        "Read-only MovieLens 25M SQLite query tools. Use these tools to look up "
        "movies, total movie counts, total rating counts, genre counts, per-movie "
        "rating counts, average ratings, and rating distributions."
    ),
)


def _to_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)


@mcp.tool()
def search_movies_by_title(title: str, limit: int = 10) -> str:
    """Search for movies in the MovieLens database by title (case-insensitive).

    Args:
        title: Full or partial movie title to search for (for example, "Toy Story").
        limit: Maximum number of movies to return (1 to 50, default 10).
    """
    try:
        return _to_json(database.search_movies_by_title(title=title, limit=limit))
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


@mcp.tool()
def get_total_movie_count() -> str:
    """Get the exact total number of movies stored in the MovieLens database.

    Takes NO arguments.
    """
    try:
        return _to_json(database.get_total_movie_count())
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


@mcp.tool()
def get_total_rating_count() -> str:
    """Get the exact total number of ratings across the entire MovieLens database.

    Takes NO arguments. Use this for database-wide rating counts (not a single movie).
    """
    try:
        return _to_json(database.get_total_rating_count())
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


@mcp.tool()
def get_movie_count_by_genre(genre: str = "") -> str:
    """Get the exact number of movies in a specific genre, or counts for all genres.

    Args:
        genre: Genre name such as "Comedy", "Drama", "Action", or "Sci-Fi".
            Leave empty to retrieve counts across all genres.
    """
    try:
        return _to_json(database.get_movie_count_by_genre(genre=genre or None))
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


@mcp.tool()
def get_movie_rating_count(title: str) -> str:
    """Get the exact number of user ratings for a specific movie title.

    Args:
        title: Movie title such as "Forrest Gump" or "Toy Story".
    """
    try:
        return _to_json(database.get_movie_rating_count(title=title))
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


@mcp.tool()
def get_average_movie_rating(title: str) -> str:
    """Get the average rating, rating count, and min/max rating for a movie title.

    Args:
        title: Movie title such as "Forrest Gump" or "Toy Story".
    """
    try:
        return _to_json(database.get_average_movie_rating(title=title))
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


@mcp.tool()
def get_rating_distribution(title: str = "") -> str:
    """Retrieve the distribution of ratings (0.5 to 5.0 stars) with counts and percentages.

    Args:
        title: Optional movie title to get the rating breakdown for one movie.
            Leave empty to get the overall rating distribution across the entire database.
    """
    try:
        return _to_json(database.get_rating_distribution(title=title or None))
    except Exception as exc:  # noqa: BLE001
        return _to_json({"status": "error", "error": str(exc)})


if __name__ == "__main__":
    mcp.run(transport="stdio")
