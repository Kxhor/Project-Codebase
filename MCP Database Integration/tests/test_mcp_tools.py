"""Unit tests for all six FastMCP MovieLens SQLite database tools."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import mcp_server
from db import open_readonly_connection


def _call_tool(tool_obj, *args, **kwargs):
    """Invoke a FastMCP-decorated tool function across FastMCP 2.x/3.x."""
    fn = getattr(tool_obj, "fn", tool_obj)
    return fn(*args, **kwargs)


def test_search_movies_finds_batman_titles(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.search_movies, query="Batman", limit=10)

    assert result["status"] == "ok"
    assert result["total_matches"] == 2
    assert result["returned"] == 2
    titles = [m["title"] for m in result["movies"]]
    assert "Batman (1989)" in titles
    assert "Batman Returns (1992)" in titles


def test_search_movies_rejects_blank_query(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.search_movies, query="   ")

    assert result["status"] == "error"
    assert "non-empty" in result["error"]


def test_get_movie_count(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_movie_count)

    assert result == {"status": "ok", "total_movies": 6}


def test_get_rating_count(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_rating_count)

    assert result == {"status": "ok", "total_ratings": 12}


def test_get_average_rating_forrest_gump(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_average_rating, movie_title="Forrest Gump")

    assert result["status"] == "ok"
    assert result["movie"]["title"] == "Forrest Gump (1994)"
    assert result["rating_count"] == 4
    assert result["average_rating"] == pytest.approx(4.25)
    assert result["min_rating"] == pytest.approx(3.5)
    assert result["max_rating"] == pytest.approx(5.0)


def test_get_average_rating_not_found(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_average_rating, movie_title="Nonexistent Movie XYZ")

    assert result["status"] == "not_found"


def test_get_rating_distribution_for_movie(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_rating_distribution, movie_title="Toy Story")

    assert result["status"] == "ok"
    assert result["scope"] == "movie"
    assert result["movie"]["title"] == "Toy Story (1995)"
    assert result["total_ratings"] == 5
    counts_by_rating = {entry["rating"]: entry["count"] for entry in result["distribution"]}
    assert counts_by_rating == {3.0: 1, 4.0: 2, 5.0: 2}


def test_get_rating_distribution_for_database(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_rating_distribution, movie_title=None)

    assert result["status"] == "ok"
    assert result["scope"] == "database"
    assert result["total_ratings"] == 12
    assert sum(entry["count"] for entry in result["distribution"]) == 12


def test_get_genre_count_case_insensitive(monkeypatch: pytest.MonkeyPatch, sample_db_path: Path):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_genre_count, genre="comedy")

    assert result["status"] == "ok"
    assert result["movie_count"] == 3


def test_get_genre_count_unknown_genre_lists_available(
    monkeypatch: pytest.MonkeyPatch, sample_db_path: Path
):
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(sample_db_path))

    result = _call_tool(mcp_server.get_genre_count, genre="Western")

    assert result["status"] == "ok"
    assert result["movie_count"] == 0
    assert "Comedy" in result["available_genres"]


def test_readonly_connection_blocks_writes(sample_db_path: Path):
    with open_readonly_connection(sample_db_path) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO movies (movie_id, title, genres) VALUES (99999, 'Hack', 'Drama')"
            )


def test_missing_database_returns_instructions_and_does_not_create_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    missing_db = tmp_path / "does_not_exist.db"
    monkeypatch.setenv("MOVIELENS_DB_PATH", str(missing_db))

    result = _call_tool(mcp_server.get_movie_count)

    assert result["status"] == "error"
    assert "setup_movielens_db.py" in result["error"]
    assert not missing_db.exists()


def test_camelcase_schema_compatibility(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify tools also work with camelCase movieId/userId MovieLens columns."""
    camel_db = tmp_path / "camel_movielens.db"
    conn = sqlite3.connect(camel_db)
    try:
        conn.executescript(
            """
            CREATE TABLE movies (movieId INTEGER PRIMARY KEY, title TEXT, genres TEXT);
            CREATE TABLE ratings (userId INTEGER, movieId INTEGER, rating REAL, timestamp INTEGER);
            INSERT INTO movies VALUES (1, 'Toy Story (1995)', 'Animation|Comedy');
            INSERT INTO ratings VALUES (10, 1, 4.5, 123456);
            """
        )
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setenv("MOVIELENS_DB_PATH", str(camel_db))

    assert _call_tool(mcp_server.get_movie_count)["total_movies"] == 1
    assert _call_tool(mcp_server.get_rating_count)["total_ratings"] == 1
    avg = _call_tool(mcp_server.get_average_rating, movie_title="Toy Story")
    assert avg["status"] == "ok"
    assert avg["average_rating"] == pytest.approx(4.5)
