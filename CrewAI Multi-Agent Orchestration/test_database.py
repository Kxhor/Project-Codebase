"""Database connectivity, read-only enforcement, and MovieLens movie-count tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from config import DEFAULT_DB_PATH, check_ollama_status
from database import (
    DatabaseUnavailableError,
    MovieLensDatabase,
    UnsafeSQLError,
    validate_readonly_sql,
)
from tools import (
    CountMoviesByGenreTool,
    CountMoviesTool,
    GetDatabaseSchemaTool,
    RunReadOnlySQLTool,
    SearchMoviesTool,
    create_movielens_tools,
)


def test_shared_database_exists_and_connects_readonly() -> None:
    """Verify the shared MovieLens 25M SQLite database is reachable in read-only mode."""
    db = MovieLensDatabase(DEFAULT_DB_PATH)
    info = db.verify_connection()

    assert info["connected"] is True
    assert info["read_only"] is True
    assert "movies" in info["tables"]
    assert "title" in info["movies_columns"]
    assert "genres" in info["movies_columns"]


def test_movie_count_verification_from_sqlite() -> None:
    """Verify the actual movie count retrieved dynamically from the movies table."""
    db = MovieLensDatabase(DEFAULT_DB_PATH)
    count_direct = db.get_movie_count()
    sql_result = db.execute_readonly_sql("SELECT COUNT(*) AS total_movies FROM movies")

    assert isinstance(count_direct, int)
    assert count_direct == sql_result["rows"][0]["total_movies"]
    # Official MovieLens 25M movies.csv contains 62,423 movies.
    assert count_direct == 62423


def test_sqlite_engine_enforces_readonly_connection() -> None:
    """Ensure SQLite itself rejects any write attempt on the opened connection."""
    db = MovieLensDatabase(DEFAULT_DB_PATH)
    with db.connect() as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO movies (movie_id, title, genres) VALUES (999999999, 'Test', 'Test')"
            )


@pytest.mark.parametrize(
    "unsafe_query",
    [
        "",
        "   ",
        "DELETE FROM movies",
        "DROP TABLE movies",
        "UPDATE movies SET title = 'x'",
        "INSERT INTO movies VALUES (1, 'x', 'y')",
        "PRAGMA writable_schema = ON",
        "SELECT COUNT(*) FROM movies; DROP TABLE movies",
        "SELECT * FROM movies -- comment",
        "SELECT * FROM movies /* block comment */",
    ],
)
def test_validate_readonly_sql_blocks_unsafe_statements(unsafe_query: str) -> None:
    """Ensure SQL validator blocks write statements, PRAGMAs, comments, and multi-statements."""
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(unsafe_query)


def test_missing_database_gives_setup_instructions(tmp_path: Path) -> None:
    """Verify missing database raises a helpful error pointing to the shared setup script."""
    missing_path = tmp_path / "nonexistent_movielens.db"
    db = MovieLensDatabase(missing_path)

    with pytest.raises(DatabaseUnavailableError) as exc_info:
        db.verify_connection()

    message = str(exc_info.value)
    assert "setup_movielens_db.py" in message
    assert "movielens.db" in message


def test_crewai_tools_execute_against_real_database() -> None:
    """Verify all reusable CrewAI SQLite tools return valid real database results."""
    db = MovieLensDatabase(DEFAULT_DB_PATH)
    tools = create_movielens_tools(db)
    assert len(tools) == 5

    count_tool = CountMoviesTool(db=db)
    count_payload = json.loads(count_tool._run())
    assert count_payload["movie_count"] == db.get_movie_count()
    assert count_payload["movie_count"] == 62423

    genre_tool = CountMoviesByGenreTool(db=db)
    genre_payload = json.loads(genre_tool._run(genre="Comedy"))
    assert genre_payload["movie_count"] == db.count_movies_by_genre("Comedy")
    assert genre_payload["movie_count"] > 0

    schema_tool = GetDatabaseSchemaTool(db=db)
    schema_payload = json.loads(schema_tool._run())
    assert "movies" in schema_payload["tables"]

    search_tool = SearchMoviesTool(db=db)
    search_payload = json.loads(search_tool._run(title="Toy Story", limit=5))
    assert search_payload["returned_count"] >= 1
    assert any("Toy Story" in m["title"] for m in search_payload["movies"])

    sql_tool = RunReadOnlySQLTool(db=db)
    sql_payload = json.loads(
        sql_tool._run(sql="SELECT COUNT(*) AS total FROM movies")
    )
    assert sql_payload["rows"][0]["total"] == 62423

    blocked_payload = json.loads(sql_tool._run(sql="DELETE FROM movies"))
    assert "error" in blocked_payload
    assert "Blocked unsafe SQL" in blocked_payload["error"]


def test_ollama_status_handles_unreachable_endpoint() -> None:
    """Ensure Ollama preflight check cleanly reports an unreachable server."""
    status = check_ollama_status(
        base_url="http://127.0.0.1:19999",
        model="qwen2.5:1.5b",
        timeout=0.5,
    )
    assert status.running is False
    assert status.model_available is False
    assert status.error is not None
    assert "ollama serve" in status.error
