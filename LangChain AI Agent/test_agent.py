"""Verification test suite for MovieLens 25M SQLite database, SQL safety, and LangChain tools."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
import requests

from agent import DEFAULT_OLLAMA_MODEL, MovieLensAgent, check_ollama_status
from db_tools import (
    ReadOnlyMovieLensDB,
    SQLValidationError,
    create_movielens_tools,
    validate_readonly_sql,
)
from setup_database import get_database_counts, get_default_db_path, is_valid_database


@pytest.fixture(scope="module")
def shared_db() -> ReadOnlyMovieLensDB:
    db_path = get_default_db_path()
    assert db_path.is_file(), (
        f"Shared MovieLens database missing at {db_path}. Run 'python setup_database.py' first."
    )
    return ReadOnlyMovieLensDB(db_path)


# ----------------------------------------------------------------------
# 1. Database connectivity, schema, indexes, and live MovieLens counts
# ----------------------------------------------------------------------


def test_shared_database_exists_and_is_valid() -> None:
    db_path = get_default_db_path()
    assert is_valid_database(db_path)
    movie_count, rating_count = get_database_counts(db_path)
    # Official MovieLens 25M contains ~62,423 movies and ~25M ratings
    assert movie_count >= 60_000
    assert rating_count >= 24_000_000


def test_required_tables_and_indexes_exist(shared_db: ReadOnlyMovieLensDB) -> None:
    tables_res = shared_db.execute_query(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )
    table_names = {row["name"] for row in tables_res["rows"]}
    assert {"movies", "ratings"}.issubset(table_names)

    idx_res = shared_db.execute_query(
        "SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"
    )
    index_names = {row["name"] for row in idx_res["rows"]}
    assert "idx_movies_title" in index_names
    assert "idx_ratings_movie_id_rating" in index_names
    assert "idx_ratings_rating" in index_names


def test_overview_matches_live_database_counts(shared_db: ReadOnlyMovieLensDB) -> None:
    movie_count, rating_count = get_database_counts(shared_db.db_path)
    overview = shared_db.get_overview()
    assert overview["total_movies"] == movie_count
    assert overview["total_ratings"] == rating_count
    assert overview["unique_users"] > 100_000
    assert 0.5 <= overview["average_rating"] <= 5.0
    assert overview["min_rating"] == 0.5
    assert overview["max_rating"] == 5.0


# ----------------------------------------------------------------------
# 2. Parameterized queries and analytical operations
# ----------------------------------------------------------------------


def test_search_movies_by_title(shared_db: ReadOnlyMovieLensDB) -> None:
    results = shared_db.search_movies("Toy Story", limit=5)
    assert len(results) >= 1
    assert any("Toy Story" in row["title"] for row in results)
    assert all(row["rating_count"] >= 0 for row in results)


def test_search_movies_handles_sql_injection_safely(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    results = shared_db.search_movies("'; DROP TABLE movies; --", limit=5)
    assert results == []


def test_movie_rating_analysis(shared_db: ReadOnlyMovieLensDB) -> None:
    analysis = shared_db.get_movie_rating_analysis("Toy Story (1995)")
    assert analysis["found"] is True
    assert analysis["movie"]["title"] == "Toy Story (1995)"
    assert analysis["statistics"]["rating_count"] > 10_000
    assert 1.0 <= analysis["statistics"]["average_rating"] <= 5.0
    assert len(analysis["rating_distribution"]) > 0
    dist_sum = sum(item["count"] for item in analysis["rating_distribution"])
    assert dist_sum == analysis["statistics"]["rating_count"]


def test_movie_rating_analysis_not_found(shared_db: ReadOnlyMovieLensDB) -> None:
    analysis = shared_db.get_movie_rating_analysis("ZZZ_NonExistent_Movie_Title_999999")
    assert analysis["found"] is False


def test_overall_rating_distribution(shared_db: ReadOnlyMovieLensDB) -> None:
    _, rating_count = get_database_counts(shared_db.db_path)
    dist = shared_db.get_rating_distribution()
    assert dist["scope"] == "entire database"
    assert dist["total_ratings"] == rating_count
    assert len(dist["distribution"]) == 10  # 0.5 through 5.0 in 0.5 increments
    assert sum(item["count"] for item in dist["distribution"]) == rating_count


def test_top_rated_movies_by_genre(shared_db: ReadOnlyMovieLensDB) -> None:
    top_scifi = shared_db.get_top_rated_movies(
        min_ratings=5000, genre="Sci-Fi", sort_by="avg_rating", limit=5
    )
    assert len(top_scifi) == 5
    for row in top_scifi:
        assert "Sci-Fi" in row["genres"]
        assert row["rating_count"] >= 5000
    avgs = [row["avg_rating"] for row in top_scifi]
    assert avgs == sorted(avgs, reverse=True)


def test_custom_readonly_sql_and_cte(shared_db: ReadOnlyMovieLensDB) -> None:
    result = shared_db.execute_query(
        """
        WITH comedy_movies AS (
            SELECT movie_id, title FROM movies WHERE genres LIKE '%Comedy%'
        )
        SELECT COUNT(*) AS comedy_count FROM comedy_movies
        """
    )
    assert result["row_count"] == 1
    assert result["rows"][0]["comedy_count"] > 10_000


def test_schema_info_returns_tables(shared_db: ReadOnlyMovieLensDB) -> None:
    schema = shared_db.get_schema_info(sample_rows=2)
    assert "CREATE TABLE movies" in schema
    assert "CREATE TABLE ratings" in schema


# ----------------------------------------------------------------------
# 3. Read-only enforcement & destructive SQL validation
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "DROP TABLE movies",
        "DELETE FROM ratings WHERE user_id = 1",
        "UPDATE movies SET title = 'hacked' WHERE movie_id = 1",
        "INSERT INTO movies VALUES (9999999, 'Fake', 'Drama')",
        "ALTER TABLE movies ADD COLUMN extra TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA writable_schema = ON",
        "ATTACH DATABASE 'other.db' AS other",
        "SELECT COUNT(*) FROM movies; DROP TABLE movies;",
        "/* stealth */ DELETE FROM movies",
    ],
)
def test_validate_readonly_sql_blocks_destructive_queries(bad_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_readonly_sql(bad_sql)


def test_validate_readonly_sql_allows_keywords_inside_string_literals() -> None:
    sql = "SELECT movie_id, title FROM movies WHERE title LIKE '%Drop Dead%' LIMIT 5"
    assert validate_readonly_sql(sql) == sql


def test_sqlite_engine_enforces_read_only_mode(shared_db: ReadOnlyMovieLensDB) -> None:
    conn = shared_db.connect()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM movies WHERE movie_id = 1")
    finally:
        conn.close()


# ----------------------------------------------------------------------
# 4. LangChain tools invocation
# ----------------------------------------------------------------------


def test_langchain_tools_return_real_results_and_block_writes(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    tools = {t.name: t for t in create_movielens_tools(shared_db)}
    assert "get_database_overview" in tools
    assert "search_movies" in tools
    assert "get_movie_rating_analysis" in tools
    assert "get_rating_distribution" in tools
    assert "run_readonly_sql_query" in tools

    overview_json = json.loads(tools["get_database_overview"].invoke({}))
    assert overview_json["total_movies"] >= 60_000
    assert overview_json["total_ratings"] >= 24_000_000

    blocked = tools["run_readonly_sql_query"].invoke(
        {"sql_query": "DROP TABLE ratings"}
    )
    assert "SQL error:" in blocked


# ----------------------------------------------------------------------
# 5. Ollama status preflight checks
# ----------------------------------------------------------------------


def test_check_ollama_status_unreachable() -> None:
    with patch("agent.requests.get", side_effect=requests.ConnectionError("refused")):
        status = check_ollama_status(model=DEFAULT_OLLAMA_MODEL)
    assert status.running is False
    assert status.ready is False
    instructions = status.remediation_instructions()
    assert "ollama serve" in instructions
    assert f"ollama pull {DEFAULT_OLLAMA_MODEL}" in instructions


def test_check_ollama_status_missing_model() -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"models": [{"name": "gemma3:latest"}]}
    with patch("agent.requests.get", return_value=mock_resp):
        status = check_ollama_status(model=DEFAULT_OLLAMA_MODEL)
    assert status.running is True
    assert status.model_available is False
    assert status.ready is False
    assert f"ollama pull {DEFAULT_OLLAMA_MODEL}" in status.remediation_instructions()


def test_check_ollama_status_ready() -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"models": [{"name": "qwen2.5:1.5b"}]}
    with patch("agent.requests.get", return_value=mock_resp):
        status = check_ollama_status(model=DEFAULT_OLLAMA_MODEL)
    assert status.running is True
    assert status.model_available is True
    assert status.ready is True


# ----------------------------------------------------------------------
# 6. Regression tests: optional/None tool arguments & search_movies
# ----------------------------------------------------------------------


def test_search_movies_inception_title_only(shared_db: ReadOnlyMovieLensDB) -> None:
    results = shared_db.search_movies("Inception")
    assert len(results) >= 1
    assert any("Inception" in row["title"] for row in results)


def test_search_movies_with_title_and_genre(shared_db: ReadOnlyMovieLensDB) -> None:
    tools = {t.name: t for t in create_movielens_tools(shared_db)}
    raw = tools["search_movies"].invoke(
        {"title_query": "Inception", "genre": "Sci-Fi", "limit": 5}
    )
    rows = json.loads(raw)
    assert len(rows) >= 1
    assert all("inception" in row["title"].lower() for row in rows)
    assert all("Sci-Fi" in row["genres"] for row in rows)

    # Confirm non-matching genre filter actually narrows results
    mismatched = tools["search_movies"].invoke(
        {"title_query": "Inception", "genre": "Western", "limit": 5}
    )
    assert "No movies found" in mismatched


def test_search_movies_tool_when_genre_omitted(shared_db: ReadOnlyMovieLensDB) -> None:
    tools = {t.name: t for t in create_movielens_tools(shared_db)}
    raw = tools["search_movies"].invoke({"title_query": "Inception"})
    rows = json.loads(raw)
    assert len(rows) >= 1
    assert any("Inception" in row["title"] for row in rows)


def test_search_movies_tool_when_genre_is_explicitly_none(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    tools = {t.name: t for t in create_movielens_tools(shared_db)}
    raw = tools["search_movies"].invoke(
        {"title_query": "Inception", "genre": None, "limit": None}
    )
    rows = json.loads(raw)
    assert len(rows) >= 1
    assert any("Inception" in row["title"] for row in rows)


def test_search_movies_handles_empty_title_appropriately(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    with pytest.raises(ValueError):
        shared_db.search_movies("")

    with pytest.raises(ValueError):
        shared_db.search_movies("   ", genre=None)

    tools = {t.name: t for t in create_movielens_tools(shared_db)}
    empty_str_resp = tools["search_movies"].invoke({"title_query": ""})
    assert "Database error:" in empty_str_resp

    none_resp = tools["search_movies"].invoke({"title_query": None, "genre": None})
    assert "Database error:" in none_resp


def test_other_tools_accept_explicit_none_optional_args(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    tools = {t.name: t for t in create_movielens_tools(shared_db)}

    dist_output = tools["get_rating_distribution"].invoke(
        {"movie_title": None, "genre": None}
    )
    assert "Scope: entire database" in dist_output

    top_raw = tools["get_top_rated_movies"].invoke(
        {"min_ratings": None, "genre": None, "sort_by": None, "limit": 5}
    )
    top_rows = json.loads(top_raw)
    assert len(top_rows) == 5

    by_int_id = tools["get_movie_rating_analysis"].invoke({"movie_identifier": 1})
    assert "Toy Story (1995)" in by_int_id


# ----------------------------------------------------------------------
# 7. Regression tests: get_movie_rating_analysis with movie_title
# ----------------------------------------------------------------------


def test_get_movie_rating_analysis_with_movie_title(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    analysis = shared_db.get_movie_rating_analysis(movie_title="Toy Story (1995)")
    assert analysis["found"] is True
    assert analysis["movie"]["title"] == "Toy Story (1995)"
    assert analysis["statistics"]["average_rating"] == pytest.approx(3.8937, abs=0.01)

    tools = {t.name: t for t in create_movielens_tools(shared_db)}
    output = tools["get_movie_rating_analysis"].invoke(
        {"movie_title": "Toy Story (1995)"}
    )
    assert "Toy Story (1995)" in output
    assert "3.8937" in output

    output_with_null_ident = tools["get_movie_rating_analysis"].invoke(
        {"movie_title": "Toy Story (1995)", "movie_identifier": None}
    )
    assert "Toy Story (1995)" in output_with_null_ident
    assert "3.8937" in output_with_null_ident


def test_get_movie_rating_analysis_missing_or_invalid_input(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    tools = {t.name: t for t in create_movielens_tools(shared_db)}

    with pytest.raises(ValidationError, match="movie_title"):
        tools["get_movie_rating_analysis"].invoke({})

    with pytest.raises(ValidationError, match="movie_title"):
        tools["get_movie_rating_analysis"].invoke({"movie_title": "   "})

    with pytest.raises(ValidationError, match="movie_title"):
        tools["get_movie_rating_analysis"].invoke(
            {"movie_title": None, "movie_identifier": None}
        )

    not_found_raw = tools["get_movie_rating_analysis"].invoke(
        {"movie_title": "ZZZ_Invalid_Movie_Title_999999"}
    )
    not_found = json.loads(not_found_raw)
    assert not_found["found"] is False
    assert "No movie matching" in not_found["message"]


def test_langchain_agent_toy_story_rating_analysis(
    shared_db: ReadOnlyMovieLensDB,
) -> None:
    status = check_ollama_status(model=DEFAULT_OLLAMA_MODEL)
    if not status.ready:
        pytest.skip(f"Local Ollama model '{DEFAULT_OLLAMA_MODEL}' not available.")

    agent = MovieLensAgent(db_path=shared_db.db_path)
    response = agent.ask("What is the average rating of Toy Story (1995)?")
    assert response.error is None
    assert len(response.tools_used) >= 1
    assert "3.89" in response.answer
