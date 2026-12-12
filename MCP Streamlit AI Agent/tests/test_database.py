"""Tests for read-only MovieLens 25M SQLite queries and exact required counts."""

from __future__ import annotations

import sqlite3

import pytest

import database


def test_database_exists_and_has_required_tables() -> None:
    status = database.verify_database()
    assert status["ok"] is True, f"Database verification failed: {status}"
    assert "movies" in status["tables"]
    assert "ratings" in status["tables"]
    assert status["total_movies"] == 62_423


def test_connection_is_strictly_read_only() -> None:
    with database.get_readonly_connection() as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE forbidden_write_test (id INTEGER)")


def test_total_movie_count() -> None:
    result = database.get_total_movie_count()
    assert result["status"] == "ok"
    assert result["total_movies"] == 62_423


def test_total_rating_count() -> None:
    result = database.get_total_rating_count()
    assert result["status"] == "ok"
    assert result["total_ratings"] == 25_000_095


def test_comedy_movie_count() -> None:
    result = database.get_movie_count_by_genre("Comedy")
    assert result["movie_count"] == 16_870


def test_forrest_gump_rating_count() -> None:
    result = database.get_movie_rating_count("Forrest Gump")
    assert result["match_type"] == "exact_base_title"
    assert len(result["movies"]) == 1
    movie = result["movies"][0]
    assert movie["title"] == "Forrest Gump (1994)"
    assert movie["rating_count"] == 81_491


def test_toy_story_rating_count_without_double_counting() -> None:
    result = database.get_movie_rating_count("Toy Story")
    assert result["match_type"] == "exact_base_title"
    assert len(result["movies"]) == 1
    movie = result["movies"][0]
    assert movie["title"] == "Toy Story (1995)"
    assert movie["rating_count"] == 57_309


def test_search_movies_by_title() -> None:
    result = database.search_movies_by_title("Toy Story", limit=10)
    assert result["total_matches"] >= 4
    titles = [movie["title"] for movie in result["movies"]]
    assert titles[0] == "Toy Story (1995)"
    # Verify no duplicate movie_ids
    movie_ids = [movie["movie_id"] for movie in result["movies"]]
    assert len(movie_ids) == len(set(movie_ids))


def test_average_movie_rating() -> None:
    result = database.get_average_movie_rating("Toy Story")
    assert len(result["movies"]) == 1
    movie = result["movies"][0]
    assert movie["title"] == "Toy Story (1995)"
    assert movie["rating_count"] == 57_309
    assert 0.5 <= movie["average_rating"] <= 5.0
    assert movie["min_rating"] == 0.5
    assert movie["max_rating"] == 5.0


def test_rating_distribution_movie_and_database() -> None:
    movie_dist = database.get_rating_distribution("Forrest Gump")
    assert movie_dist["scope"] == "movie"
    assert movie_dist["movie"]["title"] == "Forrest Gump (1994)"
    assert movie_dist["total_ratings"] == 81_491
    assert sum(bucket["count"] for bucket in movie_dist["distribution"]) == 81_491

    global_dist = database.get_rating_distribution()
    assert global_dist["scope"] == "database"
    assert global_dist["total_ratings"] == 25_000_095
    assert sum(bucket["count"] for bucket in global_dist["distribution"]) == 25_000_095
