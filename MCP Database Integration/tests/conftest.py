"""Shared pytest fixtures for MovieLens MCP tool and integration tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from config import DEFAULT_DB_PATH


@pytest.fixture()
def sample_db_path(tmp_path: Path) -> Path:
    """Create a temporary SQLite database matching the MovieLens 25M schema."""
    db_file = tmp_path / "sample_movielens.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(
            """
            CREATE TABLE movies (
                movie_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                genres TEXT NOT NULL
            );
            CREATE TABLE ratings (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                rating REAL NOT NULL,
                timestamp INTEGER NOT NULL,
                FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
            );
            CREATE INDEX idx_movies_title ON movies(title COLLATE NOCASE);
            CREATE INDEX idx_ratings_movie_id_rating ON ratings(movie_id, rating);
            """
        )

        movies = [
            (1, "Toy Story (1995)", "Adventure|Animation|Children|Comedy|Fantasy"),
            (2, "Toy Story 2 (1999)", "Adventure|Animation|Children|Comedy|Fantasy"),
            (356, "Forrest Gump (1994)", "Comedy|Drama|Romance|War"),
            (592, "Batman (1989)", "Action|Crime|Thriller"),
            (1377, "Batman Returns (1992)", "Action|Crime"),
            (2571, "Matrix, The (1999)", "Action|Sci-Fi|Thriller"),
        ]
        conn.executemany(
            "INSERT INTO movies (movie_id, title, genres) VALUES (?, ?, ?)",
            movies,
        )

        ratings = [
            # Toy Story (1995): 5 ratings -> 5.0 x2, 4.0 x2, 3.0 x1
            (1, 1, 5.0, 1000001),
            (2, 1, 5.0, 1000002),
            (3, 1, 4.0, 1000003),
            (4, 1, 4.0, 1000004),
            (5, 1, 3.0, 1000005),
            # Toy Story 2 (1999): 1 rating -> 4.5
            (1, 2, 4.5, 1000006),
            # Forrest Gump (1994): 4 ratings -> avg 4.25
            (1, 356, 5.0, 1000007),
            (2, 356, 4.5, 1000008),
            (3, 356, 4.0, 1000009),
            (4, 356, 3.5, 1000010),
            # Batman (1989): 2 ratings -> avg 3.5
            (1, 592, 4.0, 1000011),
            (2, 592, 3.0, 1000012),
        ]
        conn.executemany(
            "INSERT INTO ratings (user_id, movie_id, rating, timestamp) VALUES (?, ?, ?, ?)",
            ratings,
        )
        conn.commit()
    finally:
        conn.close()

    return db_file


@pytest.fixture()
def shared_db_path() -> Path | None:
    """Return the shared MovieLens 25M database path if present and readable."""
    try:
        if DEFAULT_DB_PATH.is_file():
            return DEFAULT_DB_PATH
    except OSError:
        return None
    return None
