"""SQLite database access layer for the game database."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from config import (
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_SOURCE_URL,
    DB_PATH,
    DEFAULT_SEARCH_LIMIT,
    MAX_SEARCH_LIMIT,
)


def normalize_text(text: str) -> str:
    """Normalize text for case- and punctuation-insensitive game title search."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(cleaned.split())


def format_pipe_list(value: str | None) -> str | None:
    """Convert pipe-delimited RAWG list fields (e.g. 'PC|PS4') into clean comma-separated text."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    parts = [part.strip() for part in text.split("|") if part.strip()]
    return ", ".join(parts) if parts else None


class GameDatabaseError(Exception):
    """Raised when the game SQLite database cannot be accessed or queried."""


class GameDatabase:
    """Manages SQLite connections and search operations for the games database."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path(DB_PATH)

    def exists(self) -> bool:
        """Return True if the SQLite database file exists and is non-empty."""
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def connect(self) -> sqlite3.Connection:
        """Open a read/write SQLite connection with Row factory enabled."""
        if not self.exists():
            raise GameDatabaseError(
                f"Game database not found at '{self.db_path}'. "
                "Run 'python setup_game_db.py' to build the SQLite game database."
            )
        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error as exc:
            raise GameDatabaseError(
                f"Failed to connect to SQLite database at '{self.db_path}': {exc}"
            ) from exc

    def get_stats(self) -> dict[str, Any]:
        """Return database health, total game count, and stored dataset provenance."""
        if not self.exists():
            return {
                "status": "error",
                "error": f"Database file not found at '{self.db_path}'.",
                "database_path": str(self.db_path),
                "total_games": 0,
            }
        try:
            with self.connect() as conn:
                total_games = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
                metadata: dict[str, str] = {}
                table_check = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='dataset_metadata'"
                ).fetchone()
                if table_check:
                    for row in conn.execute("SELECT key, value FROM dataset_metadata"):
                        metadata[row["key"]] = row["value"]
            return {
                "status": "ok",
                "database_path": str(self.db_path),
                "total_games": int(total_games),
                "metadata": metadata,
            }
        except (GameDatabaseError, sqlite3.Error) as exc:
            return {
                "status": "error",
                "error": f"Database inspection error: {exc}",
                "database_path": str(self.db_path),
                "total_games": 0,
            }

    def search_games(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> dict[str, Any]:
        """Search the SQLite games table by game title and return structured results.

        Handles empty queries, invalid limits, and database errors gracefully without raising.
        """
        raw_query = "" if query is None else str(query).strip()
        if not raw_query:
            return {
                "status": "error",
                "error": "Search query cannot be empty. Please provide a game title.",
                "query": raw_query,
                "normalized_query": "",
                "match_count": 0,
                "total_matches": 0,
                "database": self.db_path.name,
                "source": DATASET_NAME,
                "records": [],
            }

        normalized_query = normalize_text(raw_query)
        if not normalized_query:
            return {
                "status": "error",
                "error": (
                    f"Search query '{raw_query}' does not contain searchable alphanumeric characters."
                ),
                "query": raw_query,
                "normalized_query": "",
                "match_count": 0,
                "total_matches": 0,
                "database": self.db_path.name,
                "source": DATASET_NAME,
                "records": [],
            }

        try:
            safe_limit = max(1, min(int(limit), MAX_SEARCH_LIMIT))
        except (TypeError, ValueError):
            safe_limit = DEFAULT_SEARCH_LIMIT

        if not self.exists():
            return {
                "status": "error",
                "error": (
                    f"Game database not found at '{self.db_path}'. "
                    "Run 'python setup_game_db.py' first."
                ),
                "query": raw_query,
                "normalized_query": normalized_query,
                "match_count": 0,
                "total_matches": 0,
                "database": self.db_path.name,
                "source": DATASET_NAME,
                "records": [],
            }

        raw_like = f"%{raw_query.lower()}%"
        norm_like = f"%{normalized_query}%"
        norm_prefix = f"{normalized_query}%"

        try:
            with self.connect() as conn:
                total_matches = int(
                    conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM games
                        WHERE LOWER(title) LIKE ?
                           OR title_normalized LIKE ?
                        """,
                        (raw_like, norm_like),
                    ).fetchone()[0]
                )

                rows = conn.execute(
                    """
                    SELECT
                        game_id,
                        slug,
                        title,
                        released,
                        rating,
                        ratings_count,
                        metacritic,
                        playtime,
                        added,
                        platforms,
                        genres,
                        developers,
                        publishers,
                        esrb_rating
                    FROM games
                    WHERE LOWER(title) LIKE ?
                       OR title_normalized LIKE ?
                    ORDER BY
                        CASE
                            WHEN title_normalized = ? THEN 0
                            WHEN title_normalized LIKE ? THEN 1
                            ELSE 2
                        END,
                        COALESCE(added, 0) DESC,
                        COALESCE(ratings_count, 0) DESC,
                        game_id ASC
                    LIMIT ?
                    """,
                    (raw_like, norm_like, normalized_query, norm_prefix, safe_limit),
                ).fetchall()

            records = [
                {
                    "game_id": row["game_id"],
                    "slug": row["slug"],
                    "title": row["title"],
                    "released": row["released"],
                    "rating": row["rating"],
                    "ratings_count": row["ratings_count"],
                    "metacritic": row["metacritic"],
                    "playtime_hours": row["playtime"],
                    "users_added": row["added"],
                    "platforms": row["platforms"],
                    "genres": row["genres"],
                    "developers": row["developers"],
                    "publishers": row["publishers"],
                    "esrb_rating": row["esrb_rating"],
                }
                for row in rows
            ]

            return {
                "status": "ok",
                "query": raw_query,
                "normalized_query": normalized_query,
                "match_count": len(records),
                "total_matches": total_matches,
                "database": self.db_path.name,
                "source": DATASET_NAME,
                "source_url": DATASET_SOURCE_URL,
                "license": DATASET_LICENSE,
                "records": records,
            }

        except (GameDatabaseError, sqlite3.Error) as exc:
            return {
                "status": "error",
                "error": f"SQLite query failed: {exc}",
                "query": raw_query,
                "normalized_query": normalized_query,
                "match_count": 0,
                "total_matches": 0,
                "database": self.db_path.name,
                "source": DATASET_NAME,
                "records": [],
            }


def search_games_in_db(
    query: str,
    limit: int = DEFAULT_SEARCH_LIMIT,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience function to execute search_games against the configured SQLite database."""
    return GameDatabase(db_path=db_path).search_games(query=query, limit=limit)
