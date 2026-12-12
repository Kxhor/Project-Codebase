"""Read-only SQLite interface for the shared MovieLens 25M database."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import DEFAULT_DB_PATH, missing_database_instructions

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT"
    r")\b",
    re.IGNORECASE,
)


class DatabaseUnavailableError(FileNotFoundError):
    """Raised when the shared MovieLens SQLite database does not exist or cannot be opened."""


class UnsafeSQLError(ValueError):
    """Raised when a SQL statement violates strict read-only SELECT rules."""


def validate_readonly_sql(sql: str) -> str:
    """Validate that a SQL query is a single read-only SELECT/WITH statement."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("SQL query cannot be empty.")

    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise UnsafeSQLError("SQL query cannot be empty.")

    if ";" in cleaned:
        raise UnsafeSQLError("Multiple SQL statements are not permitted.")

    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise UnsafeSQLError("SQL comments are not permitted in read-only queries.")

    first_token = cleaned.split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH"}:
        raise UnsafeSQLError(
            f"Only read-only SELECT/WITH queries are allowed (got '{first_token}')."
        )

    forbidden = _FORBIDDEN_SQL_PATTERN.search(cleaned)
    if forbidden:
        raise UnsafeSQLError(
            f"Forbidden SQL keyword '{forbidden.group(0).upper()}' in read-only query."
        )

    return cleaned


class MovieLensDatabase:
    """Strict read-only wrapper around the shared MovieLens 25M SQLite database."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).resolve()
        self._id_column: Optional[str] = None

    @property
    def readonly_uri(self) -> str:
        """Build a cross-platform SQLite read-only URI (handles spaces in paths)."""
        return f"{self.db_path.as_uri()}?mode=ro"

    def ensure_available(self) -> None:
        """Raise DatabaseUnavailableError with setup instructions if the DB file is missing."""
        if not self.db_path.is_file():
            raise DatabaseUnavailableError(missing_database_instructions(self.db_path))

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a strict read-only SQLite connection."""
        self.ensure_available()
        try:
            conn = sqlite3.connect(self.readonly_uri, uri=True, timeout=10.0)
        except sqlite3.Error as exc:
            raise DatabaseUnavailableError(
                f"Failed to open SQLite database in read-only mode at {self.db_path}: {exc}"
            ) from exc

        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            yield conn
        finally:
            conn.close()

    def _detect_movie_id_column(self, conn: sqlite3.Connection) -> str:
        """Detect the movie ID column name in the movies table (e.g., movieId or movie_id)."""
        if self._id_column:
            return self._id_column

        rows = conn.execute("PRAGMA table_info(movies)").fetchall()
        columns = [row["name"] for row in rows]
        for candidate in ("movieId", "movie_id", "id"):
            if candidate in columns:
                self._id_column = candidate
                return candidate
        self._id_column = columns[0] if columns else "movieId"
        return self._id_column

    def verify_connection(self) -> Dict[str, Any]:
        """Verify database connectivity, read-only mode, and presence of the movies table."""
        with self.connect() as conn:
            tables = [
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            if "movies" not in tables:
                raise DatabaseUnavailableError(
                    f"Database at {self.db_path} is missing the required 'movies' table. "
                    f"Found tables: {tables}"
                )

            movie_columns = [
                row["name"]
                for row in conn.execute("PRAGMA table_info(movies)").fetchall()
            ]
            query_only = conn.execute("PRAGMA query_only").fetchone()[0]

        return {
            "connected": True,
            "db_path": str(self.db_path),
            "read_only": bool(query_only),
            "tables": tables,
            "movies_columns": movie_columns,
        }

    def get_schema(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return schema metadata (columns and types) for all user tables."""
        schema: Dict[str, List[Dict[str, Any]]] = {}
        with self.connect() as conn:
            tables = [
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            for table in tables:
                col_rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
                schema[table] = [
                    {
                        "name": row["name"],
                        "type": row["type"],
                        "primary_key": bool(row["pk"]),
                    }
                    for row in col_rows
                ]
        return schema

    def get_movie_count(self) -> int:
        """Return the exact movie count from the movies table."""
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total_movies FROM movies").fetchone()
            return int(row["total_movies"])

    def count_movies_by_genre(self, genre: str) -> int:
        """Count movies matching a genre substring (case-insensitive)."""
        genre_clean = genre.strip()
        if not genre_clean:
            return self.get_movie_count()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS genre_count FROM movies WHERE LOWER(genres) LIKE ?",
                (f"%{genre_clean.lower()}%",),
            ).fetchone()
            return int(row["genre_count"])

    def search_movies(
        self,
        title: Optional[str] = None,
        genre: Optional[str] = None,
        year: Optional[int] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search movies by title substring, genre, and/or release year."""
        safe_limit = max(1, min(int(limit), 50))
        conditions: List[str] = []
        params: List[Any] = []

        if title and title.strip():
            conditions.append("LOWER(title) LIKE ?")
            params.append(f"%{title.strip().lower()}%")
        if genre and genre.strip():
            conditions.append("LOWER(genres) LIKE ?")
            params.append(f"%{genre.strip().lower()}%")
        if year is not None:
            conditions.append("title LIKE ?")
            params.append(f"%({int(year)})%")

        with self.connect() as conn:
            id_col = self._detect_movie_id_column(conn)
            where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            sql = (
                f'SELECT "{id_col}" AS movie_id, title, genres '
                f"FROM movies {where_clause} "
                f'ORDER BY "{id_col}" ASC LIMIT ?'
            )
            params.append(safe_limit)
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def execute_readonly_sql(self, sql: str, max_rows: int = 50) -> Dict[str, Any]:
        """Validate and execute a single read-only SELECT/WITH SQL query."""
        cleaned = validate_readonly_sql(sql)
        safe_max = max(1, min(int(max_rows), 100))

        with self.connect() as conn:
            cursor = conn.execute(cleaned)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            fetched = cursor.fetchmany(safe_max + 1)
            truncated = len(fetched) > safe_max
            rows = [dict(row) for row in fetched[:safe_max]]

        return {
            "sql": cleaned,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
