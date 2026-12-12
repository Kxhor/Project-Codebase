"""Read-only SQLite database access and LangChain SQL tools for MovieLens 25M.

All queries execute against the shared SQLite database in strict read-only mode
(`mode=ro` + `PRAGMA query_only = ON`) with parameterized queries for structured
tools and strict SQL validation + timeout protection for ad-hoc SQL queries.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, model_validator

DEFAULT_QUERY_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_SQL_ROWS = 50

FORBIDDEN_SQL_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "GRANT",
        "REVOKE",
        "LOAD_EXTENSION",
    }
)

ALLOWED_LEADING_KEYWORDS = frozenset({"SELECT", "WITH", "EXPLAIN"})


class SQLValidationError(ValueError):
    """Raised when a SQL statement fails read-only safety validation."""


class MovieRatingAnalysisInput(BaseModel):
    """Validated input schema for the get_movie_rating_analysis LangChain tool."""

    movie_title: str | None = Field(
        default=None,
        description="Movie title to analyze (canonical argument), e.g. 'Toy Story (1995)'.",
    )
    movie_identifier: str | int | None = Field(
        default=None,
        description="Optional movie title or numeric movie_id when movie_title is not provided.",
    )

    @model_validator(mode="after")
    def validate_identifier_present(self) -> "MovieRatingAnalysisInput":
        title = (self.movie_title or "").strip()
        ident = (
            str(self.movie_identifier).strip()
            if self.movie_identifier is not None
            else ""
        )
        if not title and not ident:
            raise ValueError(
                "Provide a non-empty 'movie_title' (for example, 'Toy Story (1995)') "
                "or 'movie_identifier'."
            )
        return self


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Remove SQL comments and single/double-quoted literals for token inspection."""
    result: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            result.append(" ")
        # Block comment: /* ... */
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            result.append(" ")
        # Single-quoted string literal
        elif ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    i += 1
            result.append(" '' ")
        # Double-quoted identifier/literal
        elif ch == '"':
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    i += 1
            result.append(" \"\" ")
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def validate_readonly_sql(query: str) -> str:
    """Validate that `query` is a single, read-only SQL statement.

    Returns the normalized query string (with optional trailing semicolon removed).
    Raises `SQLValidationError` if destructive or multi-statement SQL is detected.
    """
    if not query or not query.strip():
        raise SQLValidationError("SQL query cannot be empty.")

    cleaned = query.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    sanitized = _strip_sql_literals_and_comments(cleaned)
    if ";" in sanitized:
        raise SQLValidationError(
            "Multiple SQL statements are not allowed. Submit one read-only SELECT query."
        )

    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sanitized)
    if not tokens:
        raise SQLValidationError("SQL query does not contain a valid SQL command.")

    upper_tokens = [tok.upper() for tok in tokens]
    first_keyword = upper_tokens[0]
    if first_keyword not in ALLOWED_LEADING_KEYWORDS:
        raise SQLValidationError(
            f"Only read-only SELECT queries are permitted (got '{first_keyword}')."
        )

    if first_keyword == "EXPLAIN":
        # Allow EXPLAIN [QUERY PLAN] SELECT/WITH only.
        rest = upper_tokens[1:]
        if rest[:2] == ["QUERY", "PLAN"]:
            rest = rest[2:]
        if not rest or rest[0] not in {"SELECT", "WITH"}:
            raise SQLValidationError(
                "EXPLAIN is only permitted for read-only SELECT/WITH queries."
            )

    forbidden_found = [tok for tok in upper_tokens if tok in FORBIDDEN_SQL_KEYWORDS]
    if forbidden_found:
        raise SQLValidationError(
            f"Destructive or restricted SQL keyword blocked: {', '.join(sorted(set(forbidden_found)))}."
        )

    return cleaned


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcards so user input is matched literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ReadOnlyMovieLensDB:
    """Thread-safe, strict read-only wrapper around the MovieLens SQLite database."""

    def __init__(
        self,
        db_path: Path,
        query_timeout_seconds: float = DEFAULT_QUERY_TIMEOUT_SECONDS,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"MovieLens database not found at: {self.db_path}. "
                "Run 'python setup_database.py' first to create it."
            )
        self.query_timeout_seconds = query_timeout_seconds
        self._uri = f"file:{self.db_path.as_posix()}?mode=ro"

    def connect(self) -> sqlite3.Connection:
        """Open a strict read-only SQLite connection with query_only enforced."""
        conn = sqlite3.connect(
            self._uri,
            uri=True,
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def get_schema_info(self, sample_rows: int = 3) -> str:
        """Return CREATE TABLE statements, indexes, and sample rows via read-only SQL."""
        conn = self.connect()
        try:
            tables = conn.execute(
                """
                SELECT name, sql
                FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()

            sections: list[str] = []
            for table in tables:
                table_name = table["name"]
                create_sql = table["sql"]
                indexes = conn.execute(
                    """
                    SELECT sql
                    FROM sqlite_master
                    WHERE type = 'index' AND tbl_name = ? AND sql IS NOT NULL
                    ORDER BY name
                    """,
                    (table_name,),
                ).fetchall()
                rows = conn.execute(
                    f'SELECT * FROM "{table_name}" LIMIT ?',
                    (max(0, int(sample_rows)),),
                ).fetchall()

                block_lines = [f"{create_sql};"]
                if indexes:
                    block_lines.append("Indexes:")
                    for idx in indexes:
                        block_lines.append(f"  {idx['sql']};")
                if rows:
                    col_names = list(rows[0].keys())
                    block_lines.append(
                        f"Sample rows ({len(rows)}): columns={col_names}"
                    )
                    for row in rows:
                        block_lines.append(f"  {dict(row)}")
                sections.append("\n".join(block_lines))
            return "\n\n".join(sections)
        finally:
            conn.close()

    def execute_query(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        max_rows: int = DEFAULT_MAX_SQL_ROWS,
        validate: bool = True,
    ) -> dict[str, Any]:
        """Execute a read-only SQL query with timeout and row-limit protection."""
        normalized_sql = validate_readonly_sql(sql) if validate else sql.strip()
        conn = self.connect()
        deadline = time.monotonic() + self.query_timeout_seconds

        def _timeout_guard() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_timeout_guard, 10_000)
        try:
            cur = conn.execute(normalized_sql, params)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            fetched = cur.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            rows = [dict(zip(columns, row)) for row in fetched[:max_rows]]
            return {
                "columns": columns,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": rows,
            }
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                raise TimeoutError(
                    f"SQL query exceeded the {self.query_timeout_seconds:.0f}s timeout. "
                    "Please add a more selective filter or LIMIT."
                ) from exc
            raise
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def get_overview(self) -> dict[str, Any]:
        """Return live counts and overall rating summary from the database."""
        movie_res = self.execute_query(
            "SELECT COUNT(*) AS total_movies FROM movies",
            max_rows=1,
            validate=False,
        )
        rating_res = self.execute_query(
            """
            SELECT
                COUNT(*) AS total_ratings,
                ROUND(AVG(rating), 4) AS average_rating,
                MIN(rating) AS min_rating,
                MAX(rating) AS max_rating
            FROM ratings
            """,
            max_rows=1,
            validate=False,
        )
        user_res = self.execute_query(
            "SELECT COUNT(DISTINCT user_id) AS unique_users FROM ratings",
            max_rows=1,
            validate=False,
        )
        movie_row = movie_res["rows"][0]
        rating_row = rating_res["rows"][0]
        user_row = user_res["rows"][0]
        return {
            "total_movies": int(movie_row["total_movies"]),
            "total_ratings": int(rating_row["total_ratings"]),
            "unique_users": int(user_row["unique_users"]),
            "average_rating": rating_row["average_rating"],
            "min_rating": rating_row["min_rating"],
            "max_rating": rating_row["max_rating"],
        }

    def search_movies(
        self,
        title_query: str | None = None,
        genre: str | None = None,
        limit: int | None = 10,
    ) -> list[dict[str, Any]]:
        """Search movies by title (and optional genre) using parameterized SQL."""
        safe_limit = max(1, min(int(limit if limit is not None else 10), 25))
        title_clean = (title_query or "").strip()
        genre_clean = (genre or "").strip()

        conditions: list[str] = []
        params: list[Any] = []

        if title_clean:
            conditions.append("m.title LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(title_clean)}%")
        if genre_clean:
            conditions.append("m.genres LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(genre_clean)}%")

        if not conditions:
            raise ValueError("Provide at least a movie title or genre to search.")

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT
                m.movie_id,
                m.title,
                m.genres,
                COUNT(r.rating) AS rating_count,
                ROUND(AVG(r.rating), 3) AS avg_rating
            FROM movies m
            LEFT JOIN ratings r ON m.movie_id = r.movie_id
            WHERE {where_clause}
            GROUP BY m.movie_id, m.title, m.genres
            ORDER BY rating_count DESC, m.title ASC
            LIMIT ?
        """
        params.append(safe_limit)
        return self.execute_query(
            sql,
            params=tuple(params),
            max_rows=safe_limit,
            validate=False,
        )["rows"]

    def get_movie_rating_analysis(
        self,
        movie_identifier: str | int | None = None,
        *,
        movie_title: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve movie info, rating statistics, and distribution for a movie."""
        raw_value = (
            movie_title
            if movie_title is not None and str(movie_title).strip()
            else movie_identifier
        )
        ident = str(raw_value).strip() if raw_value is not None else ""
        if not ident:
            raise ValueError("Movie title or movie_id cannot be empty.")

        matches: list[dict[str, Any]]
        if ident.isdigit():
            matches = self.execute_query(
                "SELECT movie_id, title, genres FROM movies WHERE movie_id = ? LIMIT 1",
                params=(int(ident),),
                max_rows=1,
                validate=False,
            )["rows"]
        else:
            # Prefer exact case-insensitive title match, then substring match ordered by popularity.
            exact = self.execute_query(
                """
                SELECT m.movie_id, m.title, m.genres, COUNT(r.rating) AS rating_count
                FROM movies m
                LEFT JOIN ratings r ON m.movie_id = r.movie_id
                WHERE m.title = ? COLLATE NOCASE
                GROUP BY m.movie_id, m.title, m.genres
                ORDER BY rating_count DESC
                LIMIT 5
                """,
                params=(ident,),
                max_rows=5,
                validate=False,
            )["rows"]
            if exact:
                matches = exact
            else:
                matches = self.execute_query(
                    """
                    SELECT m.movie_id, m.title, m.genres, COUNT(r.rating) AS rating_count
                    FROM movies m
                    LEFT JOIN ratings r ON m.movie_id = r.movie_id
                    WHERE m.title LIKE ? ESCAPE '\\'
                    GROUP BY m.movie_id, m.title, m.genres
                    ORDER BY rating_count DESC, m.title ASC
                    LIMIT 5
                    """,
                    params=(f"%{_escape_like(ident)}%",),
                    max_rows=5,
                    validate=False,
                )["rows"]

        if not matches:
            return {
                "found": False,
                "query": ident,
                "message": f"No movie matching '{ident}' was found in the database.",
            }

        target = matches[0]
        movie_id = int(target["movie_id"])

        stats_row = self.execute_query(
            """
            SELECT
                COUNT(rating) AS rating_count,
                ROUND(AVG(rating), 4) AS avg_rating,
                MIN(rating) AS min_rating,
                MAX(rating) AS max_rating,
                AVG(rating * rating) - AVG(rating) * AVG(rating) AS variance
            FROM ratings
            WHERE movie_id = ?
            """,
            params=(movie_id,),
            max_rows=1,
            validate=False,
        )["rows"][0]

        variance = stats_row.get("variance")
        std_dev = (
            round(math.sqrt(max(0.0, float(variance))), 4)
            if variance is not None
            else None
        )

        dist_rows = self.execute_query(
            """
            SELECT rating, COUNT(*) AS count
            FROM ratings
            WHERE movie_id = ?
            GROUP BY rating
            ORDER BY rating ASC
            """,
            params=(movie_id,),
            max_rows=20,
            validate=False,
        )["rows"]

        total_for_movie = int(stats_row["rating_count"] or 0)
        distribution = [
            {
                "rating": row["rating"],
                "count": int(row["count"]),
                "percentage": round(row["count"] * 100.0 / total_for_movie, 2)
                if total_for_movie > 0
                else 0.0,
                "percentage_str": f"{row['count'] * 100.0 / total_for_movie:.2f}%"
                if total_for_movie > 0
                else "0.00%",
            }
            for row in dist_rows
        ]

        other_matches = [
            {"movie_id": m["movie_id"], "title": m["title"], "genres": m["genres"]}
            for m in matches[1:]
        ]

        return {
            "found": True,
            "movie": {
                "movie_id": movie_id,
                "title": target["title"],
                "genres": target["genres"],
            },
            "statistics": {
                "rating_count": total_for_movie,
                "average_rating": stats_row["avg_rating"],
                "min_rating": stats_row["min_rating"],
                "max_rating": stats_row["max_rating"],
                "std_dev": std_dev,
            },
            "rating_distribution": distribution,
            "other_matching_movies": other_matches,
        }

    def get_rating_distribution(
        self,
        movie_title: str | None = None,
        genre: str | None = None,
    ) -> dict[str, Any]:
        """Return rating score distribution overall, by movie title, or by genre."""
        title_clean = (movie_title or "").strip()
        genre_clean = (genre or "").strip()

        if title_clean:
            analysis = self.get_movie_rating_analysis(title_clean)
            if not analysis.get("found"):
                return analysis
            return {
                "scope": f"movie: {analysis['movie']['title']}",
                "total_ratings": analysis["statistics"]["rating_count"],
                "average_rating": analysis["statistics"]["average_rating"],
                "distribution": analysis["rating_distribution"],
            }

        if genre_clean:
            rows = self.execute_query(
                """
                SELECT r.rating, COUNT(*) AS count
                FROM ratings r
                INNER JOIN movies m ON r.movie_id = m.movie_id
                WHERE m.genres LIKE ? ESCAPE '\\'
                GROUP BY r.rating
                ORDER BY r.rating ASC
                """,
                params=(f"%{_escape_like(genre_clean)}%",),
                max_rows=20,
                validate=False,
            )["rows"]
            scope = f"genre: {genre_clean}"
        else:
            rows = self.execute_query(
                """
                SELECT rating, COUNT(*) AS count
                FROM ratings
                GROUP BY rating
                ORDER BY rating ASC
                """,
                max_rows=20,
                validate=False,
            )["rows"]
            scope = "entire database"

        total = sum(int(r["count"]) for r in rows)
        weighted_sum = sum(float(r["rating"]) * int(r["count"]) for r in rows)
        avg_rating = round(weighted_sum / total, 4) if total > 0 else None

        distribution = [
            {
                "rating": row["rating"],
                "count": int(row["count"]),
                "percentage": round(row["count"] * 100.0 / total, 2)
                if total > 0
                else 0.0,
                "percentage_str": f"{row['count'] * 100.0 / total:.2f}%"
                if total > 0
                else "0.00%",
            }
            for row in rows
        ]
        return {
            "scope": scope,
            "total_ratings": total,
            "average_rating": avg_rating,
            "distribution": distribution,
        }

    def get_top_rated_movies(
        self,
        min_ratings: int | None = 1000,
        genre: str | None = None,
        sort_by: str | None = "avg_rating",
        limit: int | None = 10,
    ) -> list[dict[str, Any]]:
        """Return highest-rated or most-rated movies with optional genre filter."""
        safe_limit = max(1, min(int(limit if limit is not None else 10), 25))
        safe_min_ratings = max(1, int(min_ratings if min_ratings is not None else 1000))
        genre_clean = (genre or "").strip()
        sort_key = (sort_by or "avg_rating").strip().lower()
        order_col = "rating_count DESC, avg_rating DESC" if sort_key == "rating_count" else "avg_rating DESC, rating_count DESC"

        params: list[Any] = []
        where_sql = ""
        if genre_clean:
            where_sql = "WHERE m.genres LIKE ? ESCAPE '\\'"
            params.append(f"%{_escape_like(genre_clean)}%")

        sql = f"""
            SELECT
                m.movie_id,
                m.title,
                m.genres,
                COUNT(r.rating) AS rating_count,
                ROUND(AVG(r.rating), 4) AS avg_rating
            FROM movies m
            INNER JOIN ratings r ON m.movie_id = r.movie_id
            {where_sql}
            GROUP BY m.movie_id, m.title, m.genres
            HAVING COUNT(r.rating) >= ?
            ORDER BY {order_col}
            LIMIT ?
        """
        params.extend([safe_min_ratings, safe_limit])
        return self.execute_query(
            sql,
            params=tuple(params),
            max_rows=safe_limit,
            validate=False,
        )["rows"]


def create_movielens_tools(db: ReadOnlyMovieLensDB) -> list[BaseTool]:
    """Build the LangChain SQL toolset bound to a read-only MovieLens database."""

    @tool
    def get_database_overview() -> str:
        """Get live database totals: total movies, total ratings, unique users, and overall average/min/max rating.
        Use this when asked how many movies or ratings are in the database or for overall dataset statistics.
        """
        try:
            return json.dumps(db.get_overview(), indent=2)
        except Exception as exc:
            return f"Database error: {exc}"

    @tool
    def search_movies(
        title_query: str | None = None,
        genre: str | None = None,
        limit: int | None = 10,
    ) -> str:
        """Search movies by title substring (case-insensitive) and optional genre.
        Returns matching movies with movie_id, title, genres, rating_count, and avg_rating.
        Args:
            title_query: Movie title text to search for (required unless genre is provided).
            genre: Optional genre filter (omit or pass null/None for title-only search).
            limit: Maximum number of results to return (1 to 25, default 10).
        """
        try:
            results = db.search_movies(
                title_query=title_query,
                genre=genre,
                limit=limit,
            )
            if not results:
                genre_clean = (genre or "").strip()
                title_clean = (title_query or "").strip()
                if genre_clean:
                    return f"No movies found matching title='{title_clean}' and genre='{genre_clean}'."
                return f"No movies found matching title='{title_clean}'."
            return json.dumps(results, indent=2)
        except Exception as exc:
            return f"Database error: {exc}"

    @tool("get_movie_rating_analysis", args_schema=MovieRatingAnalysisInput)
    def get_movie_rating_analysis(
        movie_title: str | None = None,
        movie_identifier: str | int | None = None,
    ) -> str:
        """Retrieve detailed movie information, rating statistics (count, average, min, max, std_dev),
        and full rating score distribution for a specific movie.
        Pass `movie_title` (for example, 'Toy Story (1995)'). `movie_identifier` (title or numeric
        movie_id) is also accepted when `movie_title` is omitted.
        """
        try:
            data = db.get_movie_rating_analysis(
                movie_identifier=movie_identifier,
                movie_title=movie_title,
            )
            if not data.get("found"):
                return json.dumps(data, indent=2)
            movie = data["movie"]
            stats = data["statistics"]
            lines = [
                f"Movie: {movie['title']} (movie_id={movie['movie_id']})",
                f"Genres: {movie['genres']}",
                f"Rating count: {stats['rating_count']:,}",
                f"Average rating: {stats['average_rating']}",
                f"Min rating: {stats['min_rating']}, Max rating: {stats['max_rating']}, Std dev: {stats['std_dev']}",
                "Rating distribution (copy exact percentages verbatim):",
            ]
            for item in data["rating_distribution"]:
                lines.append(
                    f"  rating {item['rating']:.1f}: {item['count']:,} ratings ({item['percentage_str']})"
                )
            if data["other_matching_movies"]:
                others = ", ".join(m["title"] for m in data["other_matching_movies"])
                lines.append(f"Other matching movies: {others}")
            return "\n".join(lines)
        except Exception as exc:
            return f"Database error: {exc}"

    @tool
    def get_rating_distribution(
        movie_title: str | None = None,
        genre: str | None = None,
    ) -> str:
        """Get the distribution of rating values (0.5 to 5.0 with counts and percentages).
        Omit or pass null/None for both movie_title and genre for the entire database, or specify one to filter.
        """
        try:
            data = db.get_rating_distribution(movie_title=movie_title, genre=genre)
            if data.get("found") is False:
                return json.dumps(data, indent=2)
            lines = [
                f"Scope: {data['scope']}",
                f"Total ratings: {data['total_ratings']:,}",
                f"Average rating: {data['average_rating']}",
                "Rating distribution (copy exact percentages verbatim):",
            ]
            for item in data["distribution"]:
                lines.append(
                    f"  rating {item['rating']:.1f}: {item['count']:,} ratings ({item['percentage_str']})"
                )
            return "\n".join(lines)
        except Exception as exc:
            return f"Database error: {exc}"

    @tool
    def get_top_rated_movies(
        min_ratings: int | None = 1000,
        genre: str | None = None,
        sort_by: str | None = "avg_rating",
        limit: int | None = 10,
    ) -> str:
        """Find top-rated or most-rated movies.
        Args:
            min_ratings: Minimum number of user ratings required (default 1000).
            genre: Optional genre substring filter (e.g., 'Action', 'Comedy', 'Sci-Fi'); omit or pass null/None for all genres.
            sort_by: 'avg_rating' (highest average rating) or 'rating_count' (most rated).
            limit: Number of movies to return (1 to 25, default 10).
        """
        try:
            results = db.get_top_rated_movies(
                min_ratings=min_ratings,
                genre=genre,
                sort_by=sort_by,
                limit=limit,
            )
            if not results:
                return "No movies matched the requested criteria."
            return json.dumps(results, indent=2)
        except Exception as exc:
            return f"Database error: {exc}"

    @tool
    def get_database_schema() -> str:
        """Inspect the SQLite database tables, columns, indexes, and sample rows before writing custom SQL."""
        try:
            return db.get_schema_info(sample_rows=3)
        except Exception as exc:
            return f"Database error: {exc}"

    @tool
    def run_readonly_sql_query(sql_query: str) -> str:
        """Execute a custom read-only SQLite SELECT query against the movies and ratings tables.
        Only single SELECT/WITH queries are allowed. Always include LIMIT for row-level queries.
        Tables:
          - movies(movie_id, title, genres)
          - ratings(user_id, movie_id, rating, timestamp)
        """
        try:
            result = db.execute_query(sql_query, max_rows=DEFAULT_MAX_SQL_ROWS)
            return json.dumps(result, indent=2)
        except (SQLValidationError, TimeoutError, sqlite3.Error) as exc:
            return f"SQL error: {exc}"
        except Exception as exc:
            return f"Unexpected database error: {exc}"

    return [
        get_database_overview,
        search_movies,
        get_movie_rating_analysis,
        get_rating_distribution,
        get_top_rated_movies,
        get_database_schema,
        run_readonly_sql_query,
    ]
