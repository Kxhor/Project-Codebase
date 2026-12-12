"""Read-only SQLite query helpers for the shared MovieLens 25M database."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import get_db_path, get_missing_db_instructions

_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}\)\s*$")


class DatabaseNotFoundError(FileNotFoundError):
    """Raised when the shared MovieLens SQLite database does not exist."""


class DatabaseSchemaError(RuntimeError):
    """Raised when required MovieLens tables or columns are missing."""


@dataclass(frozen=True)
class SchemaInfo:
    """Resolved column names for the MovieLens movies and ratings tables."""

    movies_table: str
    movie_id_col: str
    title_col: str
    genres_col: str
    ratings_table: str | None
    rating_movie_id_col: str | None
    rating_value_col: str | None


def _strip_year(title: str) -> str:
    """Remove a trailing ``(YYYY)`` release-year suffix from a movie title."""
    return _YEAR_SUFFIX_RE.sub("", title).strip()


def open_readonly_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a strictly read-only SQLite connection to the MovieLens database.

    Never creates a new database file. Raises ``DatabaseNotFoundError`` with
    clear setup instructions if the database file does not exist.
    """
    target = (db_path or get_db_path()).expanduser().resolve()
    if not target.is_file():
        raise DatabaseNotFoundError(get_missing_db_instructions(target))

    uri = f"{target.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        match = lower_map.get(candidate.lower())
        if match is not None:
            return match
    return None


def inspect_schema(conn: sqlite3.Connection) -> SchemaInfo:
    """Inspect table and column names so camelCase and snake_case both work."""
    tables = {
        row["name"].lower(): row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
    }

    movies_table = tables.get("movies")
    if not movies_table:
        raise DatabaseSchemaError(
            "Required table 'movies' was not found in the MovieLens database."
        )

    movie_cols = [
        row["name"]
        for row in conn.execute(f'PRAGMA table_info("{movies_table}")').fetchall()
    ]
    movie_id_col = _find_column(movie_cols, ("movieId", "movie_id", "id"))
    title_col = _find_column(movie_cols, ("title",))
    genres_col = _find_column(movie_cols, ("genres", "genre"))

    if not (movie_id_col and title_col and genres_col):
        raise DatabaseSchemaError(
            f"Table '{movies_table}' is missing required columns (found: {movie_cols})."
        )

    ratings_table = tables.get("ratings")
    rating_movie_id_col: str | None = None
    rating_value_col: str | None = None
    if ratings_table:
        rating_cols = [
            row["name"]
            for row in conn.execute(f'PRAGMA table_info("{ratings_table}")').fetchall()
        ]
        rating_movie_id_col = _find_column(rating_cols, ("movieId", "movie_id"))
        rating_value_col = _find_column(rating_cols, ("rating",))

    return SchemaInfo(
        movies_table=movies_table,
        movie_id_col=movie_id_col,
        title_col=title_col,
        genres_col=genres_col,
        ratings_table=ratings_table,
        rating_movie_id_col=rating_movie_id_col,
        rating_value_col=rating_value_col,
    )


def _require_ratings_table(schema: SchemaInfo) -> tuple[str, str, str]:
    if not (
        schema.ratings_table
        and schema.rating_movie_id_col
        and schema.rating_value_col
    ):
        raise DatabaseSchemaError(
            "Required table 'ratings' (with movieId and rating columns) was not "
            "found in the MovieLens database. Please ensure the shared MovieLens "
            "25M setup script imported both movies and ratings."
        )
    return schema.ratings_table, schema.rating_movie_id_col, schema.rating_value_col


def _row_to_movie_dict(row: sqlite3.Row, schema: SchemaInfo) -> dict[str, Any]:
    raw_genres = row[schema.genres_col] or ""
    genres_list = (
        [g for g in raw_genres.split("|") if g]
        if raw_genres and raw_genres != "(no genres listed)"
        else []
    )
    return {
        "movie_id": int(row[schema.movie_id_col]),
        "title": str(row[schema.title_col]),
        "genres": raw_genres,
        "genre_list": genres_list,
    }


def _resolve_movie(
    conn: sqlite3.Connection, schema: SchemaInfo, movie_title: str
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Resolve a user-supplied movie title to the best matching movie record.

    Prioritizes exact full-title match, then exact title match ignoring the
    ``(YYYY)`` suffix (e.g. ``Forrest Gump`` -> ``Forrest Gump (1994)``),
    then prefix match, then substring match. When multiple candidates tie in
    priority and the ratings table exists, selects the candidate with the most
    ratings so well-known originals are preferred over obscure matches.
    """
    cleaned = movie_title.strip()
    cleaned_lower = cleaned.lower()
    m_tbl = schema.movies_table
    id_col = schema.movie_id_col
    t_col = schema.title_col
    g_col = schema.genres_col

    rows = conn.execute(
        f'SELECT "{id_col}", "{t_col}", "{g_col}" '
        f'FROM "{m_tbl}" '
        f'WHERE lower("{t_col}") LIKE ? '
        f'ORDER BY length("{t_col}") ASC, "{id_col}" ASC '
        f"LIMIT 200",
        (f"%{cleaned_lower}%",),
    ).fetchall()

    if not rows:
        return None, []

    movies = [_row_to_movie_dict(row, schema) for row in rows]

    exact_full = [m for m in movies if m["title"].lower() == cleaned_lower]
    if len(exact_full) == 1:
        return exact_full[0], []

    exact_base = [
        m for m in movies if _strip_year(m["title"]).lower() == cleaned_lower
    ]
    if len(exact_base) == 1:
        others = [m for m in movies if m["movie_id"] != exact_base[0]["movie_id"]][:5]
        return exact_base[0], others

    candidates = exact_full or exact_base
    if not candidates:
        prefix = [m for m in movies if m["title"].lower().startswith(cleaned_lower)]
        candidates = prefix or movies

    if len(candidates) == 1:
        others = [m for m in movies if m["movie_id"] != candidates[0]["movie_id"]][:5]
        return candidates[0], others

    # Disambiguate ties by rating count (single batched query on up to 25 IDs).
    shortlist = candidates[:25]
    if schema.ratings_table and schema.rating_movie_id_col:
        placeholders = ",".join("?" for _ in shortlist)
        ids = [m["movie_id"] for m in shortlist]
        count_rows = conn.execute(
            f'SELECT "{schema.rating_movie_id_col}" AS mid, COUNT(*) AS cnt '
            f'FROM "{schema.ratings_table}" '
            f'WHERE "{schema.rating_movie_id_col}" IN ({placeholders}) '
            f'GROUP BY "{schema.rating_movie_id_col}"',
            ids,
        ).fetchall()
        counts = {int(r["mid"]): int(r["cnt"]) for r in count_rows}
        shortlist.sort(key=lambda m: (-counts.get(m["movie_id"], 0), m["movie_id"]))

    chosen = shortlist[0]
    others = [m for m in shortlist[1:6]]
    return chosen, others


def query_search_movies(
    query: str, limit: int = 10, db_path: Path | None = None
) -> dict[str, Any]:
    """Search movies by title (case-insensitive substring match)."""
    if not query or not query.strip():
        return {
            "status": "error",
            "error": "Search query must be a non-empty string.",
        }

    cleaned = query.strip()
    safe_limit = max(1, min(int(limit), 50))
    pattern = f"%{cleaned.lower()}%"
    prefix_pattern = f"{cleaned.lower()}%"

    with open_readonly_connection(db_path) as conn:
        schema = inspect_schema(conn)
        m_tbl = schema.movies_table
        id_col = schema.movie_id_col
        t_col = schema.title_col
        g_col = schema.genres_col

        total_matches = int(
            conn.execute(
                f'SELECT COUNT(*) FROM "{m_tbl}" WHERE lower("{t_col}") LIKE ?',
                (pattern,),
            ).fetchone()[0]
        )

        rows = conn.execute(
            f'SELECT "{id_col}", "{t_col}", "{g_col}" '
            f'FROM "{m_tbl}" '
            f'WHERE lower("{t_col}") LIKE ? '
            f"ORDER BY "
            f'CASE WHEN lower("{t_col}") = ? THEN 0 '
            f'     WHEN lower("{t_col}") LIKE ? THEN 1 '
            f"     ELSE 2 END, "
            f'"{t_col}" ASC '
            f"LIMIT ?",
            (pattern, cleaned.lower(), prefix_pattern, safe_limit),
        ).fetchall()

        movies = [_row_to_movie_dict(row, schema) for row in rows]

    return {
        "status": "ok",
        "query": cleaned,
        "total_matches": total_matches,
        "returned": len(movies),
        "movies": movies,
    }


def query_movie_count(db_path: Path | None = None) -> dict[str, Any]:
    """Return total number of movies in the database."""
    with open_readonly_connection(db_path) as conn:
        schema = inspect_schema(conn)
        total = int(
            conn.execute(f'SELECT COUNT(*) FROM "{schema.movies_table}"').fetchone()[0]
        )
    return {
        "status": "ok",
        "total_movies": total,
    }


def query_rating_count(db_path: Path | None = None) -> dict[str, Any]:
    """Return total number of ratings in the database."""
    with open_readonly_connection(db_path) as conn:
        schema = inspect_schema(conn)
        r_tbl, _, _ = _require_ratings_table(schema)
        total = int(conn.execute(f'SELECT COUNT(*) FROM "{r_tbl}"').fetchone()[0])
    return {
        "status": "ok",
        "total_ratings": total,
    }


def query_average_rating(
    movie_title: str, db_path: Path | None = None
) -> dict[str, Any]:
    """Calculate the average rating and summary stats for a specified movie."""
    if not movie_title or not movie_title.strip():
        return {
            "status": "error",
            "error": "movie_title must be a non-empty string.",
        }

    with open_readonly_connection(db_path) as conn:
        schema = inspect_schema(conn)
        r_tbl, r_mid, r_val = _require_ratings_table(schema)

        movie, other_matches = _resolve_movie(conn, schema, movie_title)
        if movie is None:
            return {
                "status": "not_found",
                "query": movie_title.strip(),
                "message": f"No movie found matching '{movie_title.strip()}'.",
            }

        row = conn.execute(
            f'SELECT COUNT("{r_val}") AS rating_count, '
            f'       AVG("{r_val}") AS avg_rating, '
            f'       MIN("{r_val}") AS min_rating, '
            f'       MAX("{r_val}") AS max_rating '
            f'FROM "{r_tbl}" '
            f'WHERE "{r_mid}" = ?',
            (movie["movie_id"],),
        ).fetchone()

        rating_count = int(row["rating_count"] or 0)
        avg_rating = (
            round(float(row["avg_rating"]), 4)
            if row["avg_rating"] is not None
            else None
        )
        min_rating = float(row["min_rating"]) if row["min_rating"] is not None else None
        max_rating = float(row["max_rating"]) if row["max_rating"] is not None else None

    result: dict[str, Any] = {
        "status": "ok",
        "query": movie_title.strip(),
        "movie": movie,
        "rating_count": rating_count,
        "average_rating": avg_rating,
        "min_rating": min_rating,
        "max_rating": max_rating,
    }
    if other_matches:
        result["other_matching_movies"] = [
            {"movie_id": m["movie_id"], "title": m["title"]} for m in other_matches
        ]
    return result


def query_rating_distribution(
    movie_title: str | None = None, db_path: Path | None = None
) -> dict[str, Any]:
    """Return rating counts and percentages for a movie or the entire database."""
    cleaned_title = movie_title.strip() if movie_title else ""

    with open_readonly_connection(db_path) as conn:
        schema = inspect_schema(conn)
        r_tbl, r_mid, r_val = _require_ratings_table(schema)

        movie: dict[str, Any] | None = None
        other_matches: list[dict[str, Any]] = []

        if cleaned_title:
            movie, other_matches = _resolve_movie(conn, schema, cleaned_title)
            if movie is None:
                return {
                    "status": "not_found",
                    "scope": "movie",
                    "query": cleaned_title,
                    "message": f"No movie found matching '{cleaned_title}'.",
                }
            rows = conn.execute(
                f'SELECT "{r_val}" AS rating, COUNT(*) AS cnt '
                f'FROM "{r_tbl}" '
                f'WHERE "{r_mid}" = ? '
                f'GROUP BY "{r_val}" '
                f'ORDER BY "{r_val}" ASC',
                (movie["movie_id"],),
            ).fetchall()
            scope = "movie"
        else:
            rows = conn.execute(
                f'SELECT "{r_val}" AS rating, COUNT(*) AS cnt '
                f'FROM "{r_tbl}" '
                f'GROUP BY "{r_val}" '
                f'ORDER BY "{r_val}" ASC'
            ).fetchall()
            scope = "database"

    total_ratings = sum(int(r["cnt"]) for r in rows)
    distribution = []
    for r in rows:
        cnt = int(r["cnt"])
        pct = round((cnt / total_ratings) * 100.0, 2) if total_ratings > 0 else 0.0
        distribution.append(
            {
                "rating": float(r["rating"]),
                "count": cnt,
                "percentage": pct,
                "percentage_label": f"{pct:.2f}%",
            }
        )

    result: dict[str, Any] = {
        "status": "ok",
        "scope": scope,
        "total_ratings": total_ratings,
        "distribution": distribution,
    }
    if movie is not None:
        result["query"] = cleaned_title
        result["movie"] = movie
    if other_matches:
        result["other_matching_movies"] = [
            {"movie_id": m["movie_id"], "title": m["title"]} for m in other_matches
        ]
    return result


def query_genre_count(genre: str, db_path: Path | None = None) -> dict[str, Any]:
    """Return the number of movies belonging to a specified genre."""
    if not genre or not genre.strip():
        return {
            "status": "error",
            "error": "genre must be a non-empty string.",
        }

    cleaned = genre.strip()
    token_pattern = f"%|{cleaned.lower()}|%"

    with open_readonly_connection(db_path) as conn:
        schema = inspect_schema(conn)
        m_tbl = schema.movies_table
        g_col = schema.genres_col

        count = int(
            conn.execute(
                f'SELECT COUNT(*) FROM "{m_tbl}" '
                f"WHERE ('|' || lower(\"{g_col}\") || '|') LIKE ?",
                (token_pattern,),
            ).fetchone()[0]
        )

        result: dict[str, Any] = {
            "status": "ok",
            "genre": cleaned,
            "movie_count": count,
        }

        if count == 0:
            raw_rows = conn.execute(
                f'SELECT DISTINCT "{g_col}" FROM "{m_tbl}"'
            ).fetchall()
            available_genres: set[str] = set()
            for r in raw_rows:
                val = r[0] or ""
                for part in val.split("|"):
                    if part and part != "(no genres listed)":
                        available_genres.add(part)
            result["available_genres"] = sorted(available_genres)

    return result
