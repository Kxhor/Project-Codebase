"""Read-only SQLite access layer for the shared MovieLens 25M database."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from config import SHARED_DB_PATH

_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}(?:[-–]\d{4})?\)\s*$")
_TRAILING_ARTICLE_RE = re.compile(r"^(.*),\s*(the|a|an)$", re.IGNORECASE)
_LEADING_ARTICLE_RE = re.compile(r"^(the|a|an)\s+(.*)$", re.IGNORECASE)


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def strip_release_year(title: str) -> str:
    """Remove a trailing MovieLens release year such as ' (1995)'."""
    return _normalize_whitespace(_YEAR_SUFFIX_RE.sub("", title))


def normalize_title(title: str) -> str:
    """Normalize a movie title for case-insensitive, year-agnostic comparison."""
    cleaned = strip_release_year(title).lower()
    match = _TRAILING_ARTICLE_RE.match(cleaned)
    if match:
        cleaned = f"{match.group(2).lower()} {match.group(1).strip()}"
    return _normalize_whitespace(cleaned)


def get_readonly_connection(db_path: Path | str = SHARED_DB_PATH) -> sqlite3.Connection:
    """Open a strict read-only SQLite connection to the MovieLens database."""
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"MovieLens SQLite database not found at: {resolved}"
        )
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def verify_database(db_path: Path | str = SHARED_DB_PATH) -> dict[str, Any]:
    """Verify database existence and required movies/ratings tables."""
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        return {
            "ok": False,
            "db_path": str(resolved),
            "error": f"Database file not found at {resolved}",
            "tables": [],
        }

    try:
        with get_readonly_connection(resolved) as conn:
            tables = sorted(
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            )
            missing = sorted({"movies", "ratings"} - set(tables))
            if missing:
                return {
                    "ok": False,
                    "db_path": str(resolved),
                    "error": f"Missing required table(s): {', '.join(missing)}",
                    "tables": tables,
                }
            movie_count = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
            return {
                "ok": True,
                "db_path": str(resolved),
                "tables": tables,
                "total_movies": int(movie_count),
            }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "db_path": str(resolved),
            "error": f"SQLite error: {exc}",
            "tables": [],
        }


def _candidate_title_patterns(query: str) -> list[str]:
    """Build SQL LIKE patterns that handle both standard and inverted-article MovieLens titles."""
    cleaned = _normalize_whitespace(query)
    if not cleaned:
        return []

    patterns = [f"%{cleaned}%"]
    base = strip_release_year(cleaned)
    if base and base.lower() != cleaned.lower():
        patterns.append(f"%{base}%")

    lead_match = _LEADING_ARTICLE_RE.match(base)
    if lead_match:
        inverted = f"{lead_match.group(2).strip()}, {lead_match.group(1)}"
        patterns.append(f"%{inverted}%")

    seen: set[str] = set()
    unique: list[str] = []
    for pat in patterns:
        key = pat.lower()
        if key not in seen:
            seen.add(key)
            unique.append(pat)
    return unique


def _fetch_title_candidates(conn: sqlite3.Connection, query: str) -> list[dict[str, Any]]:
    """Query distinct movie rows matching any candidate title pattern."""
    patterns = _candidate_title_patterns(query)
    if not patterns:
        return []

    where_clauses = " OR ".join("LOWER(title) LIKE LOWER(?)" for _ in patterns)
    rows = conn.execute(
        f"SELECT movie_id, title, genres FROM movies WHERE {where_clauses}",
        patterns,
    ).fetchall()

    deduped: dict[int, dict[str, Any]] = {}
    for row in rows:
        movie_id = int(row["movie_id"])
        if movie_id not in deduped:
            deduped[movie_id] = {
                "movie_id": movie_id,
                "title": row["title"],
                "genres": row["genres"],
            }
    return list(deduped.values())


def _rank_title_matches(
    candidates: list[dict[str, Any]], query: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition candidates into exact-full, exact-base (year-agnostic), and partial matches."""
    query_full = _normalize_whitespace(query).lower()
    query_norm = normalize_title(query)

    exact_full: list[dict[str, Any]] = []
    exact_base: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []

    for movie in candidates:
        title_full = _normalize_whitespace(movie["title"]).lower()
        title_norm = normalize_title(movie["title"])
        if title_full == query_full:
            exact_full.append(movie)
        elif title_norm == query_norm:
            exact_base.append(movie)
        else:
            partial.append(movie)

    exact_full.sort(key=lambda m: (m["title"].lower(), m["movie_id"]))
    exact_base.sort(key=lambda m: (m["title"].lower(), m["movie_id"]))
    partial.sort(key=lambda m: (len(m["title"]), m["title"].lower(), m["movie_id"]))
    return exact_full, exact_base, partial


def _select_target_movies(
    conn: sqlite3.Connection, title: str, max_fallback: int = 5
) -> tuple[str, list[dict[str, Any]]]:
    """Select the exact movie(s) for metric lookups without mixing in unrelated sequels."""
    candidates = _fetch_title_candidates(conn, title)
    if not candidates:
        return "none", []

    exact_full, exact_base, partial = _rank_title_matches(candidates, title)
    if exact_full:
        return "exact_title", exact_full
    if exact_base:
        return "exact_base_title", exact_base
    return "partial_match", partial[:max_fallback]


def search_movies_by_title(
    title: str, limit: int = 10, db_path: Path | str = SHARED_DB_PATH
) -> dict[str, Any]:
    """Search movies by title (case-insensitive) and return deduplicated matches."""
    cleaned = _normalize_whitespace(title)
    if not cleaned:
        return {
            "status": "error",
            "error": "Movie title search query must not be empty.",
            "query": title,
            "total_matches": 0,
            "movies": [],
        }

    safe_limit = max(1, min(int(limit), 50))
    with get_readonly_connection(db_path) as conn:
        candidates = _fetch_title_candidates(conn, cleaned)
        exact_full, exact_base, partial = _rank_title_matches(candidates, cleaned)
        ranked = exact_full + exact_base + partial
        return {
            "status": "ok",
            "query": cleaned,
            "total_matches": len(ranked),
            "returned": min(len(ranked), safe_limit),
            "movies": ranked[:safe_limit],
        }


def get_total_movie_count(db_path: Path | str = SHARED_DB_PATH) -> dict[str, Any]:
    """Return the exact total number of distinct movies in the movies table."""
    with get_readonly_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    return {"status": "ok", "total_movies": int(count)}


def get_total_rating_count(db_path: Path | str = SHARED_DB_PATH) -> dict[str, Any]:
    """Return the exact total number of user ratings in the ratings table."""
    with get_readonly_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
    return {"status": "ok", "total_ratings": int(count)}


def get_movie_count_by_genre(
    genre: str | None = None, db_path: Path | str = SHARED_DB_PATH
) -> dict[str, Any]:
    """Return the movie count for a specific genre, or counts for all genres when omitted."""
    cleaned = _normalize_whitespace(genre or "")
    with get_readonly_connection(db_path) as conn:
        if not cleaned or cleaned.lower() == "all":
            genre_counter: Counter[str] = Counter()
            for row in conn.execute("SELECT genres FROM movies"):
                for token in row["genres"].split("|"):
                    token = token.strip()
                    if token:
                        genre_counter[token] += 1
            genres_sorted = [
                {"genre": g, "movie_count": c}
                for g, c in sorted(genre_counter.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            return {"status": "ok", "genres": genres_sorted}

        # Exact pipe-delimited genre token match avoids partial substring collisions.
        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM movies
            WHERE ('|' || LOWER(genres) || '|') LIKE '%|' || LOWER(?) || '|%'
            """,
            (cleaned,),
        ).fetchone()[0]

        return {
            "status": "ok",
            "genre": cleaned,
            "movie_count": int(count),
        }


def get_movie_rating_count(
    title: str, db_path: Path | str = SHARED_DB_PATH
) -> dict[str, Any]:
    """Return the exact rating count for the matched movie(s) without double-counting."""
    cleaned = _normalize_whitespace(title)
    if not cleaned:
        return {
            "status": "error",
            "error": "Movie title must not be empty.",
            "query": title,
            "match_type": "none",
            "movies": [],
        }

    with get_readonly_connection(db_path) as conn:
        match_type, selected = _select_target_movies(conn, cleaned)
        if not selected:
            return {
                "status": "not_found",
                "message": f"No movie found matching '{cleaned}'.",
                "query": cleaned,
                "match_type": "none",
                "movies": [],
            }

        results: list[dict[str, Any]] = []
        for movie in selected:
            rating_count = conn.execute(
                "SELECT COUNT(*) FROM ratings WHERE movie_id = ?",
                (movie["movie_id"],),
            ).fetchone()[0]
            results.append(
                {
                    "movie_id": movie["movie_id"],
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "rating_count": int(rating_count),
                }
            )
        results.sort(key=lambda item: (-item["rating_count"], item["movie_id"]))
        return {
            "status": "ok",
            "query": cleaned,
            "match_type": match_type,
            "movies": results,
        }


def get_average_movie_rating(
    title: str, db_path: Path | str = SHARED_DB_PATH
) -> dict[str, Any]:
    """Return average, min, max, and total rating count for matched movie(s)."""
    cleaned = _normalize_whitespace(title)
    if not cleaned:
        return {
            "status": "error",
            "error": "Movie title must not be empty.",
            "query": title,
            "match_type": "none",
            "movies": [],
        }

    with get_readonly_connection(db_path) as conn:
        match_type, selected = _select_target_movies(conn, cleaned)
        if not selected:
            return {
                "status": "not_found",
                "message": f"No movie found matching '{cleaned}'.",
                "query": cleaned,
                "match_type": "none",
                "movies": [],
            }

        results: list[dict[str, Any]] = []
        for movie in selected:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS rating_count,
                    AVG(rating) AS average_rating,
                    MIN(rating) AS min_rating,
                    MAX(rating) AS max_rating
                FROM ratings
                WHERE movie_id = ?
                """,
                (movie["movie_id"],),
            ).fetchone()
            rating_count = int(row["rating_count"])
            results.append(
                {
                    "movie_id": movie["movie_id"],
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "rating_count": rating_count,
                    "average_rating": (
                        round(float(row["average_rating"]), 4)
                        if rating_count > 0 and row["average_rating"] is not None
                        else None
                    ),
                    "min_rating": float(row["min_rating"]) if rating_count > 0 else None,
                    "max_rating": float(row["max_rating"]) if rating_count > 0 else None,
                }
            )
        results.sort(key=lambda item: (-item["rating_count"], item["movie_id"]))
        return {
            "status": "ok",
            "query": cleaned,
            "match_type": match_type,
            "movies": results,
        }


def _build_rating_distribution(rows: list[sqlite3.Row]) -> tuple[int, list[dict[str, Any]]]:
    total = sum(int(row["rating_count"]) for row in rows)
    distribution = []
    for row in rows:
        cnt = int(row["rating_count"])
        pct = round(cnt * 100.0 / total, 2) if total > 0 else 0.0
        distribution.append(
            {
                "rating": float(row["rating"]),
                "count": cnt,
                "percentage": pct,
                "percentage_label": f"{pct:.2f}%",
            }
        )
    return total, distribution


def get_rating_distribution(
    title: str | None = None, db_path: Path | str = SHARED_DB_PATH
) -> dict[str, Any]:
    """Return rating value distribution (0.5 to 5.0) for a movie or the whole database."""
    cleaned = _normalize_whitespace(title or "")
    with get_readonly_connection(db_path) as conn:
        if not cleaned:
            rows = conn.execute(
                """
                SELECT rating, COUNT(*) AS rating_count
                FROM ratings
                GROUP BY rating
                ORDER BY rating ASC
                """
            ).fetchall()
            total, distribution = _build_rating_distribution(rows)
            return {
                "status": "ok",
                "scope": "database",
                "total_ratings": total,
                "distribution": distribution,
            }

        match_type, selected = _select_target_movies(conn, cleaned, max_fallback=1)
        if not selected:
            return {
                "status": "not_found",
                "message": f"No movie found matching '{cleaned}'.",
                "scope": "movie",
                "query": cleaned,
                "match_type": "none",
                "movie": None,
                "total_ratings": 0,
                "distribution": [],
            }

        movie_counts = []
        for movie in selected:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM ratings WHERE movie_id = ?",
                (movie["movie_id"],),
            ).fetchone()[0]
            movie_counts.append((int(cnt), movie))
        movie_counts.sort(key=lambda pair: (-pair[0], pair[1]["movie_id"]))
        chosen = movie_counts[0][1]

        rows = conn.execute(
            """
            SELECT rating, COUNT(*) AS rating_count
            FROM ratings
            WHERE movie_id = ?
            GROUP BY rating
            ORDER BY rating ASC
            """,
            (chosen["movie_id"],),
        ).fetchall()
        total, distribution = _build_rating_distribution(rows)
        return {
            "status": "ok",
            "scope": "movie",
            "query": cleaned,
            "match_type": match_type,
            "movie": chosen,
            "total_ratings": total,
            "distribution": distribution,
        }
