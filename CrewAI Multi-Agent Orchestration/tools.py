"""Reusable read-only SQLite tools for CrewAI agents.

All input schemas use flat primitive JSON types (avoiding nullable `anyOf` unions)
so compact local models such as Ollama `qwen2.5:1.5b` emit clean native tool calls.
"""

from __future__ import annotations

import json
from typing import List, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from database import MovieLensDatabase, UnsafeSQLError


class EmptyToolInput(BaseModel):
    """Empty input schema for parameterless tools."""


class GenreCountInput(BaseModel):
    """Input schema for counting movies in a specific genre."""

    genre: str = Field(
        ...,
        description="Genre name to count, such as 'Comedy', 'Action', 'Drama', or 'Sci-Fi'.",
    )


class SearchMoviesInput(BaseModel):
    """Input schema for searching movies in the MovieLens database."""

    title: str = Field(
        default="",
        description="Substring to match in movie titles (leave empty for any title).",
    )
    genre: str = Field(
        default="",
        description="Genre substring to match such as 'Action' or 'Comedy' (leave empty for any genre).",
    )
    year: int = Field(
        default=0,
        ge=0,
        description="4-digit release year to filter by such as 1995 (use 0 for any year).",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of matching movies to return (1 to 50).",
    )


class ReadOnlySQLInput(BaseModel):
    """Input schema for executing a validated read-only SQL SELECT query."""

    sql: str = Field(
        ...,
        description=(
            "A single read-only SQLite SELECT or WITH query against the MovieLens database, "
            "for example: SELECT COUNT(*) AS total_movies FROM movies"
        ),
    )
    max_rows: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum number of rows to return (1 to 100).",
    )


class CountMoviesTool(BaseTool):
    """Read-only tool that counts all movies in the MovieLens SQLite database."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "count_movies"
    description: str = (
        "Count the exact total number of movies in the MovieLens SQLite database "
        "by executing SELECT COUNT(*) FROM movies."
    )
    args_schema: Type[BaseModel] = EmptyToolInput
    db: MovieLensDatabase

    def _run(self) -> str:
        count = self.db.get_movie_count()
        payload = {
            "operation": "count_all_movies",
            "sql": "SELECT COUNT(*) AS total_movies FROM movies",
            "movie_count": count,
        }
        return json.dumps(payload, indent=2)


class CountMoviesByGenreTool(BaseTool):
    """Read-only tool that counts movies matching a genre in the MovieLens database."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "count_movies_by_genre"
    description: str = (
        "Count movies in the MovieLens SQLite database that belong to a specific genre "
        "(for example: Comedy, Action, Drama, Sci-Fi)."
    )
    args_schema: Type[BaseModel] = GenreCountInput
    db: MovieLensDatabase

    def _run(self, genre: str) -> str:
        clean_genre = genre.strip()
        count = self.db.count_movies_by_genre(clean_genre)
        payload = {
            "operation": "count_movies_by_genre",
            "sql": "SELECT COUNT(*) AS genre_count FROM movies WHERE LOWER(genres) LIKE ?",
            "genre": clean_genre,
            "movie_count": count,
        }
        return json.dumps(payload, indent=2)


class SearchMoviesTool(BaseTool):
    """Read-only tool that searches movies by title, genre, or release year."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "search_movies"
    description: str = (
        "Search the MovieLens SQLite movies table by title substring, genre, and/or "
        "4-digit release year. Returns matching movie rows."
    )
    args_schema: Type[BaseModel] = SearchMoviesInput
    db: MovieLensDatabase

    def _run(
        self,
        title: str = "",
        genre: str = "",
        year: int = 0,
        limit: int = 10,
    ) -> str:
        year_filter = year if year > 0 else None
        rows = self.db.search_movies(
            title=title or None,
            genre=genre or None,
            year=year_filter,
            limit=limit,
        )
        payload = {
            "operation": "search_movies",
            "filters": {
                "title": title or None,
                "genre": genre or None,
                "year": year_filter,
                "limit": limit,
            },
            "returned_count": len(rows),
            "movies": rows,
        }
        return json.dumps(payload, indent=2)


class GetDatabaseSchemaTool(BaseTool):
    """Read-only tool that returns tables and columns in the MovieLens database."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "get_database_schema"
    description: str = (
        "Inspect the tables and column definitions in the MovieLens SQLite database."
    )
    args_schema: Type[BaseModel] = EmptyToolInput
    db: MovieLensDatabase

    def _run(self) -> str:
        schema = self.db.get_schema()
        return json.dumps({"tables": schema}, indent=2)


class RunReadOnlySQLTool(BaseTool):
    """Read-only tool that executes a validated SQL SELECT query against SQLite."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "execute_readonly_sql"
    description: str = (
        "Execute a single read-only SQL SELECT (or WITH) query against the MovieLens "
        "SQLite database. Use this for aggregations, grouping, or custom lookups."
    )
    args_schema: Type[BaseModel] = ReadOnlySQLInput
    db: MovieLensDatabase

    def _run(self, sql: str, max_rows: int = 25) -> str:
        try:
            result = self.db.execute_readonly_sql(sql, max_rows=max_rows)
            return json.dumps(result, indent=2)
        except UnsafeSQLError as exc:
            return json.dumps({"error": f"Blocked unsafe SQL: {exc}"})
        except Exception as exc:
            return json.dumps({"error": f"SQLite query error: {exc}"})


def create_movielens_tools(db: MovieLensDatabase) -> List[BaseTool]:
    """Create the reusable suite of read-only MovieLens SQLite tools."""
    return [
        CountMoviesTool(db=db),
        CountMoviesByGenreTool(db=db),
        SearchMoviesTool(db=db),
        GetDatabaseSchemaTool(db=db),
        RunReadOnlySQLTool(db=db),
    ]
