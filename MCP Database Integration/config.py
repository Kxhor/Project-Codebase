"""Shared configuration and path resolution for MCP Database Integration."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CODEBASE_DIR = PROJECT_DIR.parent
SHARED_DATA_DIR = CODEBASE_DIR / "shared_data"
DEFAULT_DB_PATH = SHARED_DATA_DIR / "movielens.db"
SHARED_SETUP_SCRIPT = SHARED_DATA_DIR / "setup_movielens_db.py"
MCP_SERVER_SCRIPT = PROJECT_DIR / "mcp_server.py"

DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

EXAMPLE_QUERIES: list[str] = [
    "How many movies are in the database?",
    "Search for movies containing the word Batman.",
    "How many ratings are available?",
    "What is the average rating of Forrest Gump?",
    "Show the rating distribution of Toy Story.",
    "How many comedy movies are available?",
]


def get_db_path() -> Path:
    """Resolve the MovieLens SQLite database path.

    Honors the ``MOVIELENS_DB_PATH`` environment variable (useful for tests or
    custom overrides) and otherwise defaults to the shared MovieLens 25M
    database at ``Project Codebase/shared_data/movielens.db``.
    """
    override = os.environ.get("MOVIELENS_DB_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_DB_PATH


def get_missing_db_instructions(db_path: Path | None = None) -> str:
    """Return clear instructions for creating the shared MovieLens database."""
    target = db_path or get_db_path()
    return (
        f"MovieLens SQLite database not found at:\n  {target}\n\n"
        "This project uses the existing shared MovieLens 25M database "
        "(Project Codebase/shared_data/movielens.db) and will not create a "
        "duplicate database.\n\n"
        "To initialize the shared database with MovieLens 25M movies and ratings, "
        "run the shared MovieLens database setup script:\n"
        "  python ../shared_data/setup_movielens_db.py\n"
    )
