"""Configuration and runtime preflight checks for CrewAI MCP Server Integration."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests

PROJECT_DIR = Path(__file__).resolve().parent
CODEBASE_ROOT = PROJECT_DIR.parent
SHARED_DATA_DIR = CODEBASE_ROOT / "shared_data"
DEFAULT_DB_PATH = Path(
    os.getenv("MOVIELENS_DB_PATH", str(SHARED_DATA_DIR / "movielens.db"))
)
SHARED_SETUP_SCRIPT = SHARED_DATA_DIR / "setup_movielens_db.py"

PROJECT_7_DIR = CODEBASE_ROOT / "MCP Database Integration"
DEFAULT_MCP_SERVER_SCRIPT = Path(
    os.getenv("MOVIELENS_MCP_SERVER_SCRIPT", str(PROJECT_7_DIR / "mcp_server.py"))
)

DEFAULT_OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
).rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")


class DatabaseUnavailableError(FileNotFoundError):
    """Raised when the shared MovieLens SQLite database is missing or invalid."""


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama service or required model is unavailable."""


@dataclass(frozen=True)
class DatabaseStatus:
    """Result of verifying read-only availability of the shared MovieLens SQLite DB."""

    available: bool
    db_path: Path
    tables: list[str]
    read_only: bool = True
    error: str | None = None


@dataclass(frozen=True)
class OllamaStatus:
    """Result of checking local Ollama server and model availability."""

    running: bool
    model_available: bool
    base_url: str
    model: str
    installed_models: list[str]
    error: str | None = None


def configure_local_environment() -> None:
    """Configure environment variables for 100% local execution without telemetry or proxy interference."""
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    # Ensure local Ollama traffic bypasses any HTTP/HTTPS proxy configured in the shell.
    for env_key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(env_key, "")
        entries = [item.strip() for item in existing.split(",") if item.strip()]
        for host in ("localhost", "127.0.0.1"):
            if host not in entries:
                entries.append(host)
        os.environ[env_key] = ",".join(entries)


def missing_database_instructions(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Return actionable instructions when the shared MovieLens SQLite database is missing."""
    return (
        f"Shared MovieLens SQLite database was not found at:\n"
        f"  {db_path}\n\n"
        f"This project reuses the shared MovieLens 25M database without duplicating it.\n"
        f"Create it once from the Project Codebase directory with:\n"
        f'  python "{SHARED_SETUP_SCRIPT}"\n\n'
        f"Or point to an existing movielens.db file via MOVIELENS_DB_PATH or --db."
    )


def missing_mcp_server_instructions(
    server_script: Path = DEFAULT_MCP_SERVER_SCRIPT,
) -> str:
    """Return actionable instructions when the Project 7 FastMCP server script is missing."""
    return (
        f"FastMCP MovieLens server script was not found at:\n"
        f"  {server_script}\n\n"
        f"Ensure Project 7 ('MCP Database Integration/mcp_server.py') exists in the "
        f"parent Project Codebase directory or override via MOVIELENS_MCP_SERVER_SCRIPT / --mcp-server."
    )


def check_database_availability(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> DatabaseStatus:
    """Verify the shared SQLite database exists and exposes expected MovieLens tables in read-only mode.

    Used strictly for preflight diagnostics; CrewAI agents never query SQLite directly
    and must access the database exclusively through the MCP server.
    """
    resolved = Path(db_path).expanduser().resolve()
    if not resolved.is_file():
        return DatabaseStatus(
            available=False,
            db_path=resolved,
            tables=[],
            error=missing_database_instructions(resolved),
        )

    uri = f"{resolved.as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=10.0)
        conn.execute("PRAGMA query_only = ON")
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
        ).fetchall()
        tables = [str(row[0]) for row in rows]
    except sqlite3.Error as exc:
        return DatabaseStatus(
            available=False,
            db_path=resolved,
            tables=[],
            error=f"Failed to open MovieLens SQLite database at {resolved}: {exc}",
        )
    finally:
        if conn is not None:
            conn.close()

    lower_tables = {t.lower() for t in tables}
    if "movies" not in lower_tables:
        return DatabaseStatus(
            available=False,
            db_path=resolved,
            tables=tables,
            error=(
                f"SQLite database at {resolved} is missing the required 'movies' table "
                f"(found tables: {tables})."
            ),
        )

    return DatabaseStatus(
        available=True,
        db_path=resolved,
        tables=tables,
        read_only=True,
    )


def _model_matches(requested: str, installed: str) -> bool:
    """Return True if an installed Ollama model tag satisfies the requested model name."""
    req = requested.strip().lower()
    inst = installed.strip().lower()
    if req == inst:
        return True
    if ":" not in req and inst == f"{req}:latest":
        return True
    return False


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def check_ollama_status(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: float = 5.0,
) -> OllamaStatus:
    """Check whether local Ollama is reachable and whether the requested model is installed."""
    normalized_url = base_url.rstrip("/")
    url = f"{normalized_url}/api/tags"
    session = requests.Session()
    if _is_localhost_url(normalized_url):
        session.trust_env = False

    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        return OllamaStatus(
            running=False,
            model_available=False,
            base_url=normalized_url,
            model=model,
            installed_models=[],
            error=(
                f"Could not connect to Ollama at {normalized_url}: {exc}\n"
                f"Start Ollama locally first with: ollama serve"
            ),
        )
    finally:
        session.close()

    installed_models = [
        item.get("name", "")
        for item in payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    ]
    available = any(_model_matches(model, name) for name in installed_models)

    error = None
    if not available:
        error = (
            f"Ollama is running at {normalized_url}, but model '{model}' is not installed.\n"
            f"Pull it locally with:\n"
            f"  ollama pull {model}"
        )

    return OllamaStatus(
        running=True,
        model_available=available,
        base_url=normalized_url,
        model=model,
        installed_models=installed_models,
        error=error,
    )
