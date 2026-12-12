"""Configuration and runtime preflight checks for CrewAI Multi-Agent Orchestration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import requests

PROJECT_DIR = Path(__file__).resolve().parent
CODEBASE_ROOT = PROJECT_DIR.parent
SHARED_DATA_DIR = CODEBASE_ROOT / "shared_data"
DEFAULT_DB_PATH = Path(
    os.getenv("MOVIELENS_DB_PATH", str(SHARED_DATA_DIR / "movielens.db"))
)
SHARED_SETUP_SCRIPT = SHARED_DATA_DIR / "setup_movielens_db.py"

DEFAULT_OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
).rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")


@dataclass(frozen=True)
class OllamaStatus:
    """Result of checking local Ollama server and model availability."""

    running: bool
    model_available: bool
    base_url: str
    model: str
    installed_models: List[str]
    error: Optional[str] = None


def missing_database_instructions(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Return actionable instructions when the shared MovieLens SQLite database is missing."""
    return (
        f"Shared MovieLens SQLite database was not found at:\n"
        f"  {db_path}\n\n"
        f"To create the shared MovieLens 25M database without duplicating data across projects,\n"
        f"run the shared database setup script from the Project Codebase directory:\n"
        f"  python \"{SHARED_SETUP_SCRIPT}\"\n\n"
        f"Or point to an existing movielens.db file via MOVIELENS_DB_PATH or --db."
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


def check_ollama_status(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: float = 5.0,
) -> OllamaStatus:
    """Check whether local Ollama is reachable and whether the requested model is pulled."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        return OllamaStatus(
            running=False,
            model_available=False,
            base_url=base_url,
            model=model,
            installed_models=[],
            error=(
                f"Could not connect to Ollama at {base_url}: {exc}\n"
                f"Start Ollama first with: ollama serve"
            ),
        )

    payload = response.json()
    installed_models = [
        item.get("name", "")
        for item in payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    ]
    available = any(_model_matches(model, name) for name in installed_models)

    error = None
    if not available:
        error = (
            f"Ollama is running at {base_url}, but model '{model}' is not installed.\n"
            f"Pull it locally with:\n"
            f"  ollama pull {model}"
        )

    return OllamaStatus(
        running=True,
        model_available=available,
        base_url=base_url,
        model=model,
        installed_models=installed_models,
        error=error,
    )
