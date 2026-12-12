"""Central configuration for the AI Agent with MCP and Streamlit GUI project."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_DB_PATH = Path(
    os.environ.get(
        "MOVIELENS_DB_PATH",
        str(PROJECT_ROOT.parent / "shared_data" / "movielens.db"),
    )
).resolve()

MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server.py"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_TIMEOUT_SECONDS = int(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "120"))
