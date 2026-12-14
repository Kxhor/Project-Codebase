"""Centralized configuration for the CrewAI Game Multi-Agent System."""

from __future__ import annotations

import os
from pathlib import Path

# Keep execution strictly local: disable external telemetry and cloud tracing by default.
os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

# Ensure loopback traffic to local Ollama bypasses any session HTTP proxy.
for _no_proxy_var in ("NO_PROXY", "no_proxy"):
    _existing = [
        item.strip()
        for item in os.environ.get(_no_proxy_var, "").split(",")
        if item.strip()
    ]
    for _host in ("localhost", "127.0.0.1", "::1"):
        if _host not in _existing:
            _existing.append(_host)
    os.environ[_no_proxy_var] = ",".join(_existing)

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_DB_PATH: Path = DATA_DIR / "games.db"
MCP_SERVER_SCRIPT: Path = PROJECT_ROOT / "mcp_server.py"


def _ensure_accessible_crewai_storage() -> None:
    """Redirect CrewAI local storage only if the default Windows LOCALAPPDATA path is inaccessible."""
    if os.name == "nt":
        current_local = os.environ.get("LOCALAPPDATA")
        if current_local:
            probe = Path(current_local) / "crewai" / "credentials" / "secret.key"
            try:
                if probe.exists():
                    with open(probe, "rb"):
                        return
                probe.parent.mkdir(parents=True, exist_ok=True)
                return
            except OSError:
                fallback = PROJECT_ROOT / ".crewai_local"
                fallback.mkdir(parents=True, exist_ok=True)
                os.environ["LOCALAPPDATA"] = str(fallback)


_ensure_accessible_crewai_storage()

# Allow environment override for testing or custom deployments
DB_PATH: Path = Path(os.environ.get("GAME_DB_PATH", str(DEFAULT_DB_PATH)))

# Genuine public dataset source metadata (CC0-1.0 Public Domain, derived from RAWG API)
DATASET_NAME: str = "RAWG Video Games Dataset (atalaydenknalbant/video-games-dataset)"
DATASET_SOURCE_URL: str = "https://huggingface.co/datasets/atalaydenknalbant/video-games-dataset"
DATASET_PARQUET_URL: str = (
    "https://huggingface.co/datasets/atalaydenknalbant/video-games-dataset"
    "/resolve/main/videogames_data.parquet"
)
DATASET_LICENSE: str = "CC0-1.0 (Public Domain Dedication); upstream game metadata from RAWG API (https://rawg.io/apidocs)"

# Local Ollama LLM settings (no external API keys)
OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL_NAME: str = os.environ.get("OLLAMA_MODEL_NAME", "qwen2.5:1.5b")
CREWAI_LLM_MODEL: str = f"ollama/{OLLAMA_MODEL_NAME}"
LLM_TEMPERATURE: float = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
OLLAMA_TIMEOUT_SECONDS: int = int(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "15"))

# Search and MCP settings
DEFAULT_SEARCH_LIMIT: int = 25
MAX_SEARCH_LIMIT: int = 100
MCP_TOOL_TIMEOUT_SECONDS: int = 30
PRIMARY_DEMO_QUERY: str = "Minecraft Story Mode"
