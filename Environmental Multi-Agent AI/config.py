"""Central configuration and local-runtime health checks for the Environmental Multi-Agent AI system."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

PROJECT_DIR = Path(__file__).resolve().parent
SHARED_DATA_DIR = PROJECT_DIR.parent / "shared_data"
DEFAULT_DB_PATH = SHARED_DATA_DIR / "air_quality.db"
MCP_SERVER_SCRIPT = PROJECT_DIR / "mcp_server.py"
MCP_SERVER_NAME = "environmental_air_quality"

MISSING_VALUE_SENTINEL: float = -200.0
DEFAULT_RECORD_LIMIT: int = 20
MAX_RECORD_LIMIT: int = 200

MEASUREMENT_COLUMNS: tuple[str, ...] = (
    "co_gt",
    "pt08_s1_co",
    "nmhc_gt",
    "c6h6_gt",
    "pt08_s2_nmhc",
    "nox_gt",
    "pt08_s3_nox",
    "no2_gt",
    "pt08_s4_no2",
    "pt08_s5_o3",
    "temperature_c",
    "relative_humidity_pct",
    "absolute_humidity",
)

# Keep CrewAI execution strictly local without external telemetry calls.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")


def _ensure_localhost_no_proxy() -> None:
    """Ensure local Ollama HTTP traffic on localhost/127.0.0.1 is not sent to external proxies."""
    for key in ("NO_PROXY", "no_proxy"):
        existing = [item.strip() for item in os.environ.get(key, "").split(",") if item.strip()]
        for host in ("localhost", "127.0.0.1"):
            if host not in existing:
                existing.append(host)
        os.environ[key] = ",".join(existing)


_ensure_localhost_no_proxy()


def _ensure_accessible_crewai_storage() -> None:
    """Ensure CrewAI's local credential directory is readable/writable.

    CrewAI initializes a local TokenManager under LOCALAPPDATA (Windows) or
    HOME/XDG_DATA_HOME (Unix) at import time. If the default OS profile path is
    restricted (for example inside a sandboxed CI runner), redirect LOCALAPPDATA
    to a project-local cache directory so CrewAI can run purely locally.
    """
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
                fallback = PROJECT_DIR / ".crewai_local"
                fallback.mkdir(parents=True, exist_ok=True)
                os.environ["LOCALAPPDATA"] = str(fallback)


_ensure_accessible_crewai_storage()


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime settings for SQLite, FastMCP, CrewAI, and Ollama."""

    db_path: Path
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: int
    mcp_server_script: Path
    mcp_server_name: str
    mcp_call_timeout_seconds: int
    python_executable: str

    @property
    def crewai_llm_model(self) -> str:
        """Return LiteLLM/CrewAI model identifier for local Ollama."""
        if self.ollama_model.startswith("ollama/"):
            return self.ollama_model
        return f"ollama/{self.ollama_model}"


def get_config(
    *,
    db_path: str | Path | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
    ollama_timeout_seconds: int | None = None,
) -> AppConfig:
    """Build runtime configuration from explicit overrides or environment variables."""
    resolved_db = Path(
        db_path or os.environ.get("AIR_QUALITY_DB_PATH") or DEFAULT_DB_PATH
    ).resolve()
    base_url = (
        ollama_base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
    ).rstrip("/")
    model = (ollama_model or os.environ.get("OLLAMA_MODEL") or "qwen2.5:1.5b").strip()
    timeout = int(
        ollama_timeout_seconds
        if ollama_timeout_seconds is not None
        else os.environ.get("OLLAMA_TIMEOUT_SECONDS", "120")
    )
    mcp_timeout = int(os.environ.get("MCP_CALL_TIMEOUT_SECONDS", "30"))
    return AppConfig(
        db_path=resolved_db,
        ollama_base_url=base_url,
        ollama_model=model,
        ollama_timeout_seconds=timeout,
        mcp_server_script=MCP_SERVER_SCRIPT,
        mcp_server_name=MCP_SERVER_NAME,
        mcp_call_timeout_seconds=mcp_timeout,
        python_executable=sys.executable,
    )


def check_ollama_health(
    base_url: str | None = None,
    model: str | None = None,
    timeout: int = 5,
) -> dict[str, Any]:
    """Verify local Ollama daemon connectivity and presence of the configured model."""
    cfg = get_config(ollama_base_url=base_url, ollama_model=model)
    target_model = cfg.ollama_model.removeprefix("ollama/")
    tags_url = f"{cfg.ollama_base_url}/api/tags"

    try:
        response = requests.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return {
            "ollama_running": False,
            "model_available": False,
            "base_url": cfg.ollama_base_url,
            "target_model": target_model,
            "installed_models": [],
            "error": f"Unable to connect to local Ollama at {cfg.ollama_base_url}: {exc}",
            "remediation": (
                "Install Ollama from https://ollama.com/download, start the local daemon with "
                "`ollama serve`, then install the model with `ollama pull qwen2.5:1.5b`."
            ),
        }

    installed_models = [
        item.get("name", "")
        for item in payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    ]
    model_available = any(
        installed == target_model or installed.split(":")[0] == target_model
        for installed in installed_models
    )

    result: dict[str, Any] = {
        "ollama_running": True,
        "model_available": model_available,
        "base_url": cfg.ollama_base_url,
        "target_model": target_model,
        "installed_models": installed_models,
        "error": None,
        "remediation": None,
    }
    if not model_available:
        result["error"] = (
            f"Ollama is running at {cfg.ollama_base_url}, but model '{target_model}' is not installed."
        )
        result["remediation"] = f"Run `ollama pull {target_model}` in your terminal."
    return result
