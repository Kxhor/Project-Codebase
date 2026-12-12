"""Startup diagnostics for the local Ollama service and required model."""

from __future__ import annotations

from typing import Any

import requests

from config import OLLAMA_BASE_URL, OLLAMA_MODEL

OLLAMA_INSTALL_INSTRUCTIONS = (
    "Install Ollama:\n"
    "  - Windows (winget): winget install Ollama.Ollama\n"
    "  - Or download from: https://ollama.com/download\n"
    "Start the Ollama service:\n"
    "  ollama serve\n"
    "Download the required model:\n"
    f"  ollama pull {OLLAMA_MODEL}"
)


def _model_matches(installed_name: str, requested_name: str) -> bool:
    """Return True if an installed Ollama model tag satisfies the requested model name."""
    installed = installed_name.strip().lower()
    requested = requested_name.strip().lower()
    if installed == requested:
        return True
    if ":" not in requested and installed == f"{requested}:latest":
        return True
    return False


def check_ollama_status(
    base_url: str = OLLAMA_BASE_URL,
    model_name: str = OLLAMA_MODEL,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Check whether Ollama is reachable locally and whether the target model is installed."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    pull_command = f"ollama pull {model_name}"

    try:
        response = requests.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return {
            "ok": False,
            "ollama_running": False,
            "model_available": False,
            "model_name": model_name,
            "base_url": base_url,
            "available_models": [],
            "error": f"Could not connect to Ollama at {base_url}: {exc}",
            "pull_command": pull_command,
            "install_instructions": OLLAMA_INSTALL_INSTRUCTIONS,
        }

    models = [
        item.get("name", "")
        for item in payload.get("models", [])
        if isinstance(item, dict) and item.get("name")
    ]
    model_available = any(_model_matches(name, model_name) for name in models)

    if not model_available:
        return {
            "ok": False,
            "ollama_running": True,
            "model_available": False,
            "model_name": model_name,
            "base_url": base_url,
            "available_models": models,
            "error": (
                f"Ollama is running, but model '{model_name}' is not installed. "
                f"Run `{pull_command}` to download it."
            ),
            "pull_command": pull_command,
            "install_instructions": OLLAMA_INSTALL_INSTRUCTIONS,
        }

    return {
        "ok": True,
        "ollama_running": True,
        "model_available": True,
        "model_name": model_name,
        "base_url": base_url,
        "available_models": models,
        "error": None,
        "pull_command": pull_command,
        "install_instructions": OLLAMA_INSTALL_INSTRUCTIONS,
    }
