"""Per-session chat history helpers for isolated multi-user Streamlit sessions."""

from __future__ import annotations

import uuid
from collections.abc import MutableMapping
from typing import Any

SESSION_ID_KEY = "session_id"
MESSAGES_KEY = "messages"


def ensure_session(state: MutableMapping[str, Any]) -> str:
    """Initialize independent session metadata and chat history on a session state mapping."""
    if SESSION_ID_KEY not in state or not state[SESSION_ID_KEY]:
        state[SESSION_ID_KEY] = uuid.uuid4().hex[:8]
    if MESSAGES_KEY not in state or not isinstance(state[MESSAGES_KEY], list):
        state[MESSAGES_KEY] = []
    return str(state[SESSION_ID_KEY])


def get_messages(state: MutableMapping[str, Any]) -> list[dict[str, str]]:
    """Return the message history stored in this session state."""
    ensure_session(state)
    return list(state[MESSAGES_KEY])


def add_message(state: MutableMapping[str, Any], role: str, content: str) -> None:
    """Append a single chat message to this session's independent history."""
    ensure_session(state)
    state[MESSAGES_KEY].append({"role": role, "content": content})


def clear_session(state: MutableMapping[str, Any]) -> None:
    """Clear only the current session's chat messages without affecting other sessions."""
    ensure_session(state)
    state[MESSAGES_KEY] = []


def to_agent_history(
    state: MutableMapping[str, Any], max_messages: int = 10
) -> list[dict[str, str]]:
    """Return the most recent user/assistant messages formatted for the LangChain agent."""
    messages = get_messages(state)
    filtered = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]
    if max_messages > 0:
        return filtered[-max_messages:]
    return filtered
