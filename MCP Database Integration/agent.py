"""LangChain AI agent connected to the FastMCP MovieLens server via MultiServerMCPClient."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama

from config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    MCP_SERVER_SCRIPT,
    get_db_path,
    get_missing_db_instructions,
)

MCP_SERVER_NAME = "movielens"

SYSTEM_PROMPT = """You are a MovieLens database assistant connected to read-only SQLite tools via MCP.

Rules you MUST follow strictly:
1. ALWAYS call an MCP tool before answering any question about movies, counts, ratings, rating distributions, or genres. NEVER answer from memory.
2. Match each tool's EXACT argument schema:
   - Zero-argument tools (`get_movie_count`, `get_rating_count`) MUST ALWAYS be called with empty arguments `{}`. NEVER pass `query`, `movie_title`, or any other parameter to them.
   - When a user asks multiple questions in a single message (a compound query), call EVERY relevant MCP tool separately, passing ONLY the valid arguments belonging to each tool.
3. NEVER invent, estimate, or add any field not present in the tool output, and NEVER reuse a number from one tool's output to answer a different question.
   - For search_movies: report total_matches, returned count, and each movie's movie_id, title, and genres. NEVER mention or invent ratings for search_movies results.
   - For get_rating_distribution: report the exact total_ratings and EVERY rating bucket using the exact count and exact percentage_label string from the JSON without moving decimal points.
4. Select the most direct tool for each question:
   - Total number of movies -> get_movie_count({})
   - Total number of ratings -> get_rating_count({})
   - Search movies by title or keyword -> search_movies({"query": "...", "limit": 10})
   - Average rating of a movie -> get_average_rating({"movie_title": "..."})
   - Rating distribution of a movie or the whole database -> get_rating_distribution({"movie_title": "..."}) or get_rating_distribution({})
   - Number of movies in a genre -> get_genre_count({"genre": "..."})
5. If a tool fails validation or returns an error or 'not_found', NEVER invent a value or reuse another tool's number—explicitly report that the tool failed.
6. Present the exact returned values clearly and concisely."""

_FABRICATED_RATING_RE = re.compile(r"\b\d+(?:\.\d+)?\s*/\s*(?:5|10)\b")

# Common parameter aliases compact local models occasionally produce when calling
# single-string-parameter MCP tools.
_PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "query": ("title", "keyword", "movie_title", "search", "term", "name"),
    "movie_title": ("title", "movie", "query", "name"),
    "genre": ("genre_name", "category", "query", "name"),
}

_VALIDATION_ERROR_MARKERS = (
    "validation error",
    "unexpected keyword argument",
    "field required",
    "missing required",
    "error executing tool",
    "invalid arguments",
)


@dataclass
class ToolInvocation:
    """Record of a single MCP tool call executed during an agent run."""

    name: str
    args: dict[str, Any]
    output: Any
    succeeded: bool = True
    error: str | None = None
    retried_from_args: dict[str, Any] | None = None


@dataclass
class AgentResponse:
    """Structured response returned by the LangChain MCP agent."""

    answer: str
    tool_invocations: list[ToolInvocation] = field(default_factory=list)
    discovered_tools: list[str] = field(default_factory=list)
    model: str = DEFAULT_OLLAMA_MODEL
    grounded_fallback_used: bool = False


def build_mcp_server_config(db_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Build the MultiServerMCPClient stdio configuration for the FastMCP server."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if db_path is not None:
        env["MOVIELENS_DB_PATH"] = str(Path(db_path).expanduser().resolve())
    return {
        MCP_SERVER_NAME: {
            "command": sys.executable,
            "args": [str(MCP_SERVER_SCRIPT)],
            "transport": "stdio",
            "env": env,
        }
    }


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) to str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content)


def _parse_tool_output(content: Any) -> Any:
    """Parse structured JSON tool output when possible, falling back to text."""
    text = _extract_text(content).strip()
    if not text:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _get_tool_json_schema(tool: Any) -> dict[str, Any]:
    """Extract the JSON Schema dictionary from a discovered LangChain MCP tool."""
    args_schema = getattr(tool, "args_schema", None)
    if isinstance(args_schema, dict):
        return args_schema
    if args_schema is not None and hasattr(args_schema, "model_json_schema"):
        return args_schema.model_json_schema()
    return {"type": "object", "properties": {}}


def _format_tool_schemas_for_prompt(tools: list[Any]) -> str:
    """Build a concise, exact parameter schema reference from discovered MCP tools."""
    lines = ["Discovered MCP Tool Input Schemas (follow strictly):"]
    for tool in tools:
        schema = _get_tool_json_schema(tool)
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        if not props:
            lines.append(f"- `{tool.name}`: NO arguments (always pass `{{}}`)")
            continue

        param_parts: list[str] = []
        for param_name, param_info in props.items():
            param_type = param_info.get("type")
            if not param_type and "anyOf" in param_info:
                types = [
                    entry.get("type", "any")
                    for entry in param_info["anyOf"]
                    if isinstance(entry, dict)
                ]
                param_type = " | ".join(types)
            req_tag = "required" if param_name in required else "optional"
            default_tag = (
                f", default={param_info['default']!r}"
                if "default" in param_info
                else ""
            )
            param_parts.append(f"{param_name}: {param_type or 'any'} ({req_tag}{default_tag})")
        lines.append(f"- `{tool.name}`: " + ", ".join(param_parts))
    return "\n".join(lines)


def _sanitize_args_for_schema(
    args: Any, schema: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Sanitize tool call arguments against a discovered MCP tool JSON schema.

    Returns ``(sanitized_args, is_valid)`` where ``is_valid`` is True only when
    every required parameter is present with a usable value and no unexpected
    keys remain.
    """
    props: dict[str, Any] = schema.get("properties") or {}
    required: list[str] = list(schema.get("required") or [])
    raw_args = dict(args) if isinstance(args, dict) else {}

    # Zero-argument tools must always receive an empty dictionary.
    if not props:
        return {}, True

    sanitized: dict[str, Any] = {}
    for key, value in raw_args.items():
        if key in props and value is not None:
            sanitized[key] = value

    # Map common parameter aliases when a required parameter is missing.
    for req_key in required:
        if req_key not in sanitized or (
            isinstance(sanitized[req_key], str) and not sanitized[req_key].strip()
        ):
            for alias in _PARAM_ALIASES.get(req_key, ()):
                val = raw_args.get(alias)
                if val is not None and (not isinstance(val, str) or val.strip()):
                    sanitized[req_key] = val
                    break

    # Coerce integer parameters (e.g., limit="10" -> 10) when cleanly convertible.
    for key, prop_spec in props.items():
        if key not in sanitized:
            continue
        expected_type = prop_spec.get("type")
        val = sanitized[key]
        if expected_type == "integer" and not isinstance(val, int):
            try:
                sanitized[key] = int(val)
            except (TypeError, ValueError):
                sanitized.pop(key, None)
        elif expected_type == "string" and not isinstance(val, str):
            sanitized[key] = str(val)

    for req_key in required:
        if req_key not in sanitized:
            return sanitized, False
        val = sanitized[req_key]
        if val is None or (isinstance(val, str) and not val.strip()):
            return sanitized, False

    return sanitized, True


def _classify_tool_output(
    output: Any, *, msg_status: str | None = None
) -> tuple[bool, str | None]:
    """Determine whether an MCP tool output represents a valid database result.

    Validation errors, exception strings, and structured ``{"status": "error"}``
    payloads are NEVER treated as valid database results.
    """
    if msg_status == "error":
        text = output.get("error") if isinstance(output, dict) else str(output)
        return False, str(text or "Tool execution failed.")

    if isinstance(output, dict):
        status = output.get("status")
        if status in {"ok", "not_found"}:
            return True, None
        if status == "error":
            return False, str(output.get("error") or "Tool returned an error.")
        return False, f"Unexpected tool response structure: {output}"

    text = str(output).strip()
    lower = text.lower()
    if any(marker in lower for marker in _VALIDATION_ERROR_MARKERS) or not text:
        return False, text or "Empty tool response."
    return False, text


def _detect_requested_intents(question: str) -> list[str]:
    """Identify which MovieLens MCP tool intents are requested in a user prompt.

    Used strictly for compound-query completeness checks and answer grounding—
    never to bypass MCP or hardcode database values.
    """
    q = question.lower()
    intents: list[str] = []

    if re.search(
        r"\b(?:how\s+many|total(?:\s+number\s+of)?|number\s+of|count(?:\s+of)?)\s+(?:user\s+)?ratings\b"
        r"|\bratings\s+are\s+(?:available|in\s+the\s+database|stored)\b",
        q,
    ):
        intents.append("get_rating_count")

    if re.search(
        r"\b(?:search(?:\s+for)?|find|list|show\s+me)\s+movies\b"
        r"|\bmovies\s+(?:containing|matching|with\s+(?:the\s+word|title))\b",
        q,
    ):
        intents.append("search_movies")

    if re.search(r"\baverage\s+rating\b|\bmean\s+rating\b", q):
        intents.append("get_average_rating")

    if re.search(r"\brating\s+distribution\b|\bdistribution\s+of\s+ratings\b", q):
        intents.append("get_rating_distribution")

    # Genre count vs total movie count: avoid false positives between them.
    genre_match = re.search(
        r"\b(?:how\s+many|number\s+of|count(?:\s+of)?)\s+"
        r"(?:action|adventure|animation|children|comedy|crime|documentary|drama|"
        r"fantasy|film-noir|horror|imax|musical|mystery|romance|sci-fi|thriller|war|western)"
        r"\s+movies\b"
        r"|\bmovies\s+(?:in|belonging\s+to|with)\s+(?:the\s+)?[a-z-]+\s+genre\b",
        q,
    )
    if genre_match:
        intents.append("get_genre_count")

    if re.search(
        r"\b(?:how\s+many|total(?:\s+number\s+of)?|number\s+of|count(?:\s+of)?)\s+movies\b",
        q,
    ):
        intents.append("get_movie_count")

    return intents


def _build_system_prompt(
    chat_history: list[dict[str, str]] | None,
    max_history_messages: int,
    tools: list[Any] | None = None,
) -> str:
    """Build system prompt with exact tool schemas and optional read-only context.

    Passing prior assistant answers as raw ``AIMessage`` turns without tool
    calls teaches compact local models (like ``qwen2.5:1.5b``) to imitate
    tool-free answers and stop calling MCP tools on later turns. Keeping recent
    context inside a clearly fenced reference note preserves multi-turn pronoun
    understanding while keeping tool calling reliable on every turn.
    """
    sections = [SYSTEM_PROMPT]

    if tools:
        sections.append(_format_tool_schemas_for_prompt(tools))

    if chat_history:
        recent = chat_history[-max_history_messages:]
        lines: list[str] = []
        for entry in recent:
            role = entry.get("role")
            content = (entry.get("content") or "").strip()
            if not content or role not in {"user", "assistant"}:
                continue
            snippet = content.splitlines()[0][:180]
            label = "User" if role == "user" else "Assistant"
            lines.append(f"- {label}: {snippet}")

        if lines:
            context_block = "\n".join(lines)
            sections.append(
                "Recent session context (for resolving follow-up references ONLY; "
                "do NOT reuse or guess numbers from prior turns — you MUST still call "
                "an MCP tool for the current user question):\n"
                f"{context_block}"
            )

    return "\n\n".join(sections)


def _extract_turn_results(
    returned_messages: list[Any], input_count: int
) -> tuple[str, list[ToolInvocation]]:
    """Extract final assistant text and all MCP tool invocations for one turn."""
    new_messages = returned_messages[input_count:]
    pending_calls: dict[str, dict[str, Any]] = {}
    tool_invocations: list[ToolInvocation] = []
    final_answer = ""

    for msg in new_messages:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                call_id = tc.get("id") or f"{tc.get('name')}_{len(pending_calls)}"
                pending_calls[call_id] = {
                    "name": tc.get("name", "unknown"),
                    "args": tc.get("args", {}),
                }
            text = _extract_text(msg.content).strip()
            if text:
                final_answer = text
        elif isinstance(msg, ToolMessage):
            call_id = getattr(msg, "tool_call_id", "")
            meta = pending_calls.get(
                call_id, {"name": msg.name or "unknown", "args": {}}
            )
            parsed = _parse_tool_output(msg.content)
            msg_status = getattr(msg, "status", None)
            succeeded, error = _classify_tool_output(parsed, msg_status=msg_status)
            tool_invocations.append(
                ToolInvocation(
                    name=str(meta["name"]),
                    args=dict(meta.get("args", {})),
                    output=parsed,
                    succeeded=succeeded,
                    error=error,
                )
            )

    return final_answer, tool_invocations


async def _recover_failed_tool_calls(
    tool_invocations: list[ToolInvocation],
    tools_by_name: dict[str, Any],
) -> tuple[list[ToolInvocation], bool]:
    """Retry invalid MCP tool calls over the active session using exact schemas.

    If a tool call failed validation because the LLM passed invalid or extraneous
    arguments (e.g. ``get_rating_count({"query": "Batman"})``), sanitize the
    arguments against the discovered MCP JSON schema and re-invoke the actual
    FastMCP tool over the open ``MultiServerMCPClient`` session.
    """
    recovered: list[ToolInvocation] = []
    any_recovered = False

    for call in tool_invocations:
        if call.succeeded:
            recovered.append(call)
            continue

        tool = tools_by_name.get(call.name)
        if tool is None:
            recovered.append(call)
            continue

        schema = _get_tool_json_schema(tool)
        sanitized_args, is_valid = _sanitize_args_for_schema(call.args, schema)
        if not is_valid or sanitized_args == call.args:
            recovered.append(call)
            continue

        try:
            raw = await tool.ainvoke(sanitized_args)
            parsed = _parse_tool_output(raw)
            succeeded, error = _classify_tool_output(parsed)
        except Exception as exc:
            parsed = str(exc)
            succeeded, error = False, str(exc)

        if succeeded:
            any_recovered = True
            recovered.append(
                ToolInvocation(
                    name=call.name,
                    args=sanitized_args,
                    output=parsed,
                    succeeded=True,
                    error=None,
                    retried_from_args=dict(call.args),
                )
            )
        else:
            recovered.append(
                ToolInvocation(
                    name=call.name,
                    args=sanitized_args,
                    output=parsed,
                    succeeded=False,
                    error=error or call.error,
                    retried_from_args=dict(call.args),
                )
            )

    return recovered, any_recovered


def _contains_exact_int(text: str, value: int) -> bool:
    """Return True if ``value`` appears in ``text`` (with or without commas)."""
    plain = str(value)
    formatted = f"{value:,}"
    pattern = rf"(?<!\d)(?:{re.escape(plain)}|{re.escape(formatted)})(?!\d)"
    return re.search(pattern, text) is not None


def _has_cross_tool_number_contamination(
    answer: str, successful_calls: list[ToolInvocation]
) -> bool:
    """Detect when a number from one tool is misattributed to another metric."""
    if len(successful_calls) < 2:
        return False

    by_name = {call.name: call.output for call in successful_calls if isinstance(call.output, dict)}

    # Check if rating count was replaced by search_movies total_matches or movie_count.
    rating_out = by_name.get("get_rating_count")
    if rating_out and rating_out.get("status") == "ok":
        true_ratings = int(rating_out["total_ratings"])
        for other_name, other_out in by_name.items():
            if other_name == "get_rating_count" or other_out.get("status") != "ok":
                continue
            for key in ("total_matches", "returned", "total_movies", "movie_count"):
                if key in other_out:
                    other_val = int(other_out[key])
                    if other_val != true_ratings:
                        other_pat = rf"(?<!\d)(?:{other_val}|{other_val:,})(?!\d)\s+(?:user\s+)?ratings\b"
                        if re.search(other_pat, answer, flags=re.IGNORECASE):
                            return True
    return False


def _is_answer_grounded(
    answer: str,
    tool_invocations: list[ToolInvocation],
    question: str = "",
) -> bool:
    """Check whether the LLM answer faithfully preserves live MCP tool data.

    Rejects answers when:
    - Any MCP tool call failed (validation error or database error) so failures
      are always reported explicitly and never masked by hallucinated values.
    - Any requested intent in a compound query lacks a matching successful MCP call.
    - Any successful tool's exact database values are missing, altered, or
      cross-contaminated with another tool's count.
    """
    if not answer.strip() or not tool_invocations:
        return False

    # Never accept unverified LLM prose when any tool call failed.
    if any(not call.succeeded for call in tool_invocations):
        return False

    # Verify every requested intent from the question is backed by a successful tool call.
    if question:
        requested_intents = _detect_requested_intents(question)
        succeeded_names = {call.name for call in tool_invocations if call.succeeded}
        for intent in requested_intents:
            if intent not in succeeded_names:
                return False

    if _has_cross_tool_number_contamination(answer, tool_invocations):
        return False

    for call in tool_invocations:
        out = call.output
        if not isinstance(out, dict):
            return False
        status = out.get("status")
        if status == "not_found":
            continue
        if status != "ok":
            return False

        if call.name == "get_movie_count":
            if not _contains_exact_int(answer, int(out["total_movies"])):
                return False

        elif call.name == "get_rating_count":
            if not _contains_exact_int(answer, int(out["total_ratings"])):
                return False

        elif call.name == "get_genre_count":
            if not _contains_exact_int(answer, int(out["movie_count"])):
                return False

        elif call.name == "search_movies":
            total_matches = int(out["total_matches"])
            if not _contains_exact_int(answer, total_matches):
                return False
            if _FABRICATED_RATING_RE.search(answer):
                return False
            for movie in out.get("movies", []):
                if movie["title"].lower() not in answer.lower():
                    return False

        elif call.name == "get_average_rating":
            movie = out.get("movie") or {}
            title = str(movie.get("title", ""))
            if title and title.lower() not in answer.lower():
                return False
            avg = out.get("average_rating")
            if avg is not None:
                avg_3 = f"{float(avg):.3f}"
                avg_4 = f"{float(avg):.4f}".rstrip("0").rstrip(".")
                if avg_3 not in answer and avg_4 not in answer:
                    return False

        elif call.name == "get_rating_distribution":
            movie = out.get("movie")
            if movie and str(movie.get("title", "")).lower() not in answer.lower():
                return False
            if not _contains_exact_int(answer, int(out["total_ratings"])):
                return False
            for bucket in out.get("distribution", []):
                if not _contains_exact_int(answer, int(bucket["count"])):
                    return False
                pct_label = bucket.get("percentage_label")
                if pct_label and pct_label not in answer:
                    return False

    return True


def _format_single_tool_result(call: ToolInvocation) -> str:
    """Format a live MCP tool invocation into a clean, strictly grounded section."""
    if not call.succeeded:
        err_detail = call.error or (
            call.output.get("error") if isinstance(call.output, dict) else str(call.output)
        )
        return (
            f"**Tool `{call.name}` failed:** {err_detail}\n"
            "No database value was returned for this part of your request."
        )

    out = call.output
    if not isinstance(out, dict):
        return f"**Tool `{call.name}` failed:** Unexpected output `{out}`."

    status = out.get("status")
    if status == "error":
        return (
            f"**Tool `{call.name}` failed:** {out.get('error', 'Unknown error')}\n"
            "No database value was returned for this part of your request."
        )
    if status == "not_found":
        return str(out.get("message", "No matching records were found in the database."))

    if call.name == "get_movie_count":
        total = int(out["total_movies"])
        return f"There are **{total:,}** movies in the MovieLens database."

    if call.name == "get_rating_count":
        total = int(out["total_ratings"])
        return f"There are **{total:,}** ratings available in the MovieLens database."

    if call.name == "get_genre_count":
        genre = out.get("genre", "")
        count = int(out["movie_count"])
        if count == 0 and out.get("available_genres"):
            genres_str = ", ".join(out["available_genres"])
            return (
                f"There are **0** movies with the genre **{genre}**.\n\n"
                f"Available genres in the database: {genres_str}."
            )
        return f"There are **{count:,}** movies in the **{genre}** genre."

    if call.name == "search_movies":
        query = out.get("query", "")
        total = int(out["total_matches"])
        returned = int(out["returned"])
        movies = out.get("movies", [])
        if total == 0:
            return f"No movies were found with titles matching **\"{query}\"**."
        header = (
            f"Found **{total:,}** movies matching **\"{query}\"** "
            f"(showing {returned}):"
        )
        lines = [header, ""]
        for idx, movie in enumerate(movies, start=1):
            genres = movie.get("genres") or "(no genres listed)"
            lines.append(
                f"{idx}. **{movie['title']}** (ID: `{movie['movie_id']}`) — Genres: {genres}"
            )
        return "\n".join(lines)

    if call.name == "get_average_rating":
        movie = out["movie"]
        count = int(out["rating_count"])
        avg = out.get("average_rating")
        if count == 0 or avg is None:
            return f"**{movie['title']}** has no ratings in the database."
        return (
            f"**{movie['title']}** has an average rating of **{float(avg):.3f}** "
            f"(exact: `{avg}`) across **{count:,}** ratings "
            f"(min: {out['min_rating']}, max: {out['max_rating']})."
        )

    if call.name == "get_rating_distribution":
        total = int(out["total_ratings"])
        scope = out.get("scope", "database")
        if scope == "movie" and out.get("movie"):
            title = out["movie"]["title"]
            header = (
                f"Rating distribution for **{title}** "
                f"(total ratings: **{total:,}**):"
            )
        else:
            header = (
                f"Rating distribution across the entire MovieLens database "
                f"(total ratings: **{total:,}**):"
            )
        lines = [header, "", "| Rating | Count | Percentage |", "| ---: | ---: | ---: |"]
        for bucket in out.get("distribution", []):
            pct_label = bucket.get("percentage_label") or f"{float(bucket['percentage']):.2f}%"
            lines.append(
                f"| {bucket['rating']:.1f} | {int(bucket['count']):,} | {pct_label} |"
            )
        return "\n".join(lines)

    return json.dumps(out, indent=2)


def _format_grounded_tool_response(
    tool_invocations: list[ToolInvocation],
    missing_intents: list[str] | None = None,
) -> str:
    """Format one or more live MCP tool outputs without inventing or mixing values."""
    sections = [_format_single_tool_result(call) for call in tool_invocations]
    for intent in missing_intents or []:
        sections.append(
            f"**Could not complete `{intent}`:** No valid MCP tool result was "
            "returned for this part of your request."
        )
    return "\n\n".join(sections)


def _merge_invocations(
    existing: list[ToolInvocation], additional: list[ToolInvocation]
) -> list[ToolInvocation]:
    """Merge retry invocations while preferring successful results for a tool."""
    merged = list(existing)
    for new_call in additional:
        replaced = False
        for idx, prev in enumerate(merged):
            if prev.name == new_call.name and not prev.succeeded and new_call.succeeded:
                merged[idx] = new_call
                replaced = True
                break
        if not replaced:
            merged.append(new_call)
    return merged


async def discover_mcp_tools(db_path: Path | None = None) -> list[str]:
    """Connect to the FastMCP server via MultiServerMCPClient and list tool names."""
    client = MultiServerMCPClient(build_mcp_server_config(db_path=db_path))
    async with client.session(MCP_SERVER_NAME) as session:
        tools = await load_mcp_tools(session)
        return [tool.name for tool in tools]


async def ask_agent(
    question: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
    db_path: Path | None = None,
    max_history_messages: int = 4,
) -> AgentResponse:
    """Send a natural-language movie question to the LangChain + MCP agent.

    Opens a managed stdio MCP session via ``MultiServerMCPClient``, dynamically
    discovers the FastMCP tools and their JSON schemas, runs a LangChain agent
    backed by local Ollama (default ``qwen2.5:1.5b``), retries invalid or
    missing tool calls using exact MCP schemas, verifies that responses are
    grounded in actual MCP tool results, and cleanly shuts down the MCP server
    process upon exit.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        return AgentResponse(
            answer="Please enter a movie-related question.",
            model=model_name,
        )

    target_db = (db_path or get_db_path()).expanduser().resolve()
    if not target_db.is_file():
        return AgentResponse(
            answer=get_missing_db_instructions(target_db),
            model=model_name,
        )

    requested_intents = _detect_requested_intents(cleaned_question)
    client = MultiServerMCPClient(build_mcp_server_config(db_path=target_db))

    async with client.session(MCP_SERVER_NAME) as session:
        tools = await load_mcp_tools(session)
        tools_by_name = {tool.name: tool for tool in tools}
        discovered_names = [tool.name for tool in tools]

        llm = ChatOllama(
            model=model_name,
            base_url=ollama_base_url,
            temperature=0,
        )

        system_prompt = _build_system_prompt(
            chat_history, max_history_messages, tools=tools
        )
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=system_prompt,
        )

        input_messages = [HumanMessage(content=cleaned_question)]
        result = await agent.ainvoke({"messages": input_messages})
        final_answer, tool_invocations = _extract_turn_results(
            result.get("messages", []), len(input_messages)
        )

        # Retry 1: if the compact local LLM skipped calling any MCP tool, retry
        # once without prior session context and with an explicit tool directive.
        if not tool_invocations:
            retry_agent = create_agent(
                model=llm,
                tools=tools,
                system_prompt=_build_system_prompt(None, 0, tools=tools),
            )
            retry_messages = [
                HumanMessage(
                    content=(
                        "You MUST call the appropriate MovieLens MCP tool(s) "
                        "to look up this answer in the SQLite database. Follow "
                        "each tool's exact argument schema and do not answer "
                        "from memory.\n\n"
                        f"Question: {cleaned_question}"
                    )
                )
            ]
            retry_result = await retry_agent.ainvoke({"messages": retry_messages})
            final_answer, tool_invocations = _extract_turn_results(
                retry_result.get("messages", []), len(retry_messages)
            )

        # Retry 2: if any MCP tool call failed schema validation (e.g. extra
        # arguments passed to get_rating_count), sanitize against the discovered
        # MCP schema and re-invoke that tool over the active MCP session.
        recovered_any = False
        if any(not call.succeeded for call in tool_invocations):
            tool_invocations, recovered_any = await _recover_failed_tool_calls(
                tool_invocations, tools_by_name
            )

        # Retry 3: if a compound query still has unfulfilled requested intents or
        # unrecovered failed calls (e.g. missing required argument), give the
        # LangChain agent one targeted follow-up pass for only the missing tools.
        succeeded_names = {c.name for c in tool_invocations if c.succeeded}
        still_failed = [c for c in tool_invocations if not c.succeeded]
        missing_intents = [
            intent for intent in requested_intents if intent not in succeeded_names
        ]
        needs_followup_names = list(
            dict.fromkeys([c.name for c in still_failed] + missing_intents)
        )
        if needs_followup_names and tool_invocations:
            followup_tools = [
                tools_by_name[name]
                for name in needs_followup_names
                if name in tools_by_name
            ]
            if followup_tools:
                followup_agent = create_agent(
                    model=llm,
                    tools=followup_tools,
                    system_prompt=_build_system_prompt(None, 0, tools=followup_tools),
                )
                followup_msg = (
                    "The user's message still requires calling these MCP tool(s) "
                    f"with valid schema arguments: {', '.join(needs_followup_names)}.\n"
                    "Call the required tool(s) now using their exact arguments.\n\n"
                    f"Original user question: {cleaned_question}"
                )
                followup_inputs = [HumanMessage(content=followup_msg)]
                followup_result = await followup_agent.ainvoke(
                    {"messages": followup_inputs}
                )
                _, followup_calls = _extract_turn_results(
                    followup_result.get("messages", []), len(followup_inputs)
                )
                if any(not call.succeeded for call in followup_calls):
                    followup_calls, sub_recovered = await _recover_failed_tool_calls(
                        followup_calls, tools_by_name
                    )
                    recovered_any = recovered_any or sub_recovered
                if followup_calls:
                    tool_invocations = _merge_invocations(
                        tool_invocations, followup_calls
                    )
                    recovered_any = True

    if not tool_invocations:
        return AgentResponse(
            answer=(
                "I could not verify an answer because no MovieLens MCP database "
                "tool was invoked for this request. Please rephrase your question "
                "about movie counts, title searches, ratings, rating distributions, "
                "or genres."
            ),
            tool_invocations=[],
            discovered_tools=discovered_names,
            model=model_name,
            grounded_fallback_used=True,
        )

    succeeded_names = {c.name for c in tool_invocations if c.succeeded}
    remaining_missing = [
        intent for intent in requested_intents if intent not in succeeded_names
    ]
    # Avoid duplicating a failure if a failed ToolInvocation for that tool is already recorded.
    failed_names = {c.name for c in tool_invocations if not c.succeeded}
    unreported_missing = [m for m in remaining_missing if m not in failed_names]

    grounded_fallback_used = False
    if recovered_any or not _is_answer_grounded(
        final_answer, tool_invocations, question=cleaned_question
    ):
        final_answer = _format_grounded_tool_response(
            tool_invocations, missing_intents=unreported_missing
        )
        grounded_fallback_used = True

    return AgentResponse(
        answer=final_answer,
        tool_invocations=tool_invocations,
        discovered_tools=discovered_names,
        model=model_name,
        grounded_fallback_used=grounded_fallback_used,
    )


def ask_agent_sync(
    question: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
    db_path: Path | None = None,
) -> AgentResponse:
    """Synchronous wrapper around ``ask_agent`` safe for Streamlit scripts."""
    coro = ask_agent(
        question,
        chat_history=chat_history,
        model_name=model_name,
        ollama_base_url=ollama_base_url,
        db_path=db_path,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Fallback if called inside an active event loop.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()
