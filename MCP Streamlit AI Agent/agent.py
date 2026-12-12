"""LangChain AI agent connected to the MovieLens FastMCP server via MultiServerMCPClient."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools as _load_session_mcp_tools
from langchain_ollama import ChatOllama

from config import (
    MCP_SERVER_PATH,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    SHARED_DB_PATH,
)

MCP_SERVER_NAME = "movielens"

SYSTEM_PROMPT = """You are a MovieLens 25M SQLite database assistant connected to read-only MCP tools.

Rules you MUST follow strictly:
1. ALWAYS call an MCP tool before answering any question about movies, genres, rating counts, average ratings, or rating distributions. NEVER answer from memory and NEVER invent placeholder numbers (such as 1,234).
2. Match each tool's EXACT argument schema:
   - Zero-argument tools (`get_total_movie_count`, `get_total_rating_count`) MUST ALWAYS be called with empty arguments `{}`.
   - `get_movie_count_by_genre`: pass `{"genre": "Comedy"}` (or `{"genre": ""}` for all genres).
   - `get_movie_rating_count`: pass `{"title": "Forrest Gump"}` or `{"title": "Toy Story"}` for ONE movie's rating count.
   - `get_average_movie_rating`: pass `{"title": "..."}` for a movie's average rating.
   - `get_rating_distribution`: pass `{"title": "..."}` for one movie, or `{"title": ""}` for the entire database.
   - `search_movies_by_title`: pass `{"title": "...", "limit": 10}` to search movies by title.
3. Choose the exact tool for each question:
   - Total movies in the database -> `get_total_movie_count({})`
   - Total ratings in the entire database -> `get_total_rating_count({})`
   - Movies in a specific genre -> `get_movie_count_by_genre({"genre": "..."})`
   - Ratings for a specific movie -> `get_movie_rating_count({"title": "..."})`
   - Average rating of a specific movie -> `get_average_movie_rating({"title": "..."})`
   - Rating distribution -> `get_rating_distribution(...)`
   - Search movies by title -> `search_movies_by_title({"title": "..."})`
4. Base your answer strictly on the exact numbers and movie titles returned by the MCP tool in THIS turn. NEVER reuse a count from a previous question or another tool.
5. If a tool fails or returns an error or `not_found`, explicitly report the failure and NEVER invent a number."""

_PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "title": ("movie_title", "movie", "query", "keyword", "name", "search", "term"),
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

_KNOWN_GENRES_PATTERN = (
    r"action|adventure|animation|children(?:'s)?|comedy|crime|documentary|drama|"
    r"fantasy|film-noir|horror|imax|musical|mystery|romance|sci-fi|thriller|war|western"
)

_FABRICATED_RATING_RE = re.compile(r"\b\d+(?:\.\d+)?\s*/\s*(?:5|10)\b")


@dataclass
class AgentResponse:
    """Structured response returned by the LangChain MCP agent."""

    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    discovered_tools: list[str] = field(default_factory=list)
    grounded_fallback_used: bool = False


def build_mcp_connections(db_path: Path | str = SHARED_DB_PATH) -> dict[str, Any]:
    """Build the MultiServerMCPClient stdio configuration for mcp_server.py."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["MOVIELENS_DB_PATH"] = str(Path(db_path).resolve())
    return {
        MCP_SERVER_NAME: {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(MCP_SERVER_PATH)],
            "env": env,
        }
    }


async def load_mcp_tools(db_path: Path | str = SHARED_DB_PATH) -> list[Any]:
    """Connect to the FastMCP server with MultiServerMCPClient and retrieve its tools."""
    client = MultiServerMCPClient(build_mcp_connections(db_path=db_path))
    return await client.get_tools()


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) to plain text."""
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
    """Parse structured JSON tool output when possible, falling back to plain text."""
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
            param_parts.append(
                f"{param_name}: {param_type or 'any'} ({req_tag}{default_tag})"
            )
        lines.append(f"- `{tool.name}`: " + ", ".join(param_parts))
    return "\n".join(lines)


def _sanitize_args_for_schema(
    args: Any, schema: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Sanitize tool call arguments against a discovered MCP tool JSON schema."""
    props: dict[str, Any] = schema.get("properties") or {}
    required: list[str] = list(schema.get("required") or [])
    raw_args = dict(args) if isinstance(args, dict) else {}

    if not props:
        return {}, True

    sanitized: dict[str, Any] = {}
    for key, value in raw_args.items():
        if key in props and value is not None:
            sanitized[key] = value

    # Map common parameter aliases when a schema parameter is missing.
    for target_key in props:
        if target_key not in sanitized or (
            isinstance(sanitized[target_key], str) and not sanitized[target_key].strip()
        ):
            for alias in _PARAM_ALIASES.get(target_key, ()):
                val = raw_args.get(alias)
                if val is not None and (not isinstance(val, str) or val.strip()):
                    sanitized[target_key] = val
                    break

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
    """Return (succeeded, error) for an MCP tool output; never accept errors as data."""
    if msg_status == "error":
        text = output.get("error") if isinstance(output, dict) else str(output)
        return False, str(text or "Tool execution failed.")

    if isinstance(output, dict):
        status = output.get("status")
        if status in {"ok", "not_found"}:
            return True, None
        if status == "error":
            return False, str(output.get("error") or "Tool returned an error.")
        # Backwards-compatible support for known structured DB payloads without status key
        known_keys = {
            "total_movies",
            "total_ratings",
            "movie_count",
            "genres",
            "movies",
            "distribution",
        }
        if known_keys.intersection(output.keys()):
            return True, None
        return False, f"Unexpected tool response structure: {output}"

    text = str(output).strip()
    lower = text.lower()
    if any(marker in lower for marker in _VALIDATION_ERROR_MARKERS) or not text:
        return False, text or "Empty tool response."
    return False, text


def _detect_requested_intents(question: str) -> list[str]:
    """Identify which MovieLens MCP tool(s) are requested by a natural-language question.

    Used strictly for completeness checks and result grounding — never to bypass MCP
    or hardcode database values.
    """
    q = question.lower().strip()
    intents: list[str] = []

    if re.search(r"\brating\s+distribution\b|\bdistribution\s+of\s+ratings\b", q):
        intents.append("get_rating_distribution")

    if re.search(r"\baverage\s+rating\b|\bmean\s+rating\b|\bavg\s+rating\b", q):
        intents.append("get_average_movie_rating")

    # Distinguish per-movie rating count vs database-wide total rating count.
    asks_movie_rating_count = bool(
        re.search(
            r"\b(?:how\s+many|number\s+of|count(?:\s+of)?)\s+(?:user\s+)?ratings\s+(?:does|for|did|of)\b"
            r"|\brating\s+count\s+(?:for|of)\s+(?!the\s+database\b|all\b)",
            q,
        )
    )
    asks_total_rating_count = bool(
        re.search(
            r"\btotal(?:\s+number\s+of)?\s+(?:user\s+)?ratings\b"
            r"|\btotal\s+rating\s+count\b"
            r"|\b(?:how\s+many|number\s+of)\s+(?:total\s+)?(?:user\s+)?ratings\s+(?:are\s+)?(?:in\s+the\s+database|available|stored|exist)\b"
            r"|\bcount\s+of\s+all\s+ratings\b",
            q,
        )
    )
    if asks_movie_rating_count:
        intents.append("get_movie_rating_count")
    elif asks_total_rating_count:
        intents.append("get_total_rating_count")

    if re.search(
        r"\b(?:search(?:\s+for)?|find|list|show\s+me)\s+movies\b"
        r"|\bmovies\s+(?:containing|matching|with\s+(?:the\s+word|title))\b",
        q,
    ):
        intents.append("search_movies_by_title")

    # Distinguish genre movie count vs total movie count.
    asks_genre_count = bool(
        re.search(
            rf"\b(?:how\s+many|number\s+of|count(?:\s+of)?|total)\s+(?:{_KNOWN_GENRES_PATTERN})\s+movies\b"
            r"|\bmovies\s+(?:in|belonging\s+to|with)\s+(?:the\s+)?[a-z-]+\s+genre\b"
            r"|\bmovie\s+counts?\s+by\s+genre\b",
            q,
        )
    )
    asks_total_movie_count = bool(
        re.search(
            r"\b(?:how\s+many|total(?:\s+number\s+of)?|number\s+of|count(?:\s+of)?)\s+(?:total\s+)?movies\b"
            r"|\btotal\s+movie\s+count\b",
            q,
        )
    )
    if asks_genre_count:
        intents.append("get_movie_count_by_genre")
    elif asks_total_movie_count:
        intents.append("get_total_movie_count")

    return intents


def _build_system_prompt(
    chat_history: list[dict[str, str]] | None,
    max_history_messages: int,
    tools: list[Any] | None = None,
) -> str:
    """Build system prompt with exact tool schemas and fenced read-only session context.

    Passing prior assistant answers as bare AIMessage turns without ToolMessages
    teaches compact local models (such as qwen2.5:1.5b) to imitate tool-free answers
    and fabricate placeholder counts (like 1,234) on Turn 2+. Keeping brief context
    in a fenced note preserves follow-up reference resolution while keeping fresh
    MCP tool invocation reliable on every turn.
    """
    sections = [SYSTEM_PROMPT]

    if tools:
        sections.append(_format_tool_schemas_for_prompt(tools))

    if chat_history and max_history_messages > 0:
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
            sections.append(
                "Recent session context (for resolving follow-up references like "
                "'its average rating' ONLY; NEVER reuse prior numbers and ALWAYS call "
                "an MCP tool for the current user question):\n"
                + "\n".join(lines)
            )

    return "\n\n".join(sections)


def _extract_turn_results(
    returned_messages: list[Any], input_count: int
) -> tuple[str, list[dict[str, Any]]]:
    """Extract final assistant text and all MCP tool calls for the active turn."""
    new_messages = returned_messages[input_count:]
    pending_calls: dict[str, dict[str, Any]] = {}
    tool_calls: list[dict[str, Any]] = []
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
            tool_calls.append(
                {
                    "name": str(meta["name"]),
                    "args": dict(meta.get("args", {})),
                    "output": parsed,
                    "succeeded": succeeded,
                    "error": error,
                    "retried_from_args": None,
                }
            )

    return final_answer, tool_calls


async def _recover_failed_tool_calls(
    tool_calls: list[dict[str, Any]],
    tools_by_name: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Retry schema-invalid MCP tool calls over the active MCP session."""
    recovered: list[dict[str, Any]] = []
    any_recovered = False

    for call in tool_calls:
        if call["succeeded"]:
            recovered.append(call)
            continue

        tool = tools_by_name.get(call["name"])
        if tool is None:
            recovered.append(call)
            continue

        schema = _get_tool_json_schema(tool)
        sanitized_args, is_valid = _sanitize_args_for_schema(call["args"], schema)
        if not is_valid or sanitized_args == call["args"]:
            recovered.append(call)
            continue

        try:
            raw = await tool.ainvoke(sanitized_args)
            parsed = _parse_tool_output(raw)
            succeeded, error = _classify_tool_output(parsed)
        except Exception as exc:  # noqa: BLE001
            parsed = str(exc)
            succeeded, error = False, str(exc)

        if succeeded:
            any_recovered = True
        recovered.append(
            {
                "name": call["name"],
                "args": sanitized_args,
                "output": parsed,
                "succeeded": succeeded,
                "error": None if succeeded else (error or call["error"]),
                "retried_from_args": dict(call["args"]),
            }
        )

    return recovered, any_recovered


def _merge_tool_calls(
    existing: list[dict[str, Any]], additional: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge follow-up tool invocations, preferring successful calls for a tool."""
    merged = list(existing)
    for new_call in additional:
        replaced = False
        for idx, prev in enumerate(merged):
            if (
                prev["name"] == new_call["name"]
                and not prev["succeeded"]
                and new_call["succeeded"]
            ):
                merged[idx] = new_call
                replaced = True
                break
        if not replaced:
            merged.append(new_call)
    return merged


def _contains_exact_int(text: str, value: int) -> bool:
    """Return True if value appears as an exact integer token (with or without commas)."""
    plain = str(value)
    formatted = f"{value:,}"
    pattern = rf"(?<!\d)(?:{re.escape(plain)}|{re.escape(formatted)})(?!\d)"
    return re.search(pattern, text) is not None


def _collect_allowed_numbers_from_output(obj: Any, bag: set[str]) -> None:
    """Collect all numeric tokens present anywhere in a structured tool output."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        bag.add(str(obj))
    elif isinstance(obj, float):
        bag.add(str(obj))
        bag.add(f"{obj:.1f}")
        bag.add(f"{obj:.2f}")
        bag.add(f"{obj:.3f}")
        bag.add(f"{obj:.4f}")
        bag.add(str(int(obj)))
    elif isinstance(obj, str):
        for token in re.findall(r"\d[\d,]*(?:\.\d+)?", obj):
            bag.add(token.replace(",", ""))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers_from_output(v, bag)
    elif isinstance(obj, list):
        for item in obj:
            _collect_allowed_numbers_from_output(item, bag)


def _has_ungrounded_numbers(
    answer: str, tool_calls: list[dict[str, Any]], question: str = ""
) -> bool:
    """Detect fabricated or cross-turn numbers absent from this turn's MCP tool outputs."""
    allowed: set[str] = set()
    for call in tool_calls:
        if call.get("succeeded"):
            _collect_allowed_numbers_from_output(call.get("output"), allowed)
    # Numbers appearing verbatim in the user's own question (e.g., "1994" or "25M") are allowed.
    for token in re.findall(r"\d[\d,]*(?:\.\d+)?", question):
        allowed.add(token.replace(",", ""))

    for token in re.findall(r"\d[\d,]*(?:\.\d+)?", answer):
        normalized = token.replace(",", "")
        if normalized in allowed:
            continue
        # Ignore trivial small list ordinals (1..10) unless formatted with commas.
        if "," not in token and "." not in token:
            try:
                if int(normalized) <= 10:
                    continue
            except ValueError:
                pass
        # Allow rounded float representation matching an allowed float in tool output.
        if "." in normalized:
            try:
                ans_val = float(normalized)
                if any(
                    "." in a and abs(float(a) - ans_val) < 0.015
                    for a in allowed
                ):
                    continue
            except ValueError:
                pass
        return True
    return False


def _is_answer_grounded(
    answer: str,
    tool_calls: list[dict[str, Any]],
    question: str = "",
) -> bool:
    """Verify the LLM's final prose strictly matches this turn's live MCP tool results."""
    if not answer.strip() or not tool_calls:
        return False

    # Never accept free-form LLM text when any tool call failed.
    if any(not call.get("succeeded") for call in tool_calls):
        return False

    if question:
        requested_intents = _detect_requested_intents(question)
        succeeded_names = {call["name"] for call in tool_calls if call.get("succeeded")}
        for intent in requested_intents:
            if intent not in succeeded_names:
                return False

    # Catch any fabricated numbers (e.g. 1,234) or cross-turn counts leaked from history.
    if _has_ungrounded_numbers(answer, tool_calls, question=question):
        return False

    for call in tool_calls:
        out = call.get("output")
        if not isinstance(out, dict):
            return False
        status = out.get("status", "ok")
        if status == "not_found":
            continue
        if status != "ok":
            return False

        name = call["name"]
        if name == "get_total_movie_count":
            if not _contains_exact_int(answer, int(out["total_movies"])):
                return False

        elif name == "get_total_rating_count":
            if not _contains_exact_int(answer, int(out["total_ratings"])):
                return False

        elif name == "get_movie_count_by_genre":
            if "movie_count" in out:
                if not _contains_exact_int(answer, int(out["movie_count"])):
                    return False

        elif name == "get_movie_rating_count":
            movies = out.get("movies") or []
            if not movies:
                return False
            for movie in movies:
                if not _contains_exact_int(answer, int(movie["rating_count"])):
                    return False

        elif name == "get_average_movie_rating":
            movies = out.get("movies") or []
            if not movies:
                return False
            for movie in movies:
                avg = movie.get("average_rating")
                if avg is not None:
                    avg_2 = f"{float(avg):.2f}"
                    avg_3 = f"{float(avg):.3f}"
                    avg_4 = f"{float(avg):.4f}".rstrip("0").rstrip(".")
                    if avg_2 not in answer and avg_3 not in answer and avg_4 not in answer:
                        return False

        elif name == "search_movies_by_title":
            if _FABRICATED_RATING_RE.search(answer):
                return False
            for movie in out.get("movies", []):
                if movie["title"].lower() not in answer.lower():
                    return False

        elif name == "get_rating_distribution":
            if not _contains_exact_int(answer, int(out["total_ratings"])):
                return False
            for bucket in out.get("distribution", []):
                if not _contains_exact_int(answer, int(bucket["count"])):
                    return False

    return True


def _format_single_tool_result(call: dict[str, Any]) -> str:
    """Format one live MCP tool output into a strictly grounded response section."""
    name = call["name"]
    if not call.get("succeeded"):
        err_detail = call.get("error") or (
            call["output"].get("error")
            if isinstance(call.get("output"), dict)
            else str(call.get("output"))
        )
        return (
            f"**Tool `{name}` failed:** {err_detail}\n"
            "No database value was returned for this request."
        )

    out = call.get("output")
    if not isinstance(out, dict):
        return f"**Tool `{name}` failed:** Unexpected output `{out}`."

    status = out.get("status", "ok")
    if status == "error":
        return (
            f"**Tool `{name}` failed:** {out.get('error', 'Unknown error')}\n"
            "No database value was returned for this request."
        )
    if status == "not_found":
        return str(out.get("message", "No matching records were found in the database."))

    if name == "get_total_movie_count":
        total = int(out["total_movies"])
        return f"There are **{total:,}** movies in the MovieLens database."

    if name == "get_total_rating_count":
        total = int(out["total_ratings"])
        return f"There are **{total:,}** total ratings in the MovieLens database."

    if name == "get_movie_count_by_genre":
        if "genres" in out:
            lines = ["Movie counts by genre:", ""]
            for entry in out["genres"]:
                lines.append(f"- **{entry['genre']}**: {int(entry['movie_count']):,}")
            return "\n".join(lines)
        genre = out.get("genre", "")
        count = int(out["movie_count"])
        return f"There are **{count:,}** {genre} movies in the MovieLens database."

    if name == "get_movie_rating_count":
        movies = out.get("movies") or []
        if not movies:
            return f"No movies found matching \"{out.get('query', '')}\"."
        if len(movies) == 1:
            movie = movies[0]
            return (
                f"**{movie['title']}** has **{int(movie['rating_count']):,}** ratings "
                "in the MovieLens database."
            )
        lines = [f"Rating counts for movies matching **\"{out.get('query', '')}\"**:", ""]
        for movie in movies:
            lines.append(
                f"- **{movie['title']}** (ID: `{movie['movie_id']}`): "
                f"**{int(movie['rating_count']):,}** ratings"
            )
        return "\n".join(lines)

    if name == "get_average_movie_rating":
        movies = out.get("movies") or []
        if not movies:
            return f"No movies found matching \"{out.get('query', '')}\"."
        if len(movies) == 1:
            movie = movies[0]
            cnt = int(movie["rating_count"])
            avg = movie.get("average_rating")
            if cnt == 0 or avg is None:
                return f"**{movie['title']}** has no ratings in the database."
            return (
                f"**{movie['title']}** has an average rating of **{float(avg):.4f}** "
                f"across **{cnt:,}** ratings "
                f"(min: {movie['min_rating']}, max: {movie['max_rating']})."
            )
        lines = [f"Average ratings for movies matching **\"{out.get('query', '')}\"**:", ""]
        for movie in movies:
            cnt = int(movie["rating_count"])
            avg = movie.get("average_rating")
            avg_str = f"**{float(avg):.4f}**" if avg is not None else "N/A"
            lines.append(
                f"- **{movie['title']}**: average {avg_str} across **{cnt:,}** ratings"
            )
        return "\n".join(lines)

    if name == "search_movies_by_title":
        query = out.get("query", "")
        total = int(out.get("total_matches", 0))
        movies = out.get("movies") or []
        if total == 0:
            return f"No movies were found matching **\"{query}\"**."
        lines = [
            f"Found **{total:,}** movies matching **\"{query}\"** (showing {len(movies)}):",
            "",
        ]
        for idx, movie in enumerate(movies, start=1):
            lines.append(
                f"{idx}. **{movie['title']}** (ID: `{movie['movie_id']}`) — Genres: {movie['genres']}"
            )
        return "\n".join(lines)

    if name == "get_rating_distribution":
        total = int(out["total_ratings"])
        scope = out.get("scope", "database")
        if scope == "movie" and out.get("movie"):
            header = (
                f"Rating distribution for **{out['movie']['title']}** "
                f"(total ratings: **{total:,}**):"
            )
        else:
            header = (
                "Rating distribution across the entire MovieLens database "
                f"(total ratings: **{total:,}**):"
            )
        lines = [header, "", "| Rating | Count | Percentage |", "| ---: | ---: | ---: |"]
        for bucket in out.get("distribution", []):
            pct_label = bucket.get("percentage_label") or f"{float(bucket['percentage']):.2f}%"
            lines.append(
                f"| {float(bucket['rating']):.1f} | {int(bucket['count']):,} | {pct_label} |"
            )
        return "\n".join(lines)

    return json.dumps(out, indent=2)


def _format_grounded_tool_response(
    tool_calls: list[dict[str, Any]],
    missing_intents: list[str] | None = None,
) -> str:
    """Format live MCP tool outputs and explicit errors without inventing values."""
    sections = [_format_single_tool_result(call) for call in tool_calls]
    for intent in missing_intents or []:
        sections.append(
            f"**Could not complete `{intent}`:** No valid MCP tool result was "
            "returned for this part of your request."
        )
    return "\n\n".join(sections)


async def ask_agent_async(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    *,
    db_path: Path | str = SHARED_DB_PATH,
    model_name: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    max_history_messages: int = 4,
) -> AgentResponse:
    """Run the LangChain MCP agent asynchronously for a single user turn."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return AgentResponse(
            answer="Please enter a question about the MovieLens database.",
            grounded_fallback_used=True,
        )

    requested_intents = _detect_requested_intents(cleaned_question)
    client = MultiServerMCPClient(build_mcp_connections(db_path=db_path))

    async with client.session(MCP_SERVER_NAME) as session:
        tools = await _load_session_mcp_tools(session)
        tools_by_name = {tool.name: tool for tool in tools}
        discovered_names = [tool.name for tool in tools]

        llm = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,
            client_kwargs={"timeout": OLLAMA_TIMEOUT_SECONDS},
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
        final_answer, tool_calls = _extract_turn_results(
            result.get("messages", []), len(input_messages)
        )

        # Retry 1: If the local LLM answered without invoking any MCP tool, retry
        # once without prior context and with an explicit tool-call directive.
        if not tool_calls:
            retry_agent = create_agent(
                model=llm,
                tools=tools,
                system_prompt=_build_system_prompt(None, 0, tools=tools),
            )
            retry_messages = [
                HumanMessage(
                    content=(
                        "You MUST call the appropriate MovieLens MCP tool(s) to look up "
                        "the exact answer in SQLite. Follow each tool's exact argument "
                        "schema and do not answer from memory.\n\n"
                        f"Question: {cleaned_question}"
                    )
                )
            ]
            retry_result = await retry_agent.ainvoke({"messages": retry_messages})
            final_answer, tool_calls = _extract_turn_results(
                retry_result.get("messages", []), len(retry_messages)
            )

        # Retry 2: Recover schema-invalid tool calls by sanitizing against the
        # discovered MCP JSON schema and re-invoking over the active MCP session.
        recovered_any = False
        if any(not call["succeeded"] for call in tool_calls):
            tool_calls, recovered_any = await _recover_failed_tool_calls(
                tool_calls, tools_by_name
            )

        # Retry 3: If any requested intent was missed (or a wrong tool was called)
        # or a tool call still failed, run one targeted pass with only those tools.
        succeeded_names = {c["name"] for c in tool_calls if c["succeeded"]}
        still_failed = [c for c in tool_calls if not c["succeeded"]]
        missing_intents = [
            intent for intent in requested_intents if intent not in succeeded_names
        ]
        needs_followup_names = list(
            dict.fromkeys([c["name"] for c in still_failed] + missing_intents)
        )
        if needs_followup_names:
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
                    "Call the following MovieLens MCP tool(s) now using exact valid "
                    f"arguments: {', '.join(needs_followup_names)}.\n"
                    f"User question: {cleaned_question}"
                )
                followup_inputs = [HumanMessage(content=followup_msg)]
                followup_result = await followup_agent.ainvoke(
                    {"messages": followup_inputs}
                )
                _, followup_calls = _extract_turn_results(
                    followup_result.get("messages", []), len(followup_inputs)
                )
                if any(not call["succeeded"] for call in followup_calls):
                    followup_calls, sub_recovered = await _recover_failed_tool_calls(
                        followup_calls, tools_by_name
                    )
                    recovered_any = recovered_any or sub_recovered
                if followup_calls:
                    tool_calls = _merge_tool_calls(tool_calls, followup_calls)
                    recovered_any = True

    if not tool_calls:
        return AgentResponse(
            answer=(
                "Error: No MovieLens MCP database tool was invoked for this question, "
                "so no verified database answer could be produced. Please rephrase "
                "your question about movie counts, genres, ratings, or movie titles."
            ),
            tool_calls=[],
            discovered_tools=discovered_names,
            grounded_fallback_used=True,
        )

    # If the model initially called an unrelated tool before Retry 3 fulfilled the
    # requested intent(s), keep only the requested/failed calls for the final answer
    # so unrelated numbers never pollute the response.
    active_calls = tool_calls
    if requested_intents:
        matching_requested = [
            c for c in tool_calls if c["name"] in requested_intents
        ]
        if matching_requested:
            active_calls = matching_requested

    succeeded_names = {c["name"] for c in active_calls if c["succeeded"]}
    failed_names = {c["name"] for c in active_calls if not c["succeeded"]}
    unreported_missing = [
        intent
        for intent in requested_intents
        if intent not in succeeded_names and intent not in failed_names
    ]

    grounded_fallback_used = False
    if recovered_any or unreported_missing or not _is_answer_grounded(
        final_answer, active_calls, question=cleaned_question
    ):
        final_answer = _format_grounded_tool_response(
            active_calls, missing_intents=unreported_missing
        )
        grounded_fallback_used = True

    return AgentResponse(
        answer=final_answer,
        tool_calls=active_calls,
        discovered_tools=discovered_names,
        grounded_fallback_used=grounded_fallback_used,
    )


def _run_coroutine_sync(coro: Any) -> Any:
    """Safely execute an async coroutine from synchronous code (including Streamlit reruns)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def ask_agent(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    *,
    db_path: Path | str = SHARED_DB_PATH,
    model_name: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> AgentResponse:
    """Synchronous entry point for querying the MovieLens MCP agent."""
    return _run_coroutine_sync(
        ask_agent_async(
            question=question,
            chat_history=chat_history,
            db_path=db_path,
            model_name=model_name,
            base_url=base_url,
        )
    )
