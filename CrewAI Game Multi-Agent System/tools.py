"""MCP client integration and CrewAI tool wrapper for the FastMCP game server."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from config import (
    DB_PATH,
    DEFAULT_SEARCH_LIMIT,
    MCP_SERVER_SCRIPT,
    MCP_TOOL_TIMEOUT_SECONDS,
)
from crewai.tools import BaseTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, PrivateAttr

from database import normalize_text


def _run_async(coro: Any) -> Any:
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def _extract_mcp_payload(call_result: Any) -> dict[str, Any]:
    """Extract structured dict payload from an MCP CallToolResult."""
    structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict):
        if "result" in structured and isinstance(structured["result"], dict):
            return structured["result"]
        if "status" in structured and "records" in structured:
            return structured

    content_blocks = getattr(call_result, "content", None) or []
    text_parts: list[str] = []
    for block in content_blocks:
        text = getattr(block, "text", None)
        if text:
            text_parts.append(text)

    combined = "\n".join(text_parts).strip()
    if not combined:
        return {
            "status": "error",
            "error": "MCP tool returned an empty response.",
            "match_count": 0,
            "total_matches": 0,
            "records": [],
        }

    try:
        parsed = json.loads(combined)
        if isinstance(parsed, dict):
            return parsed
        return {
            "status": "error",
            "error": f"Unexpected non-object JSON from MCP tool: {type(parsed).__name__}",
            "raw_text": combined,
            "match_count": 0,
            "total_matches": 0,
            "records": [],
        }
    except json.JSONDecodeError as exc:
        return {
            "status": "error",
            "error": f"Failed to parse MCP tool response as JSON: {exc}",
            "raw_text": combined,
            "match_count": 0,
            "total_matches": 0,
            "records": [],
        }


class MCPGameClient:
    """Real Model Context Protocol stdio client for mcp_server.py."""

    def __init__(
        self,
        server_script: str | Path = MCP_SERVER_SCRIPT,
        db_path: str | Path | None = None,
        python_executable: str | None = None,
        timeout_seconds: int = MCP_TOOL_TIMEOUT_SECONDS,
    ) -> None:
        self.server_script = Path(server_script)
        self.db_path = Path(db_path) if db_path is not None else Path(DB_PATH)
        self.python_executable = python_executable or sys.executable
        self.timeout_seconds = timeout_seconds

    def _build_server_params(self) -> StdioServerParameters:
        if not self.server_script.is_file():
            raise FileNotFoundError(
                f"MCP server script not found at '{self.server_script}'."
            )
        env = os.environ.copy()
        env["GAME_DB_PATH"] = str(self.db_path)
        env["FASTMCP_LOG_LEVEL"] = "ERROR"
        env["PYTHONIOENCODING"] = "utf-8"
        return StdioServerParameters(
            command=self.python_executable,
            args=[str(self.server_script)],
            env=env,
        )

    async def list_tools_async(self) -> list[dict[str, str]]:
        """Connect to the FastMCP server over stdio and list available MCP tools."""
        params = self._build_server_params()
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(session.initialize(), timeout=self.timeout_seconds)
                tools_result = await asyncio.wait_for(
                    session.list_tools(), timeout=self.timeout_seconds
                )
                return [
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                    }
                    for tool in tools_result.tools
                ]

    async def search_games_async(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> dict[str, Any]:
        """Connect to the FastMCP server over stdio and invoke search_games."""
        params = self._build_server_params()
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(session.initialize(), timeout=self.timeout_seconds)
                call_result = await asyncio.wait_for(
                    session.call_tool(
                        "search_games",
                        arguments={"query": query, "limit": limit},
                    ),
                    timeout=self.timeout_seconds,
                )
                payload = _extract_mcp_payload(call_result)
                if getattr(call_result, "isError", False) and payload.get("status") != "error":
                    payload["status"] = "error"
                return payload

    def list_tools(self) -> list[dict[str, str]]:
        """Synchronously list available MCP tools from the FastMCP server."""
        return _run_async(self.list_tools_async())

    def check_connection(self) -> dict[str, Any]:
        """Verify that the FastMCP server launches and exposes search_games."""
        try:
            tools = self.list_tools()
            tool_names = [t["name"] for t in tools]
            if "search_games" not in tool_names:
                return {
                    "status": "error",
                    "error": f"MCP server connected, but 'search_games' tool is missing. Found: {tool_names}",
                    "tools": tools,
                }
            return {
                "status": "ok",
                "server_script": str(self.server_script),
                "database_path": str(self.db_path),
                "tools": tools,
            }
        except Exception as exc:
            return {
                "status": "error",
                "error": f"Failed to connect to MCP server '{self.server_script}': {exc}",
                "server_script": str(self.server_script),
                "database_path": str(self.db_path),
                "tools": [],
            }

    def search_games(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> dict[str, Any]:
        """Synchronously invoke search_games via the FastMCP server, catching MCP errors."""
        try:
            return _run_async(self.search_games_async(query=query, limit=limit))
        except Exception as exc:
            return {
                "status": "error",
                "error": f"MCP tool execution failed: {exc}",
                "query": "" if query is None else str(query),
                "normalized_query": "",
                "match_count": 0,
                "total_matches": 0,
                "records": [],
            }


class SearchGamesInput(BaseModel):
    """Input schema for the CrewAI search_games MCP tool."""

    query: str = Field(
        ...,
        description=(
            "The game title or keywords to search for in the SQLite game database "
            "(for example: 'Minecraft Story Mode')."
        ),
    )


class MCPGameSearchTool(BaseTool):
    """CrewAI tool that delegates game searches to the local FastMCP server."""

    name: str = "search_games"
    description: str = (
        "Search the SQLite game database through the FastMCP server by game title. "
        "Input must be the game name string (e.g., 'Minecraft Story Mode'). "
        "Returns structured JSON containing status, match_count, dataset source, and "
        "all matching game records with IDs, titles, release dates, ratings, platforms, "
        "genres, developers, and publishers."
    )
    args_schema: type[BaseModel] = SearchGamesInput

    _client: MCPGameClient = PrivateAttr()
    _call_history: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _default_limit: int = PrivateAttr(default=DEFAULT_SEARCH_LIMIT)

    def __init__(
        self,
        client: MCPGameClient | None = None,
        db_path: str | Path | None = None,
        server_script: str | Path = MCP_SERVER_SCRIPT,
        default_limit: int = DEFAULT_SEARCH_LIMIT,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = client or MCPGameClient(
            server_script=server_script, db_path=db_path
        )
        self._call_history = []
        self._default_limit = default_limit

    @property
    def call_history(self) -> list[dict[str, Any]]:
        """Return a copy of all recorded MCP tool calls made by this tool instance."""
        return list(self._call_history)

    @property
    def last_result(self) -> dict[str, Any] | None:
        """Return the structured dict from the most recent MCP search_games call."""
        if not self._call_history:
            return None
        return self._call_history[-1]["result"]

    def reset_history(self) -> None:
        """Clear recorded MCP call history before a fresh workflow execution."""
        self._call_history.clear()

    def _run(self, query: str) -> str:
        started = time.perf_counter()
        result = self._client.search_games(query=query, limit=self._default_limit)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        self._call_history.append(
            {
                "tool": self.name,
                "arguments": {"query": query, "limit": self._default_limit},
                "elapsed_ms": elapsed_ms,
                "result": result,
            }
        )
        return json.dumps(result, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Generic MCP Record Factual Analyzer & Reviewer Audit Tool
# ---------------------------------------------------------------------------
def classify_record_type(title: str) -> str:
    """Classify a game record title into 'episode', 'season', or 'base_game'."""
    norm = normalize_text(title or "")
    if re.search(r"\bepisode\b", norm):
        return "episode"
    if re.search(r"\bseason\b", norm):
        return "season"
    return "base_game"


def _split_csv_field(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def analyze_mcp_records(mcp_result: dict[str, Any]) -> dict[str, Any]:
    """Compute ground-truth factual summaries directly from actual MCP SQLite records."""
    records = list(mcp_result.get("records") or [])
    match_count = int(mcp_result.get("match_count", len(records)))

    record_types: dict[str, list[dict[str, Any]]] = {
        "base_game": [],
        "season": [],
        "episode": [],
    }
    dated_records: list[dict[str, Any]] = []
    rated_records: list[dict[str, Any]] = []
    unrated_records: list[dict[str, Any]] = []
    metacritic_records: list[dict[str, Any]] = []
    no_metacritic_records: list[dict[str, Any]] = []
    distinct_developers: set[str] = set()
    distinct_publishers: set[str] = set()
    records_missing_publisher: list[dict[str, Any]] = []
    records_missing_developer: list[dict[str, Any]] = []
    null_fields_by_record: dict[int, list[str]] = {}

    checkable_fields = (
        "released",
        "rating",
        "metacritic",
        "playtime_hours",
        "platforms",
        "genres",
        "developers",
        "publishers",
        "esrb_rating",
    )

    for rec in records:
        gid = rec.get("game_id")
        title = rec.get("title") or ""
        rec_type = classify_record_type(title)
        brief = {
            "game_id": gid,
            "title": title,
            "record_type": rec_type,
            "released": rec.get("released"),
        }
        record_types[rec_type].append(brief)

        if rec.get("released"):
            dated_records.append(brief)

        if rec.get("rating") is not None:
            rated_records.append(
                {
                    "game_id": gid,
                    "title": title,
                    "rating": float(rec["rating"]),
                    "ratings_count": rec.get("ratings_count"),
                }
            )
        else:
            unrated_records.append(
                {
                    "game_id": gid,
                    "title": title,
                    "ratings_count": rec.get("ratings_count"),
                }
            )

        if rec.get("metacritic") is not None:
            metacritic_records.append(
                {
                    "game_id": gid,
                    "title": title,
                    "metacritic": int(rec["metacritic"]),
                }
            )
        else:
            no_metacritic_records.append({"game_id": gid, "title": title})

        devs = _split_csv_field(rec.get("developers"))
        if devs:
            distinct_developers.update(devs)
        else:
            records_missing_developer.append({"game_id": gid, "title": title})

        pubs = _split_csv_field(rec.get("publishers"))
        if pubs:
            distinct_publishers.update(pubs)
        else:
            records_missing_publisher.append({"game_id": gid, "title": title})

        nulls = [field for field in checkable_fields if rec.get(field) in (None, "")]
        if gid is not None:
            null_fields_by_record[int(gid)] = nulls

    earliest_release: dict[str, Any] | None = None
    latest_release: dict[str, Any] | None = None
    distinct_release_dates: list[str] = []
    if dated_records:
        sorted_dates = sorted({r["released"] for r in dated_records})
        distinct_release_dates = sorted_dates
        min_date = sorted_dates[0]
        max_date = sorted_dates[-1]
        earliest_release = {
            "date": min_date,
            "records": [r for r in dated_records if r["released"] == min_date],
        }
        latest_release = {
            "date": max_date,
            "records": [r for r in dated_records if r["released"] == max_date],
        }

    rated_subset_mean = (
        round(sum(r["rating"] for r in rated_records) / len(rated_records), 2)
        if rated_records
        else None
    )

    developer_sets = {
        tuple(sorted(_split_csv_field(r.get("developers")))) for r in records
    }
    publisher_sets = {
        tuple(sorted(_split_csv_field(r.get("publishers")))) for r in records
    }

    return {
        "match_count": match_count,
        "record_types": record_types,
        "distinct_release_dates": distinct_release_dates,
        "earliest_release": earliest_release,
        "latest_release": latest_release,
        "ratings": {
            "rated_count": len(rated_records),
            "unrated_count": len(unrated_records),
            "rated_records": rated_records,
            "unrated_records": unrated_records,
            "rated_subset_mean": rated_subset_mean,
        },
        "metacritic": {
            "scored_records": metacritic_records,
            "unscored_records": no_metacritic_records,
        },
        "developers_and_publishers": {
            "distinct_developers": sorted(distinct_developers),
            "distinct_publishers": sorted(distinct_publishers),
            "records_missing_developer": records_missing_developer,
            "records_missing_publisher": records_missing_publisher,
            "has_uniform_developer": (
                len(developer_sets) == 1 and len(records_missing_developer) == 0
            ),
            "has_uniform_publisher": (
                len(publisher_sets) == 1 and len(records_missing_publisher) == 0
            ),
        },
        "null_fields_by_record": null_fields_by_record,
    }


def validate_answer_against_mcp_records(
    answer_text: str,
    mcp_result: dict[str, Any] | None,
) -> list[str]:
    """Independently check an answer against actual MCP records and return violations."""
    if not mcp_result or mcp_result.get("status") != "ok":
        return []
    records = list(mcp_result.get("records") or [])
    if not records:
        return []

    text = (answer_text or "").strip()
    if not text:
        return ["Answer text is empty."]

    facts = analyze_mcp_records(mcp_result)
    violations: list[str] = []
    norm_full = normalize_text(text)
    lower_full = text.lower()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    # 1. Release-date comparison check
    latest = facts["latest_release"]
    if latest and len(facts["distinct_release_dates"]) > 1:
        latest_date = latest["date"]
        latest_ids = {str(r["game_id"]) for r in latest["records"]}
        latest_norm_titles = [normalize_text(r["title"]) for r in latest["records"]]

        recency_re = re.compile(
            r"\b(most recent|most recently released|latest release|latest entry|latest game|newest)\b",
            re.IGNORECASE,
        )
        for sentence in sentences:
            # Skip label-only headings such as "- **Latest Release Date Comparison:**"
            stripped_heading = re.sub(r"[*#`\-•]+", "", sentence).strip()
            if stripped_heading.endswith(":"):
                continue
            if recency_re.search(sentence):
                norm_sent = normalize_text(sentence)
                has_latest_date = latest_date in sentence
                has_latest_id_or_title = (
                    any(gid in sentence for gid in latest_ids)
                    or any(t and t in norm_sent for t in latest_norm_titles)
                )
                if not (has_latest_date and has_latest_id_or_title):
                    latest_desc = ", ".join(
                        f"{r['title']} (ID {r['game_id']}, released {r['released']})"
                        for r in latest["records"]
                    )
                    violations.append(
                        f"Release-date inaccuracy in '{sentence}': the actual latest release "
                        f"in the MCP records is {latest_desc}."
                    )

        if latest_date not in text:
            latest_desc = ", ".join(
                f"{r['title']} (ID {r['game_id']})" for r in latest["records"]
            )
            violations.append(
                f"Latest release date '{latest_date}' ({latest_desc}) is missing from the answer."
            )

    # 2. Rating calculation & scope check
    ratings_info = facts["ratings"]
    avg_pattern = re.compile(
        r"(?P<prefix>\b(?:not|no|never|without|rather than)\s+(?:an?\s+|the\s+)?)?"
        r"\b(?:average|mean)\s+(?:user\s+)?rating\b(?P<clause>[^.\n]*)",
        re.IGNORECASE,
    )
    for match in avg_pattern.finditer(text):
        if match.group("prefix"):
            continue
        clause = match.group("clause") or ""
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", clause)
        if ratings_info["unrated_count"] > 0:
            rated_mean = ratings_info["rated_subset_mean"]
            has_scope_qualifier = bool(
                re.search(
                    r"\b(rated records?|rated entries|rated games|of the \d+ rated|excluding unrated|only the \d+)\b",
                    clause,
                    re.IGNORECASE,
                )
            )
            if numbers:
                claimed_val = float(numbers[0])
                if rated_mean is None or abs(claimed_val - rated_mean) > 0.02:
                    violations.append(
                        f"Unsupported average rating claim ('average rating{clause}'): "
                        f"individual rated records are "
                        + ", ".join(
                            f"{r['title']}={r['rating']} ({r['ratings_count']} ratings)"
                            for r in ratings_info["rated_records"]
                        )
                        + f", and {ratings_info['unrated_count']} record(s) have no displayed user rating. "
                        f"Do not report {claimed_val} as an overall average across all {facts['match_count']} records."
                    )
                elif not has_scope_qualifier:
                    violations.append(
                        f"Average rating claim ('average rating{clause}') omits its calculation scope "
                        f"(must state it covers only the {ratings_info['rated_count']} rated records, "
                        f"excluding {ratings_info['unrated_count']} unrated records)."
                    )
            elif not has_scope_qualifier:
                violations.append(
                    "Mentioned 'average rating' without specifying that only "
                    f"{ratings_info['rated_count']} of {facts['match_count']} records have a displayed user rating."
                )

    for rated in ratings_info["rated_records"]:
        rating_token = f"{rated['rating']:g}"
        if rating_token not in text:
            violations.append(
                f"Individual rating {rated['rating']} for '{rated['title']}' (ID {rated['game_id']}) "
                "is missing from the answer."
            )

    if ratings_info["unrated_count"] > 0:
        acknowledges_unrated = bool(
            re.search(
                r"\b(unrated|not recorded|no displayed|insufficient ratings|no rating|rating:\s*none|rating:\s*n/a|null)\b",
                lower_full,
            )
        )
        if not acknowledges_unrated:
            violations.append(
                f"{ratings_info['unrated_count']} record(s) have null/unrecorded user ratings, "
                "but the answer does not note missing/unrecorded ratings."
            )

    # 3. Developer & Publisher field accuracy check
    dev_pub = facts["developers_and_publishers"]
    if not dev_pub["has_uniform_publisher"] or not dev_pub["has_uniform_developer"]:
        blanket_dev_pub = re.compile(
            r"\b(?:the\s+games|all\s+(?:six|\d+)\s+(?:games|records|titles)|they)\s+"
            r"(?:are|were)\s+developed\s+and\s+published\s+by\b"
            r"|\bdevelopers?\s+and\s+publishers?\s+(?:are|were)\s+[^.\n]*\bfor\s+all\s+(?:records|games|entries)\b"
            r"|\bno\s+(?:records|games|entries)\s+where\s+(?:the\s+)?publisher(?:s)?(?:\s+field)?\s+is\s+"
            r"(?:not\s+recorded|null|missing|empty|none)\b",
            re.IGNORECASE,
        )
        for sentence in sentences:
            if blanket_dev_pub.search(sentence):
                violations.append(
                    f"Unsupported blanket developer/publisher claim in '{sentence}': "
                    f"developers vary ({dev_pub['distinct_developers']}) and/or publisher is "
                    f"not recorded for {[r['game_id'] for r in dev_pub['records_missing_publisher']]}."
                )

    # Check for fabricated zero rating counts when all records have ratings_count > 0
    actual_counts = {
        int(rec["ratings_count"])
        for rec in records
        if rec.get("ratings_count") is not None
    }
    if actual_counts and 0 not in actual_counts:
        if re.search(r"\brating\s+count\**:?\s*0\b|\b0\s+ratings\b", lower_full):
            violations.append(
                f"Fabricated '0' rating count detected; actual ratings_count values in MCP records are {sorted(actual_counts)}."
            )

    for dev_name in dev_pub["distinct_developers"]:
        if normalize_text(dev_name) not in norm_full:
            violations.append(
                f"Developer '{dev_name}' from the retrieved MCP records is omitted from the answer."
            )

    if dev_pub["records_missing_publisher"]:
        missing_pub_noted = bool(
            re.search(
                r"publisher[s]?\s*(?:is|are|:|-)?\s*(?:not recorded|n/a|none|null|missing|unspecified|not listed)",
                lower_full,
            )
            or re.search(
                r"\b(no publisher|without a recorded publisher|publisher not recorded)\b",
                lower_full,
            )
        )
        if not missing_pub_noted:
            missing_ids = [r["game_id"] for r in dev_pub["records_missing_publisher"]]
            violations.append(
                f"Publisher field is null/not recorded for game_id(s) {missing_ids}, "
                "so the answer must explicitly note that publisher is not recorded for those record(s)."
            )

    # 4. Base game vs Season vs Episode distinction check
    rec_types = facts["record_types"]
    if rec_types["base_game"] and rec_types["season"] and rec_types["episode"]:
        has_base = bool(re.search(r"\b(base game|main game|base title|standalone)\b", lower_full))
        has_season = bool(re.search(r"\bseason\b", lower_full))
        has_episode = bool(re.search(r"\bepisodes?\b", lower_full))
        if not (has_base and has_season and has_episode):
            violations.append(
                "Answer must explicitly distinguish the base game, season record, and individual episode records."
            )

    # 5. Record coverage check
    missing_records: list[str] = []
    for rec in records:
        gid_str = str(rec["game_id"])
        rec_norm = normalize_text(rec["title"])
        if gid_str not in text and rec_norm not in norm_full:
            missing_records.append(f"[{gid_str}] {rec['title']}")
    if missing_records:
        violations.append(
            f"The following retrieved MCP records are missing from the answer: {', '.join(missing_records)}."
        )

    return violations


def format_verified_facts_brief(mcp_result: dict[str, Any]) -> str:
    """Render a concise, dynamically computed ground-truth checklist from MCP records."""
    if not mcp_result or mcp_result.get("status") != "ok":
        return "MCP query did not succeed; no verified records available."
    facts = analyze_mcp_records(mcp_result)
    records = list(mcp_result.get("records") or [])
    if not records:
        return "Match Count: 0 (no matching records in SQLite)."

    lines = [f"VERIFIED MCP GROUND TRUTH (Match Count: {facts['match_count']}):"]

    # Record categories
    rt = facts["record_types"]
    if rt["base_game"]:
        items = "; ".join(f"[ID {r['game_id']}] {r['title']}" for r in rt["base_game"])
        lines.append(f"- Base Game ({len(rt['base_game'])}): {items}")
    if rt["season"]:
        items = "; ".join(f"[ID {r['game_id']}] {r['title']}" for r in rt["season"])
        lines.append(f"- Season Record ({len(rt['season'])}): {items}")
    if rt["episode"]:
        items = "; ".join(f"[ID {r['game_id']}] {r['title']}" for r in rt["episode"])
        lines.append(f"- Individual Episode Records ({len(rt['episode'])}): {items}")

    # Release dates
    if facts["earliest_release"]:
        e = facts["earliest_release"]
        e_items = "; ".join(f"[ID {r['game_id']}] {r['title']}" for r in e["records"])
        lines.append(f"- Earliest Release Date: {e['date']} -> {e_items}")
    if facts["latest_release"]:
        l_rel = facts["latest_release"]
        l_items = "; ".join(f"[ID {r['game_id']}] {r['title']}" for r in l_rel["records"])
        lines.append(f"- Latest Release Date (MOST RECENT): {l_rel['date']} -> {l_items}")

    # Ratings
    r_info = facts["ratings"]
    if r_info["rated_records"]:
        rated_str = "; ".join(
            f"[ID {r['game_id']}] {r['title']}: {r['rating']} ({r['ratings_count']} ratings)"
            for r in r_info["rated_records"]
        )
        lines.append(f"- Individual Displayed Ratings ({r_info['rated_count']} rated): {rated_str}")
    if r_info["unrated_records"]:
        unrated_str = "; ".join(
            f"[ID {r['game_id']}] {r['title']} ({r['ratings_count'] or 0} ratings)"
            for r in r_info["unrated_records"]
        )
        lines.append(
            f"- Unrated / Null Ratings ({r_info['unrated_count']} records — insufficient ratings "
            f"for a displayed user rating; DO NOT claim a single rating is the overall average): {unrated_str}"
        )

    # Metacritic
    mc = facts["metacritic"]
    if mc["scored_records"]:
        mc_str = "; ".join(
            f"[ID {r['game_id']}] {r['title']}: {r['metacritic']}"
            for r in mc["scored_records"]
        )
        lines.append(f"- Metacritic Recorded: {mc_str}")
    if mc["unscored_records"]:
        mc_null_ids = [r["game_id"] for r in mc["unscored_records"]]
        lines.append(f"- Metacritic Not Recorded (null): IDs {mc_null_ids}")

    # Developers & Publishers
    dp = facts["developers_and_publishers"]
    lines.append(f"- Distinct Developers Across Records: {', '.join(dp['distinct_developers']) or 'Not recorded'}")
    lines.append(f"- Distinct Publishers Across Records: {', '.join(dp['distinct_publishers']) or 'Not recorded'}")
    if dp["records_missing_publisher"]:
        miss_str = "; ".join(
            f"[ID {r['game_id']}] {r['title']}" for r in dp["records_missing_publisher"]
        )
        lines.append(f"- Publisher Not Recorded (null): {miss_str}")

    return "\n".join(lines)


def format_compact_records_table(mcp_result: dict[str, Any]) -> str:
    """Format exact unmodified SQLite records into a compact token-efficient list."""
    records = list((mcp_result or {}).get("records") or [])
    if not records:
        return "No matching records."
    lines = []
    for idx, rec in enumerate(records, start=1):
        rec_type = classify_record_type(rec.get("title") or "")
        rating_val = (
            f"{rec['rating']} ({rec['ratings_count']} ratings)"
            if rec.get("rating") is not None
            else f"Not recorded ({rec.get('ratings_count') or 0} ratings - insufficient ratings)"
        )
        lines.append(
            f"{idx}. [{rec_type}] [ID {rec['game_id']}] {rec['title']} | "
            f"Released: {rec.get('released') or 'Not recorded'} | "
            f"Rating: {rating_val} | "
            f"Metacritic: {rec['metacritic'] if rec.get('metacritic') is not None else 'Not recorded'} | "
            f"Developers: {rec.get('developers') or 'Not recorded'} | "
            f"Publishers: {rec.get('publishers') or 'Not recorded'} | "
            f"Genres: {rec.get('genres') or 'Not recorded'} | "
            f"ESRB: {rec.get('esrb_rating') or 'Not recorded'} | "
            f"Platforms: {rec.get('platforms') or 'Not recorded'}"
        )
    return "\n".join(lines)


def format_grouped_verified_records(mcp_result: dict[str, Any]) -> str:
    """Format exact SQLite records grouped into Base Game, Season Record, and Episodes."""
    records = list((mcp_result or {}).get("records") or [])
    if not records:
        return "No matching records found in the SQLite database."

    groups: dict[str, list[dict[str, Any]]] = {
        "base_game": [],
        "season": [],
        "episode": [],
    }
    for rec in records:
        groups[classify_record_type(rec.get("title") or "")].append(rec)

    headings = [
        ("base_game", "#### Base Game"),
        ("season", "#### Season Record"),
        ("episode", "#### Individual Episode Records"),
    ]
    sections: list[str] = []
    for key, heading in headings:
        items = groups[key]
        if not items:
            continue
        lines = [heading]
        for rec in items:
            rating_str = (
                f"{rec['rating']}/5 ({rec['ratings_count']} ratings)"
                if rec.get("rating") is not None
                else f"Not recorded (insufficient ratings: {rec.get('ratings_count') or 0})"
            )
            metacritic_str = (
                str(rec["metacritic"])
                if rec.get("metacritic") is not None
                else "Not recorded"
            )
            developers_str = rec.get("developers") or "Not recorded"
            publishers_str = rec.get("publishers") or "Not recorded"
            genres_str = rec.get("genres") or "Not recorded"
            esrb_str = rec.get("esrb_rating") or "Not recorded"
            platforms_str = rec.get("platforms") or "Not recorded"
            lines.append(
                f"- **[ID {rec['game_id']}] {rec['title']}**\n"
                f"  - Released: {rec.get('released') or 'Not recorded'}\n"
                f"  - User Rating: {rating_str} | Metacritic: {metacritic_str}\n"
                f"  - Developers: {developers_str} | Publishers: {publishers_str}\n"
                f"  - Genres: {genres_str} | ESRB Rating: {esrb_str}\n"
                f"  - Platforms: {platforms_str}"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def validate_prose_contradictions(
    prose_text: str,
    mcp_result: dict[str, Any] | None,
) -> list[str]:
    """Check LLM prose strictly for factual contradictions against actual MCP records."""
    if not mcp_result or mcp_result.get("status") != "ok":
        return []
    records = list(mcp_result.get("records") or [])
    if not records:
        return []

    text = (prose_text or "").strip()
    if not text:
        return ["Verified overview prose cannot be empty."]

    facts = analyze_mcp_records(mcp_result)
    violations: list[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    # 1. False recency claim
    latest = facts["latest_release"]
    if latest and len(facts["distinct_release_dates"]) > 1:
        latest_date = latest["date"]
        latest_ids = {str(r["game_id"]) for r in latest["records"]}
        latest_norm_titles = [normalize_text(r["title"]) for r in latest["records"]]
        recency_re = re.compile(
            r"\b(most recent|most recently released|latest release|latest entry|latest game|newest)\b",
            re.IGNORECASE,
        )
        for sentence in sentences:
            stripped_heading = re.sub(r"[*#`\-•]+", "", sentence).strip()
            if stripped_heading.endswith(":"):
                continue
            if recency_re.search(sentence):
                norm_sent = normalize_text(sentence)
                has_latest_date = latest_date in sentence
                has_latest_id_or_title = (
                    any(gid in sentence for gid in latest_ids)
                    or any(t and t in norm_sent for t in latest_norm_titles)
                )
                if not (has_latest_date and has_latest_id_or_title):
                    latest_desc = ", ".join(
                        f"{r['title']} (ID {r['game_id']}, released {r['released']})"
                        for r in latest["records"]
                    )
                    violations.append(
                        f"Release-date inaccuracy in '{sentence}': the actual latest release "
                        f"in the MCP records is {latest_desc}."
                    )

    # 2. False or unscoped average rating claim
    ratings_info = facts["ratings"]
    avg_pattern = re.compile(
        r"(?P<prefix>\b(?:not|no|never|without|rather than)\s+(?:an?\s+|the\s+)?)?"
        r"\b(?:average|mean)\s+(?:user\s+)?rating\b(?P<clause>[^.\n]*)",
        re.IGNORECASE,
    )
    for match in avg_pattern.finditer(text):
        if match.group("prefix"):
            continue
        clause = match.group("clause") or ""
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", clause)
        if ratings_info["unrated_count"] > 0:
            rated_mean = ratings_info["rated_subset_mean"]
            has_scope_qualifier = bool(
                re.search(
                    r"\b(rated records?|rated entries|rated games|of the \d+ rated|excluding unrated|only the \d+)\b",
                    clause,
                    re.IGNORECASE,
                )
            )
            if numbers:
                claimed_val = float(numbers[0])
                if rated_mean is None or abs(claimed_val - rated_mean) > 0.02:
                    violations.append(
                        f"Unsupported average rating claim ('average rating{clause}'): "
                        f"do not report {claimed_val} as an overall average across all "
                        f"{facts['match_count']} records when {ratings_info['unrated_count']} "
                        "record(s) have no displayed user rating."
                    )
                elif not has_scope_qualifier:
                    violations.append(
                        f"Average rating claim ('average rating{clause}') must explicitly "
                        f"specify it covers only the {ratings_info['rated_count']} rated records."
                    )
            elif not has_scope_qualifier:
                violations.append(
                    "Do not state an unqualified average rating when unrated records exist."
                )

    # 3. Unsupported blanket developer & publisher claim
    dev_pub = facts["developers_and_publishers"]
    if not dev_pub["has_uniform_publisher"] or not dev_pub["has_uniform_developer"]:
        blanket_dev_pub = re.compile(
            r"\b(?:the\s+games|all\s+(?:six|\d+)\s+(?:games|records|titles)|they)\s+"
            r"(?:are|were)\s+developed\s+and\s+published\s+by\b"
            r"|\bdevelopers?\s+and\s+publishers?\s+(?:are|were)\s+[^.\n]*\bfor\s+all\s+(?:records|games|entries)\b"
            r"|\bno\s+(?:records|games|entries)\s+where\s+(?:the\s+)?publisher(?:s)?(?:\s+field)?\s+is\s+"
            r"(?:not\s+recorded|null|missing|empty|none)\b",
            re.IGNORECASE,
        )
        for sentence in sentences:
            if blanket_dev_pub.search(sentence):
                violations.append(
                    f"Unsupported blanket developer/publisher claim in '{sentence}': "
                    f"developers vary ({dev_pub['distinct_developers']}) and/or publisher is "
                    f"not recorded for {[r['game_id'] for r in dev_pub['records_missing_publisher']]}."
                )

    # 4. Fabricated zero rating counts
    actual_counts = {
        int(rec["ratings_count"])
        for rec in records
        if rec.get("ratings_count") is not None
    }
    if actual_counts and 0 not in actual_counts:
        if re.search(r"\brating\s+count\**:?\s*0\b|\b0\s+ratings\b", text.lower()):
            violations.append(
                f"Fabricated '0' rating count detected; actual ratings_count values in MCP records are {sorted(actual_counts)}."
            )

    return violations


def build_grounded_verification_response(
    mcp_result: dict[str, Any],
    draft_answer: str,
) -> str:
    """Build a strictly grounded Verification Audit + Final Verified Answer from live MCP data."""
    facts = analyze_mcp_records(mcp_result)
    draft_violations = validate_answer_against_mcp_records(draft_answer, mcp_result)
    records = list(mcp_result.get("records") or [])
    match_count = facts["match_count"]

    rt = facts["record_types"]
    cat_parts = []
    if rt["base_game"]:
        cat_parts.append(f"{len(rt['base_game'])} base game record")
    if rt["season"]:
        cat_parts.append(f"{len(rt['season'])} season record")
    if rt["episode"]:
        cat_parts.append(f"{len(rt['episode'])} individual episode record(s)")
    categories_text = ", ".join(cat_parts) if cat_parts else f"{match_count} game record(s)"

    earliest = facts["earliest_release"]
    latest = facts["latest_release"]
    earliest_text = (
        f"{earliest['date']} ("
        + ", ".join(f"[ID {r['game_id']}] {r['title']}" for r in earliest["records"])
        + ")"
        if earliest
        else "Not recorded"
    )
    latest_text = (
        f"{latest['date']} ("
        + ", ".join(f"[ID {r['game_id']}] {r['title']}" for r in latest["records"])
        + ")"
        if latest
        else "Not recorded"
    )

    ratings_info = facts["ratings"]
    rated_list = "; ".join(
        f"[ID {r['game_id']}] {r['title']}: {r['rating']}/5 ({r['ratings_count']} ratings)"
        for r in ratings_info["rated_records"]
    )
    unrated_list = "; ".join(
        f"[ID {r['game_id']}] {r['title']} ({r['ratings_count'] or 0} ratings)"
        for r in ratings_info["unrated_records"]
    )

    mc_info = facts["metacritic"]
    mc_scored = (
        "; ".join(
            f"[ID {r['game_id']}] {r['title']}: {r['metacritic']}"
            for r in mc_info["scored_records"]
        )
        if mc_info["scored_records"]
        else "None"
    )
    mc_null_ids = [r["game_id"] for r in mc_info["unscored_records"]]

    dp = facts["developers_and_publishers"]
    missing_pub_text = (
        ", ".join(
            f"[ID {r['game_id']}] {r['title']}" for r in dp["records_missing_publisher"]
        )
        if dp["records_missing_publisher"]
        else "None"
    )

    corrections_lines = (
        "\n".join(f"  - Corrected: {v}" for v in draft_violations)
        if draft_violations
        else "  - Confirmed all claims in the Game Answer Agent draft match the authoritative MCP SQLite records."
    )

    audit_section = (
        "### Verification Audit\n"
        f"- **Record Count & Coverage**: Verified `{match_count}` matching SQLite record(s) "
        f"({categories_text}) directly against the live FastMCP `search_games` result.\n"
        f"- **Release-Date Chronology**: Earliest release date is `{earliest_text}`; "
        f"strictly latest release date is `{latest_text}`.\n"
        f"- **Ratings & Calculation Scope**: {ratings_info['rated_count']} record(s) have a "
        f"displayed user rating ({rated_list or 'None'}). "
        f"{ratings_info['unrated_count']} record(s) have `null` / insufficient ratings for a "
        f"displayed user rating ({unrated_list or 'None'}). Individual ratings are reported "
        f"per record rather than an overall average across all {match_count} records.\n"
        f"- **Metacritic & Null Fields**: Recorded Metacritic score(s): {mc_scored}. "
        f"Metacritic is Not recorded (`null`) for IDs {mc_null_ids}.\n"
        f"- **Developers & Publishers (Separate Fields)**: Distinct developers across records: "
        f"{', '.join(dp['distinct_developers']) or 'Not recorded'}. "
        f"Distinct publishers where present: {', '.join(dp['distinct_publishers']) or 'Not recorded'}. "
        f"Publisher is Not recorded (`null`) for: {missing_pub_text}.\n"
        f"- **Corrections Applied to Draft**:\n{corrections_lines}"
    )

    overview_parts = [
        f"The SQLite game database returned **{match_count} matching record(s)** for "
        f"\"{mcp_result.get('query')}\", consisting of {categories_text}.",
    ]
    if earliest and latest:
        overview_parts.append(
            f"Release dates span from **{earliest['date']}** to **{latest['date']}**, "
            f"with the strictly latest release being "
            + ", ".join(f"**{r['title']}** (ID {r['game_id']})" for r in latest["records"])
            + f" on **{latest['date']}**."
        )
    if ratings_info["rated_records"]:
        ind_str = ", ".join(
            f"{r['title']} (ID {r['game_id']}): {r['rating']}/5 ({r['ratings_count']} ratings)"
            for r in ratings_info["rated_records"]
        )
        if ratings_info["unrated_count"] > 0:
            overview_parts.append(
                f"Individual displayed user ratings are recorded for {ratings_info['rated_count']} "
                f"of the {match_count} entries ({ind_str}), while the remaining "
                f"{ratings_info['unrated_count']} record(s) have insufficient ratings for a "
                "displayed user rating (not combined into an overall average across all records)."
            )
        else:
            overview_parts.append(f"Individual displayed user ratings: {ind_str}.")
    if mc_info["scored_records"]:
        overview_parts.append(
            f"A Metacritic score is recorded only for {mc_scored}; Metacritic is Not recorded for the remaining record(s)."
        )
    dev_sentence = (
        f"Developer attribution varies across records ({', '.join(dp['distinct_developers'])})"
        if not dp["has_uniform_developer"]
        else f"Developer across records: {', '.join(dp['distinct_developers'])}"
    )
    if dp["records_missing_publisher"]:
        pub_sentence = (
            f"publisher is listed as {', '.join(dp['distinct_publishers'])} where present "
            f"and is **Not recorded** for {missing_pub_text}"
        )
    else:
        pub_sentence = f"publisher is listed as {', '.join(dp['distinct_publishers'])}"
    overview_parts.append(f"{dev_sentence}; {pub_sentence}.")

    overview_paragraph = " ".join(overview_parts)
    grouped_records = format_grouped_verified_records(mcp_result)

    return (
        f"{audit_section}\n\n"
        f"### Final Verified Answer\n"
        f"{overview_paragraph}\n\n"
        f"{grouped_records}"
    )


class MCPFactAuditInput(BaseModel):
    """Input schema for the independent MCP factual verification tool."""

    query: str = Field(
        ...,
        description="The exact game search query to re-verify against the FastMCP SQLite server.",
    )
    draft_answer: str = Field(
        default="",
        description=(
            "Optional draft answer text to audit. If omitted, automatically audits the "
            "latest Game Answer Agent output."
        ),
    )


class MCPFactAuditTool(BaseTool):
    """Read-only verification tool enabling Agent 3 to audit claims directly against MCP."""

    name: str = "verify_against_mcp_records"
    description: str = (
        "Independently query the FastMCP SQLite server for the original game records and "
        "audit the draft answer for factual accuracy: exact match count, chronological "
        "earliest/latest release dates, individual per-record ratings vs unrated nulls, "
        "separate developer and publisher fields (including missing publishers and "
        "co-developers), Metacritic/ESRB null fields, and base-game vs season vs episode "
        "distinctions."
    )
    args_schema: type[BaseModel] = MCPFactAuditInput

    _client: MCPGameClient = PrivateAttr()
    _default_limit: int = PrivateAttr(default=DEFAULT_SEARCH_LIMIT)
    _audit_history: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _draft_answer_provider: Any = PrivateAttr(default=None)

    def __init__(
        self,
        client: MCPGameClient | None = None,
        db_path: str | Path | None = None,
        server_script: str | Path = MCP_SERVER_SCRIPT,
        default_limit: int = DEFAULT_SEARCH_LIMIT,
        draft_answer_provider: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = client or MCPGameClient(
            server_script=server_script, db_path=db_path
        )
        self._default_limit = default_limit
        self._audit_history = []
        self._draft_answer_provider = draft_answer_provider

    def set_draft_answer_provider(self, provider: Any) -> None:
        """Register a callable returning Agent 2's draft answer for automatic auditing."""
        self._draft_answer_provider = provider

    @property
    def audit_history(self) -> list[dict[str, Any]]:
        return list(self._audit_history)

    def reset_history(self) -> None:
        self._audit_history.clear()

    def _run(self, query: str, draft_answer: str = "") -> str:
        target_draft = (draft_answer or "").strip()
        if not target_draft and callable(self._draft_answer_provider):
            target_draft = (self._draft_answer_provider() or "").strip()

        mcp_result = self._client.search_games(query=query, limit=self._default_limit)
        facts = analyze_mcp_records(mcp_result)
        violations = (
            validate_answer_against_mcp_records(target_draft, mcp_result)
            if target_draft
            else []
        )
        report = {
            "status": mcp_result.get("status"),
            "query": query,
            "is_grounded": len(violations) == 0,
            "detected_violations": violations,
            "ground_truth_summary": format_verified_facts_brief(mcp_result),
            "authoritative_records_table": format_compact_records_table(mcp_result),
        }
        self._audit_history.append({**report, "verified_facts": facts})
        return json.dumps(report, indent=2, ensure_ascii=False)
