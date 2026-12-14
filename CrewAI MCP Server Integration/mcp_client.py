"""CrewAI-compatible MCP stdio client and dynamic BaseTool wrappers for MovieLens FastMCP."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crewai.mcp import MCPServerStdio
from crewai.mcp.client import MCPClient
from crewai.mcp.transports.stdio import StdioTransport
from crewai.tools import BaseTool
from crewai.utilities.pydantic_schema_utils import create_model_from_schema
from pydantic import BaseModel, ConfigDict, PrivateAttr

from config import (
    DEFAULT_DB_PATH,
    DEFAULT_MCP_SERVER_SCRIPT,
    missing_mcp_server_instructions,
)

# Common parameter aliases compact local models occasionally produce when invoking
# single-string-parameter MCP tools.
_PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "query": ("title", "keyword", "movie_title", "search", "term", "name"),
    "movie_title": ("title", "movie", "query", "name"),
    "genre": ("genre_name", "category", "query", "name"),
}


class MCPUnavailableError(RuntimeError):
    """Raised when the FastMCP server cannot be started, reached, or queried."""


@dataclass(frozen=True)
class MCPToolMetadata:
    """Metadata discovered dynamically from the MCP server via list_tools."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class MCPToolExecution:
    """Recorded trace of an actual MCP tool invocation over stdio."""

    tool_name: str
    arguments: dict[str, Any]
    raw_output: str
    parsed_output: Any
    is_error: bool
    duration_ms: float


class _EmptyMCPToolArgs(BaseModel):
    """Permissive empty schema for zero-argument MCP tools."""

    model_config = ConfigDict(extra="ignore")


def _run_coroutine_sync(coro: Any) -> Any:
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(ctx.run, asyncio.run, coro)
        return future.result()


def _parse_json_if_possible(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return stripped
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def build_mcp_server_config(
    server_script: Path | str = DEFAULT_MCP_SERVER_SCRIPT,
    db_path: Path | str | None = DEFAULT_DB_PATH,
    python_executable: str | None = None,
) -> MCPServerStdio:
    """Build CrewAI's native MCPServerStdio config targeting Project 7's FastMCP server."""
    resolved_script = Path(server_script).expanduser().resolve()
    if not resolved_script.is_file():
        raise MCPUnavailableError(missing_mcp_server_instructions(resolved_script))

    env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    if db_path is not None:
        env["MOVIELENS_DB_PATH"] = str(Path(db_path).expanduser().resolve())

    return MCPServerStdio(
        command=python_executable or sys.executable,
        args=[str(resolved_script)],
        env=env,
        cache_tools_list=False,
    )


def normalize_schema_for_local_llm(input_schema: dict[str, Any]) -> dict[str, Any]:
    """Flatten nullable ``anyOf`` unions into primitive JSON types for compact local LLMs.

    Ollama's native tool-calling parser for compact models such as ``qwen2.5:1.5b``
    can skip emitting tool calls when any tool schema contains ``anyOf`` nullable
    unions (e.g., ``str | None``). Flattening nullable unions to flat primitive
    types preserves every discovered MCP tool while keeping native tool calls reliable.
    """
    raw_props: dict[str, Any] = dict((input_schema or {}).get("properties") or {})
    normalized_props: dict[str, Any] = {}
    required = list((input_schema or {}).get("required") or [])

    for name, raw_spec in raw_props.items():
        if not isinstance(raw_spec, dict):
            normalized_props[name] = raw_spec
            continue

        spec = dict(raw_spec)
        if "anyOf" in spec and isinstance(spec["anyOf"], list):
            non_null = [
                branch
                for branch in spec["anyOf"]
                if isinstance(branch, dict) and branch.get("type") != "null"
            ]
            spec.pop("anyOf", None)
            if non_null and "type" in non_null[0]:
                spec["type"] = non_null[0]["type"]
            else:
                spec["type"] = "string"

            if spec.get("default") is None:
                if spec["type"] == "string":
                    spec["default"] = ""
                elif spec["type"] == "integer":
                    spec["default"] = 0
                elif spec["type"] == "number":
                    spec["default"] = 0.0
                elif spec["type"] == "boolean":
                    spec["default"] = False

        normalized_props[name] = spec

    result: dict[str, Any] = {
        "type": "object",
        "properties": normalized_props,
    }
    if required:
        result["required"] = required
    return result


def _allows_null(prop_spec: dict[str, Any]) -> bool:
    if prop_spec.get("type") == "null":
        return True
    any_of = prop_spec.get("anyOf")
    if isinstance(any_of, list):
        return any(
            isinstance(branch, dict) and branch.get("type") == "null"
            for branch in any_of
        )
    return False


def sanitize_mcp_arguments(
    raw_args: dict[str, Any], input_schema: dict[str, Any]
) -> dict[str, Any]:
    """Align agent-provided kwargs with the discovered MCP JSON input schema."""
    props: dict[str, Any] = input_schema.get("properties") or {}
    required: list[str] = list(input_schema.get("required") or [])

    # Zero-argument tools (e.g., get_movie_count, get_rating_count) always take {}.
    if not props:
        return {}

    cleaned: dict[str, Any] = {}
    for key, value in raw_args.items():
        if key not in props or value is None:
            continue
        spec = props[key]
        if (
            key not in required
            and isinstance(spec, dict)
            and _allows_null(spec)
            and isinstance(value, str)
            and not value.strip()
        ):
            continue
        cleaned[key] = value

    # Map common aliases only when a required schema key is missing or blank.
    for req_key in required:
        current = cleaned.get(req_key)
        if current is None or (isinstance(current, str) and not current.strip()):
            for alias in _PARAM_ALIASES.get(req_key, ()):
                val = raw_args.get(alias)
                if val is not None and (not isinstance(val, str) or val.strip()):
                    cleaned[req_key] = val
                    break

    # Coerce simple scalar types cleanly (e.g., limit="10" -> 10).
    for key, spec in props.items():
        if key not in cleaned or not isinstance(spec, dict):
            continue
        expected_type = spec.get("type")
        val = cleaned[key]
        if expected_type == "integer" and not isinstance(val, int):
            try:
                cleaned[key] = int(val)
            except (TypeError, ValueError):
                cleaned.pop(key, None)
        elif expected_type == "string" and not isinstance(val, str):
            cleaned[key] = str(val)

    return cleaned


def _build_args_schema(tool_meta: MCPToolMetadata) -> type[BaseModel]:
    """Convert an MCP JSON Schema into a CrewAI-compatible flat Pydantic args_schema."""
    props = (tool_meta.input_schema or {}).get("properties") or {}
    if not props:
        return _EmptyMCPToolArgs

    flat_schema = normalize_schema_for_local_llm(tool_meta.input_schema)
    model_name = f"{tool_meta.name.replace('-', '_').replace(' ', '_')}Args"
    try:
        return create_model_from_schema(
            flat_schema,
            model_name=model_name,
            enrich_descriptions=True,
        )
    except Exception:
        return _EmptyMCPToolArgs


def _never_cache(*_args: Any, **_kwargs: Any) -> bool:
    return False


class MovieLensMCPTool(BaseTool):
    """CrewAI BaseTool wrapper that executes an actual discovered FastMCP tool over stdio."""

    name: str
    description: str
    args_schema: type[BaseModel] = _EmptyMCPToolArgs

    _mcp_client: MovieLensMCPClient = PrivateAttr()
    _mcp_tool_name: str = PrivateAttr()
    _input_schema: dict[str, Any] = PrivateAttr()

    def __init__(
        self,
        *,
        mcp_client: MovieLensMCPClient,
        tool_meta: MCPToolMetadata,
    ) -> None:
        args_schema = _build_args_schema(tool_meta)
        super().__init__(
            name=tool_meta.name,
            description=tool_meta.description or f"MovieLens MCP tool '{tool_meta.name}'.",
            args_schema=args_schema,
            cache_function=_never_cache,
        )
        self._mcp_client = mcp_client
        self._mcp_tool_name = tool_meta.name
        self._input_schema = dict(tool_meta.input_schema or {})

    def _run(self, **kwargs: Any) -> str:
        sanitized = sanitize_mcp_arguments(kwargs, self._input_schema)
        execution = self._mcp_client.call_tool(self._mcp_tool_name, sanitized)
        return execution.raw_output


class MovieLensMCPClient:
    """Manages real stdio MCP connections to Project 7's FastMCP server via CrewAI's MCPClient."""

    def __init__(
        self,
        server_config: MCPServerStdio | None = None,
        *,
        server_script: Path | str = DEFAULT_MCP_SERVER_SCRIPT,
        db_path: Path | str | None = DEFAULT_DB_PATH,
        python_executable: str | None = None,
        connect_timeout: int = 30,
        execution_timeout: int = 30,
        discovery_timeout: int = 30,
    ) -> None:
        self.server_config = server_config or build_mcp_server_config(
            server_script=server_script,
            db_path=db_path,
            python_executable=python_executable,
        )
        self.connect_timeout = connect_timeout
        self.execution_timeout = execution_timeout
        self.discovery_timeout = discovery_timeout
        self._execution_log: list[MCPToolExecution] = []

    @property
    def execution_log(self) -> list[MCPToolExecution]:
        """Return a snapshot of all MCP tool calls executed through this client."""
        return list(self._execution_log)

    def clear_execution_log(self) -> None:
        """Clear recorded MCP tool executions before a new workflow run."""
        self._execution_log.clear()

    def _create_client(self) -> MCPClient:
        """Create a fresh CrewAI StdioTransport and MCPClient for each session."""
        transport = StdioTransport(
            command=self.server_config.command,
            args=list(self.server_config.args),
            env=dict(self.server_config.env or {}),
        )
        return MCPClient(
            transport=transport,
            connect_timeout=self.connect_timeout,
            execution_timeout=self.execution_timeout,
            discovery_timeout=self.discovery_timeout,
            cache_tools_list=self.server_config.cache_tools_list,
        )

    async def discover_tools_async(self) -> list[MCPToolMetadata]:
        """Connect to the FastMCP server over stdio and discover all exposed MCP tools."""
        client = self._create_client()
        try:
            await client.connect()
            raw_tools = await client.list_tools(use_cache=False)
        except Exception as exc:
            raise MCPUnavailableError(
                f"Failed to connect to or discover tools from FastMCP server "
                f"({self.server_config.command} {' '.join(self.server_config.args)}): {exc}"
            ) from exc
        finally:
            try:
                if client.connected:
                    await client.disconnect()
            except Exception:
                pass

        discovered: list[MCPToolMetadata] = []
        for entry in raw_tools:
            name = str(entry.get("original_name") or entry.get("name") or "").strip()
            if not name:
                continue
            discovered.append(
                MCPToolMetadata(
                    name=name,
                    description=str(entry.get("description") or "").strip(),
                    input_schema=dict(entry.get("inputSchema") or {}),
                )
            )
        return discovered

    def discover_tools(self) -> list[MCPToolMetadata]:
        """Synchronously discover all tools exposed by the FastMCP server."""
        return _run_coroutine_sync(self.discover_tools_async())

    async def call_tool_async(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> MCPToolExecution:
        """Invoke an actual MCP tool over stdio and record its execution trace."""
        args = dict(arguments or {})
        start = time.perf_counter()
        client = self._create_client()
        try:
            await client.connect()
            result = await client.call_tool_result(tool_name, args)
        except Exception as exc:
            raise MCPUnavailableError(
                f"MCP tool '{tool_name}' failed over stdio transport: {exc}"
            ) from exc
        finally:
            try:
                if client.connected:
                    await client.disconnect()
            except Exception:
                pass

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_text = (
            result.content if isinstance(result.content, str) else str(result.content)
        )
        parsed = _parse_json_if_possible(raw_text)
        is_error = bool(result.is_error) or (
            isinstance(parsed, dict) and parsed.get("status") == "error"
        )
        execution = MCPToolExecution(
            tool_name=tool_name,
            arguments=args,
            raw_output=raw_text,
            parsed_output=parsed,
            is_error=is_error,
            duration_ms=duration_ms,
        )
        self._execution_log.append(execution)
        return execution

    def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> MCPToolExecution:
        """Synchronously invoke an actual MCP tool over stdio."""
        return _run_coroutine_sync(self.call_tool_async(tool_name, arguments))

    def create_crewai_tools(
        self, discovered_tools: list[MCPToolMetadata] | None = None
    ) -> tuple[list[BaseTool], list[MCPToolMetadata]]:
        """Wrap discovered MCP tools as CrewAI BaseTool objects."""
        tools_meta = (
            list(discovered_tools)
            if discovered_tools is not None
            else self.discover_tools()
        )
        if not tools_meta:
            raise MCPUnavailableError(
                "Connected to FastMCP server, but no MCP tools were discovered."
            )
        crewai_tools: list[BaseTool] = [
            MovieLensMCPTool(mcp_client=self, tool_meta=meta) for meta in tools_meta
        ]
        return crewai_tools, tools_meta
