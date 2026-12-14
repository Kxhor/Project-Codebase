"""LangChain MultiServerMCPClient integration and CrewAI tool adapters.

This module connects to ``mcp_server.py`` over real MCP stdio transport via
LangChain's ``MultiServerMCPClient``, dynamically discovers MCP tools as
LangChain tools, executes real MCP tool calls, records every raw MCP request
and response, and adapts discovered LangChain MCP tools into CrewAI
``BaseTool`` instances for use by CrewAI agents.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, TypeVar

from config import get_config
from crewai.tools import BaseTool as CrewAIBaseTool
from langchain_core.tools import BaseTool as LangChainBaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model

T = TypeVar("T")


class MCPConnectionError(RuntimeError):
    """Raised when the FastMCP server cannot be reached or fails during discovery."""


@dataclass
class MCPToolCallRecord:
    """Structured audit log of a single real MCP tool execution."""

    tool_name: str
    arguments: dict[str, Any]
    raw_response: str
    parsed_response: dict[str, Any] | list[Any] | str | None
    status: str
    duration_ms: float
    timestamp_utc: str
    invoked_by: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MCPExecutionRecorder:
    """Thread-safe recorder capturing every raw MCP tool invocation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[MCPToolCallRecord] = []

    def record(self, entry: MCPToolCallRecord) -> None:
        with self._lock:
            self._records.append(entry)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    @property
    def records(self) -> list[MCPToolCallRecord]:
        with self._lock:
            return list(self._records)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.records]


def _run_async(coro: Coroutine[Any, Any, T], timeout_seconds: float | None = None) -> T:
    """Execute an async coroutine safely from synchronous CrewAI/Streamlit contexts."""

    async def _with_timeout() -> T:
        if timeout_seconds is not None:
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        return await coro

    try:
        asyncio.get_running_loop()
        loop_running = True
    except RuntimeError:
        loop_running = False

    if not loop_running:
        return asyncio.run(_with_timeout())

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, _with_timeout())
        return future.result()


def _normalize_mcp_output(raw_output: Any) -> str:
    """Convert LangChain/MCP tool content payloads into a clean string."""
    if isinstance(raw_output, str):
        return raw_output
    if isinstance(raw_output, list):
        text_parts: list[str] = []
        for item in raw_output:
            if isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                text_parts.append(str(item["text"]))
            else:
                text_parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(text_parts)
    if isinstance(raw_output, dict):
        return json.dumps(raw_output, indent=2, ensure_ascii=False)
    return str(raw_output)


def _try_parse_json(raw_text: str) -> dict[str, Any] | list[Any] | str:
    try:
        return json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return raw_text


def _build_pydantic_args_schema(tool_name: str, lc_tool: LangChainBaseTool) -> type[BaseModel]:
    """Create a Pydantic v2 input schema from a LangChain MCP tool's JSON Schema."""
    raw_schema = lc_tool.args_schema
    if isinstance(raw_schema, type) and issubclass(raw_schema, BaseModel):
        return raw_schema

    json_schema = raw_schema if isinstance(raw_schema, dict) else {}
    properties: dict[str, Any] = json_schema.get("properties", {}) or {}
    required: set[str] = set(json_schema.get("required", []) or [])

    type_map: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list[Any],
        "object": dict[str, Any],
    }

    fields: dict[str, Any] = {}
    for prop_name, prop_spec in properties.items():
        if not isinstance(prop_spec, dict):
            continue
        json_type = prop_spec.get("type")
        py_type = type_map.get(json_type, Any)
        description = str(prop_spec.get("description", ""))
        if prop_name in required and "default" not in prop_spec:
            fields[prop_name] = (py_type, Field(..., description=description))
        else:
            default_val = prop_spec.get("default", None)
            fields[prop_name] = (py_type | None, Field(default=default_val, description=description))

    safe_model_name = "".join(part.capitalize() for part in tool_name.split("_")) + "Input"
    return create_model(
        safe_model_name,
        __config__=ConfigDict(extra="ignore"),
        **fields,
    )


class EnvironmentalMCPClient:
    """Manages real FastMCP stdio connections via LangChain MultiServerMCPClient."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        server_script: str | Path | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        cfg = get_config(db_path=db_path)
        self.db_path = cfg.db_path
        self.server_script = Path(server_script or cfg.mcp_server_script).resolve()
        self.server_name = cfg.mcp_server_name
        self.python_executable = cfg.python_executable
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else cfg.mcp_call_timeout_seconds
        )

    def _build_client(self) -> MultiServerMCPClient:
        if not self.server_script.exists():
            raise MCPConnectionError(
                f"FastMCP server script not found at '{self.server_script}'."
            )
        child_env = os.environ.copy()
        child_env["AIR_QUALITY_DB_PATH"] = str(self.db_path)
        child_env["PYTHONUNBUFFERED"] = "1"
        return MultiServerMCPClient(
            {
                self.server_name: {
                    "command": self.python_executable,
                    "args": [str(self.server_script), "--db-path", str(self.db_path)],
                    "transport": "stdio",
                    "env": child_env,
                }
            }
        )

    async def adiscover_tools(self) -> list[LangChainBaseTool]:
        """Connect to the FastMCP server and return discovered LangChain MCP tools."""
        client = self._build_client()
        try:
            return await client.get_tools(server_name=self.server_name)
        except Exception as exc:
            raise MCPConnectionError(
                f"Failed to connect to FastMCP server '{self.server_script}': {exc}"
            ) from exc

    def discover_tools(self) -> list[LangChainBaseTool]:
        """Synchronously discover LangChain MCP tools from the FastMCP server."""
        return _run_async(self.adiscover_tools(), timeout_seconds=self.timeout_seconds)

    def list_tool_metadata(self) -> list[dict[str, Any]]:
        """Return structured metadata for all tools discovered on the FastMCP server."""
        tools = self.discover_tools()
        metadata = []
        for tool in tools:
            schema = tool.args_schema if isinstance(tool.args_schema, dict) else {}
            metadata.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": schema,
                }
            )
        return metadata

    async def ainvoke_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        recorder: MCPExecutionRecorder | None = None,
        invoked_by: str = "mcp_client",
    ) -> MCPToolCallRecord:
        """Execute one real MCP tool call through LangChain MultiServerMCPClient."""
        clean_args = {k: v for k, v in (arguments or {}).items() if v is not None}
        client = self._build_client()
        started = time.perf_counter()
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            async with client.session(self.server_name) as session:
                tools = await load_mcp_tools(session)
                tool_map = {t.name: t for t in tools}
                if tool_name not in tool_map:
                    raise MCPConnectionError(
                        f"MCP tool '{tool_name}' not found on server. "
                        f"Available tools: {sorted(tool_map.keys())}"
                    )
                raw_result = await tool_map[tool_name].ainvoke(clean_args)
            raw_text = _normalize_mcp_output(raw_result)
            parsed = _try_parse_json(raw_text)
            status = (
                parsed.get("status", "ok")
                if isinstance(parsed, dict)
                else "ok"
            )
        except Exception as exc:
            error_payload = {
                "status": "error",
                "tool": tool_name,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            raw_text = json.dumps(error_payload, indent=2)
            parsed = error_payload
            status = "error"

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        entry = MCPToolCallRecord(
            tool_name=tool_name,
            arguments=clean_args,
            raw_response=raw_text,
            parsed_response=parsed,
            status=status,
            duration_ms=duration_ms,
            timestamp_utc=timestamp,
            invoked_by=invoked_by,
        )
        if recorder is not None:
            recorder.record(entry)
        return entry

    def invoke_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        recorder: MCPExecutionRecorder | None = None,
        invoked_by: str = "mcp_client",
    ) -> MCPToolCallRecord:
        """Synchronously execute one real MCP tool call via MultiServerMCPClient."""
        return _run_async(
            self.ainvoke_tool(
                tool_name,
                arguments,
                recorder=recorder,
                invoked_by=invoked_by,
            ),
            timeout_seconds=self.timeout_seconds,
        )

    async def ainvoke_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        recorder: MCPExecutionRecorder | None = None,
        invoked_by: str = "mcp_client",
    ) -> list[MCPToolCallRecord]:
        """Execute multiple real MCP tool calls inside a single MultiServerMCPClient session."""
        client = self._build_client()
        results: list[MCPToolCallRecord] = []
        try:
            async with client.session(self.server_name) as session:
                tools = await load_mcp_tools(session)
                tool_map = {t.name: t for t in tools}

                for tool_name, arguments in calls:
                    clean_args = {k: v for k, v in (arguments or {}).items() if v is not None}
                    started = time.perf_counter()
                    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    try:
                        if tool_name not in tool_map:
                            raise MCPConnectionError(
                                f"MCP tool '{tool_name}' not found on server. "
                                f"Available tools: {sorted(tool_map.keys())}"
                            )
                        raw_result = await tool_map[tool_name].ainvoke(clean_args)
                        raw_text = _normalize_mcp_output(raw_result)
                        parsed = _try_parse_json(raw_text)
                        status = parsed.get("status", "ok") if isinstance(parsed, dict) else "ok"
                    except Exception as exc:
                        error_payload = {
                            "status": "error",
                            "tool": tool_name,
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }
                        raw_text = json.dumps(error_payload, indent=2)
                        parsed = error_payload
                        status = "error"

                    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    entry = MCPToolCallRecord(
                        tool_name=tool_name,
                        arguments=clean_args,
                        raw_response=raw_text,
                        parsed_response=parsed,
                        status=status,
                        duration_ms=duration_ms,
                        timestamp_utc=timestamp,
                        invoked_by=invoked_by,
                    )
                    if recorder is not None:
                        recorder.record(entry)
                    results.append(entry)
        except Exception as exc:
            raise MCPConnectionError(
                f"Failed to communicate with FastMCP server '{self.server_script}': {exc}"
            ) from exc

        return results

    def invoke_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        recorder: MCPExecutionRecorder | None = None,
        invoked_by: str = "mcp_client",
    ) -> list[MCPToolCallRecord]:
        """Synchronously execute multiple MCP tool calls over one shared MCP session."""
        return _run_async(
            self.ainvoke_batch(calls, recorder=recorder, invoked_by=invoked_by),
            timeout_seconds=self.timeout_seconds * max(1, len(calls)),
        )


class LangChainMCPCrewTool(CrewAIBaseTool):
    """CrewAI BaseTool adapter delegating execution to a discovered LangChain MCP tool."""

    name: str
    description: str
    args_schema: type[BaseModel]

    _mcp_client: EnvironmentalMCPClient = PrivateAttr()
    _recorder: MCPExecutionRecorder | None = PrivateAttr(default=None)
    _invoked_by: str = PrivateAttr(default="crewai_agent")
    _langchain_tool: LangChainBaseTool = PrivateAttr()

    def __init__(
        self,
        *,
        langchain_tool: LangChainBaseTool,
        mcp_client: EnvironmentalMCPClient,
        recorder: MCPExecutionRecorder | None = None,
        invoked_by: str = "crewai_agent",
    ) -> None:
        schema_cls = _build_pydantic_args_schema(langchain_tool.name, langchain_tool)
        super().__init__(
            name=langchain_tool.name,
            description=langchain_tool.description or f"MCP tool: {langchain_tool.name}",
            args_schema=schema_cls,
        )
        self._mcp_client = mcp_client
        self._recorder = recorder
        self._invoked_by = invoked_by
        self._langchain_tool = langchain_tool

    def _run(self, **kwargs: Any) -> str:
        """Invoke the backing FastMCP tool via LangChain MultiServerMCPClient."""
        clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        record = self._mcp_client.invoke_tool(
            self.name,
            clean_kwargs,
            recorder=self._recorder,
            invoked_by=self._invoked_by,
        )
        return record.raw_response


def build_crewai_mcp_tools(
    mcp_client: EnvironmentalMCPClient,
    *,
    recorder: MCPExecutionRecorder | None = None,
    allowed_tool_names: set[str] | None = None,
    invoked_by: str = "crewai_agent",
) -> list[LangChainMCPCrewTool]:
    """Discover tools via LangChain MultiServerMCPClient and adapt them for CrewAI agents."""
    discovered = mcp_client.discover_tools()
    adapted: list[LangChainMCPCrewTool] = []
    for lc_tool in discovered:
        if allowed_tool_names is not None and lc_tool.name not in allowed_tool_names:
            continue
        adapted.append(
            LangChainMCPCrewTool(
                langchain_tool=lc_tool,
                mcp_client=mcp_client,
                recorder=recorder,
                invoked_by=invoked_by,
            )
        )
    return adapted
