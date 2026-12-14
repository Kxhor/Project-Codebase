"""Automated test suite for CrewAI Multi-Agent Orchestration with MCP Server Integration."""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests
from crewai import Process
from crewai.llms.base_llm import BaseLLM

import main as cli_main
from config import (
    DEFAULT_DB_PATH,
    DEFAULT_MCP_SERVER_SCRIPT,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DatabaseUnavailableError,
    OllamaUnavailableError,
    check_database_availability,
    check_ollama_status,
)
from crew_workflow import (
    create_movielens_mcp_crew,
    run_movielens_mcp_query,
)
from mcp_client import (
    MCPToolMetadata,
    MCPUnavailableError,
    MovieLensMCPClient,
    MovieLensMCPTool,
    normalize_schema_for_local_llm,
)

EXPECTED_MCP_TOOLS = {
    "search_movies",
    "get_movie_count",
    "get_rating_count",
    "get_average_rating",
    "get_rating_distribution",
    "get_genre_count",
}


def _read_live_movie_count(db_path: Path) -> int:
    """Compute exact ground-truth movie count directly from SQLite in read-only mode."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        return int(conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0])
    finally:
        conn.close()


@pytest.fixture
def temp_dir() -> Path:
    """Create a clean temporary directory without relying on Windows pytest symlink cleanup."""
    with tempfile.TemporaryDirectory(prefix="crewai_mcp_test_") as tmp:
        yield Path(tmp)


@pytest.fixture
def sample_db_path(temp_dir: Path) -> Path:
    """Create a small temporary MovieLens-compatible SQLite database for isolated tests."""
    db_file = temp_dir / "sample_movielens.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.execute(
            "CREATE TABLE movies (movie_id INTEGER PRIMARY KEY, title TEXT NOT NULL, genres TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE ratings (user_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, rating REAL NOT NULL, timestamp INTEGER)"
        )
        conn.executemany(
            "INSERT INTO movies (movie_id, title, genres) VALUES (?, ?, ?)",
            [
                (1, "Toy Story (1995)", "Adventure|Animation|Children|Comedy|Fantasy"),
                (2, "Forrest Gump (1994)", "Comedy|Drama|Romance|War"),
                (3, "Batman (1989)", "Action|Crime|Thriller"),
                (4, "The Dark Knight (2008)", "Action|Crime|Drama|IMAX"),
                (5, "Inception (2010)", "Action|Crime|Drama|Mystery|Sci-Fi|Thriller"),
            ],
        )
        conn.executemany(
            "INSERT INTO ratings (user_id, movie_id, rating, timestamp) VALUES (?, ?, ?, ?)",
            [
                (1, 1, 4.5, 1000),
                (2, 1, 5.0, 1001),
                (1, 2, 4.0, 1002),
                (2, 2, 4.5, 1003),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return db_file


class _DeterministicSequentialMCPTestLLM(BaseLLM):
    """Deterministic CrewAI BaseLLM that drives CrewAI's real tool loop across both agents."""

    def __init__(self) -> None:
        super().__init__(model="test-local-sequential-llm", temperature=0.0)
        self.execution_order: list[str] = []

    def supports_function_calling(self) -> bool:
        return False

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        role = getattr(from_agent, "role", "")
        if not self.execution_order or self.execution_order[-1] != role:
            self.execution_order.append(role)

        joined_messages = (
            messages
            if isinstance(messages, str)
            else "\n".join(str(m.get("content", "")) for m in messages)
        )

        if role == "MovieLens Data Lens Agent":
            match = re.search(r'"total_movies"\s*:\s*(\d+)', joined_messages)
            if match is None:
                return (
                    "Thought: I need to call the get_movie_count MCP tool to get the exact movie count.\n"
                    "Action: get_movie_count\n"
                    "Action Input: {}"
                )
            count = int(match.group(1))
            return (
                "Thought: I received the exact database result from the MCP server.\n"
                f'Final Answer: MCP Tool Used: get_movie_count\nMCP Result: {{"status": "ok", "total_movies": {count}}}'
            )

        # Agent 2 (Result Verification Agent) reads Agent 1's output from CrewAI task context.
        match = re.search(r'"total_movies"\s*:\s*(\d+)', joined_messages)
        assert match is not None, f"Agent 2 did not receive Agent 1 MCP output: {joined_messages}"
        count = int(match.group(1))
        return (
            "Thought: The MCP tool output directly answers the user's question with no invented values.\n"
            f"Final Answer: The MovieLens database contains {count:,} movies."
        )


# ---------------------------------------------------------------------------
# 1. SQLite database availability
# ---------------------------------------------------------------------------


def test_sqlite_database_availability_sample_and_shared(sample_db_path: Path, temp_dir: Path):
    sample_status = check_database_availability(sample_db_path)
    assert sample_status.available is True
    assert sample_status.read_only is True
    assert "movies" in sample_status.tables
    assert "ratings" in sample_status.tables

    missing_status = check_database_availability(temp_dir / "does_not_exist.db")
    assert missing_status.available is False
    assert missing_status.error is not None
    assert "not found" in missing_status.error.lower()

    shared_status = check_database_availability(DEFAULT_DB_PATH)
    assert shared_status.available is True, shared_status.error
    assert "movies" in shared_status.tables
    assert "ratings" in shared_status.tables


# ---------------------------------------------------------------------------
# 2 & 3. FastMCP server connectivity & MCP tool discovery
# ---------------------------------------------------------------------------


def test_fastmcp_server_connectivity_and_tool_discovery(sample_db_path: Path):
    client = MovieLensMCPClient(
        server_script=DEFAULT_MCP_SERVER_SCRIPT,
        db_path=sample_db_path,
    )
    discovered = client.discover_tools()
    discovered_names = {tool.name for tool in discovered}

    assert discovered_names == EXPECTED_MCP_TOOLS
    for meta in discovered:
        assert meta.description, f"Tool '{meta.name}' is missing a description."
        assert isinstance(meta.input_schema, dict)

    # Verify schema normalization flattens nullable anyOf unions (e.g., get_rating_distribution).
    dist_meta = next(t for t in discovered if t.name == "get_rating_distribution")
    flat_schema = normalize_schema_for_local_llm(dist_meta.input_schema)
    assert "anyOf" not in json.dumps(flat_schema)
    assert flat_schema["properties"]["movie_title"]["type"] == "string"


# ---------------------------------------------------------------------------
# 4. Actual MCP movie-count tool execution (fixture DB + real shared DB)
# ---------------------------------------------------------------------------


def test_actual_mcp_movie_count_tool_execution_sample_db(sample_db_path: Path):
    client = MovieLensMCPClient(
        server_script=DEFAULT_MCP_SERVER_SCRIPT,
        db_path=sample_db_path,
    )
    execution = client.call_tool("get_movie_count", {})
    assert execution.tool_name == "get_movie_count"
    assert execution.is_error is False
    assert execution.parsed_output == {"status": "ok", "total_movies": 5}
    assert len(client.execution_log) == 1


def test_actual_mcp_movie_count_tool_execution_shared_db():
    expected_count = _read_live_movie_count(DEFAULT_DB_PATH)

    client = MovieLensMCPClient(
        server_script=DEFAULT_MCP_SERVER_SCRIPT,
        db_path=DEFAULT_DB_PATH,
    )
    execution = client.call_tool("get_movie_count", {})
    assert execution.tool_name == "get_movie_count"
    assert execution.is_error is False
    assert isinstance(execution.parsed_output, dict)
    assert execution.parsed_output["status"] == "ok"
    assert execution.parsed_output["total_movies"] == expected_count


# ---------------------------------------------------------------------------
# 5. CrewAI agent and task creation
# ---------------------------------------------------------------------------


def test_crewai_agent_and_task_creation(sample_db_path: Path):
    client = MovieLensMCPClient(
        server_script=DEFAULT_MCP_SERVER_SCRIPT,
        db_path=sample_db_path,
    )
    crewai_tools, tools_meta = client.create_crewai_tools()

    assert len(crewai_tools) == len(EXPECTED_MCP_TOOLS)
    assert all(isinstance(tool, MovieLensMCPTool) for tool in crewai_tools)

    crew, data_task, verification_task = create_movielens_mcp_crew(
        user_query="How many movies are in the database?",
        mcp_tools=crewai_tools,
        tools_meta=tools_meta,
        llm=_DeterministicSequentialMCPTestLLM(),
    )

    assert crew.process == Process.sequential
    assert len(crew.agents) == 2
    assert len(crew.tasks) == 2

    agent_1, agent_2 = crew.agents
    assert agent_1.role == "MovieLens Data Lens Agent"
    assert agent_2.role == "Result Verification Agent"
    assert {tool.name for tool in agent_1.tools} == EXPECTED_MCP_TOOLS
    assert data_task.agent is agent_1
    assert verification_task.agent is agent_2
    assert verification_task.context == [data_task]


# ---------------------------------------------------------------------------
# 6 & 7. Sequential execution + correct final answer using real database result
# ---------------------------------------------------------------------------


def test_sequential_execution_with_real_shared_db_via_mcp():
    expected_count = _read_live_movie_count(DEFAULT_DB_PATH)
    stub_llm = _DeterministicSequentialMCPTestLLM()

    result = run_movielens_mcp_query(
        user_query="How many movies are in the database?",
        db_path=DEFAULT_DB_PATH,
        mcp_server_script=DEFAULT_MCP_SERVER_SCRIPT,
        skip_preflight=True,
        llm=stub_llm,
    )

    assert stub_llm.execution_order == [
        "MovieLens Data Lens Agent",
        "Result Verification Agent",
    ]
    assert set(result.discovered_tools) == EXPECTED_MCP_TOOLS
    assert len(result.mcp_executions) == 1
    assert result.mcp_executions[0].tool_name == "get_movie_count"
    assert result.mcp_executions[0].is_error is False
    assert result.mcp_executions[0].parsed_output["total_movies"] == expected_count
    assert str(expected_count) in result.data_lens_output
    assert result.final_answer == f"The MovieLens database contains {expected_count:,} movies."


# ---------------------------------------------------------------------------
# 8. Failure handling when MCP, Ollama, or SQLite DB is unavailable
# ---------------------------------------------------------------------------


def test_failure_handling_when_mcp_server_is_missing(temp_dir: Path, sample_db_path: Path):
    missing_script = temp_dir / "nonexistent_mcp_server.py"
    with pytest.raises(MCPUnavailableError):
        MovieLensMCPClient(server_script=missing_script, db_path=sample_db_path)

    with patch("main.check_ollama_status") as mock_ollama:
        mock_ollama.return_value = type(
            "FakeOllama", (), {"running": True, "model_available": True, "error": None, "installed_models": []}
        )()
        exit_code = cli_main.main(
            [
                "--db",
                str(sample_db_path),
                "--mcp-server",
                str(missing_script),
                "--query",
                "How many movies are in the database?",
            ]
        )
    assert exit_code == 1


def test_failure_handling_when_mcp_server_crashes(temp_dir: Path, sample_db_path: Path):
    broken_server = temp_dir / "broken_mcp_server.py"
    broken_server.write_text("import sys; sys.exit(1)\n", encoding="utf-8")

    client = MovieLensMCPClient(
        server_script=broken_server,
        db_path=sample_db_path,
        connect_timeout=5,
        discovery_timeout=5,
    )
    with pytest.raises(MCPUnavailableError):
        client.discover_tools()


def test_failure_handling_when_ollama_is_unavailable(sample_db_path: Path):
    with patch("config.requests.Session.get", side_effect=requests.ConnectionError("Connection refused")):
        status = check_ollama_status(
            base_url="http://localhost:11434",
            model=DEFAULT_OLLAMA_MODEL,
        )
        assert status.running is False
        assert status.model_available is False
        assert status.error is not None
        assert "ollama serve" in status.error.lower()

        with pytest.raises(OllamaUnavailableError):
            run_movielens_mcp_query(
                user_query="How many movies are in the database?",
                db_path=sample_db_path,
                mcp_server_script=DEFAULT_MCP_SERVER_SCRIPT,
            )

        exit_code = cli_main.main(
            [
                "--db",
                str(sample_db_path),
                "--mcp-server",
                str(DEFAULT_MCP_SERVER_SCRIPT),
                "--query",
                "How many movies are in the database?",
            ]
        )
        assert exit_code == 1


def test_failure_handling_when_ollama_model_is_missing(sample_db_path: Path):
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"models": [{"name": "other-model:latest"}]}

    with patch("config.requests.Session.get", return_value=_FakeResp()):
        status = check_ollama_status(
            base_url="http://localhost:11434",
            model=DEFAULT_OLLAMA_MODEL,
        )
        assert status.running is True
        assert status.model_available is False
        assert "ollama pull" in (status.error or "").lower()

        with pytest.raises(OllamaUnavailableError):
            run_movielens_mcp_query(
                user_query="How many movies are in the database?",
                db_path=sample_db_path,
                mcp_server_script=DEFAULT_MCP_SERVER_SCRIPT,
            )


def test_failure_handling_when_database_is_missing(temp_dir: Path):
    with pytest.raises(DatabaseUnavailableError):
        run_movielens_mcp_query(
            user_query="How many movies are in the database?",
            db_path=temp_dir / "missing.db",
            mcp_server_script=DEFAULT_MCP_SERVER_SCRIPT,
        )


# ---------------------------------------------------------------------------
# Live End-to-End Test with Ollama (qwen2.5:1.5b) + FastMCP + Shared MovieLens DB
# ---------------------------------------------------------------------------


def test_live_ollama_end_to_end_movie_count():
    ollama_status = check_ollama_status(
        base_url=DEFAULT_OLLAMA_BASE_URL,
        model=DEFAULT_OLLAMA_MODEL,
    )
    if not ollama_status.running or not ollama_status.model_available:
        pytest.skip(ollama_status.error or "Local Ollama with qwen2.5:1.5b is unavailable.")

    expected_count = _read_live_movie_count(DEFAULT_DB_PATH)

    result = run_movielens_mcp_query(
        user_query="How many movies are in the database?",
        db_path=DEFAULT_DB_PATH,
        mcp_server_script=DEFAULT_MCP_SERVER_SCRIPT,
        model=DEFAULT_OLLAMA_MODEL,
        base_url=DEFAULT_OLLAMA_BASE_URL,
    )

    assert len(result.mcp_executions) >= 1, "Expected Agent 1 to invoke an MCP tool."
    movie_count_calls = [
        call for call in result.mcp_executions if call.tool_name == "get_movie_count"
    ]
    assert movie_count_calls, f"Expected get_movie_count MCP call, got: {result.mcp_executions}"
    assert movie_count_calls[0].is_error is False
    assert movie_count_calls[0].parsed_output["total_movies"] == expected_count

    assert result.data_lens_output
    assert result.verification_output
    assert f"{expected_count:,}" in result.final_answer or str(expected_count) in result.final_answer
