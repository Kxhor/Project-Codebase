"""Terminal interface for CrewAI Multi-Agent Orchestration with MCP Server Integration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import (
    DEFAULT_DB_PATH,
    DEFAULT_MCP_SERVER_SCRIPT,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DatabaseStatus,
    check_database_availability,
    check_ollama_status,
)
from crew_workflow import WorkflowResult, run_movielens_mcp_query
from mcp_client import MCPToolMetadata, MCPUnavailableError, MovieLensMCPClient

EXIT_COMMANDS = {"exit", "quit", "q"}


def print_banner(
    db_status: DatabaseStatus,
    mcp_server_script: Path,
    discovered_tools: list[MCPToolMetadata],
    model: str,
    base_url: str,
) -> None:
    """Display startup configuration, discovered MCP tools, and workflow summary."""
    tool_names = ", ".join(tool.name for tool in discovered_tools)
    print("=" * 76)
    print("CrewAI Multi-Agent Orchestration with MCP Server Integration")
    print("=" * 76)
    print(f"Database    : {db_status.db_path} (read-only: {db_status.read_only})")
    print(f"Tables      : {', '.join(db_status.tables)}")
    print(f"MCP Server  : {mcp_server_script} (transport: stdio)")
    print(f"MCP Tools   : {tool_names} ({len(discovered_tools)} discovered)")
    print(f"Local LLM   : Ollama ({model}) @ {base_url}")
    print("Workflow    : MovieLens Data Lens Agent -> Result Verification Agent")
    print("Process     : CrewAI Process.sequential")
    print("-" * 76)


def display_result(result: WorkflowResult) -> None:
    """Display the MCP tool trace, both agent outputs, and the verified final answer."""
    print("\n" + "=" * 76)
    print("MCP TOOL EXECUTION TRACE (FastMCP stdio)")
    print("-" * 76)
    if result.mcp_executions:
        for idx, execution in enumerate(result.mcp_executions, start=1):
            args_str = json.dumps(execution.arguments)
            status_label = "ERROR" if execution.is_error else "OK"
            print(
                f"{idx}. Tool      : {execution.tool_name}({args_str}) "
                f"[{status_label}, {execution.duration_ms:.1f} ms]"
            )
            print(f"   Result    : {execution.raw_output}")
    else:
        print("(No MCP tool invocation was recorded)")

    if result.warnings:
        for warning in result.warnings:
            print(f"   {warning}")

    print("\n" + "=" * 76)
    print("AGENT 1 — MovieLens Data Lens Agent (Task Output)")
    print("-" * 76)
    print(result.data_lens_output or "(No output returned)")

    print("\n" + "=" * 76)
    print("AGENT 2 — Result Verification Agent (Verified Final Answer)")
    print("-" * 76)
    print(result.final_answer or result.verification_output or "(No output returned)")
    print("=" * 76 + "\n")


def run_preflight_checks(
    db_path: Path,
    mcp_server_script: Path,
    model: str,
    base_url: str,
) -> tuple[bool, DatabaseStatus | None, list[MCPToolMetadata] | None]:
    """Verify SQLite DB availability, Ollama readiness, and FastMCP stdio connectivity."""
    db_status = check_database_availability(db_path)
    if not db_status.available:
        print(f"[Database Error]\n{db_status.error}\n", file=sys.stderr)
        return False, None, None

    ollama_status = check_ollama_status(base_url=base_url, model=model)
    if not ollama_status.running:
        print(f"[Ollama Error]\n{ollama_status.error}\n", file=sys.stderr)
        return False, None, None
    if not ollama_status.model_available:
        print(f"[Ollama Model Missing]\n{ollama_status.error}\n", file=sys.stderr)
        if ollama_status.installed_models:
            print(
                f"Currently installed Ollama models: {', '.join(ollama_status.installed_models)}\n",
                file=sys.stderr,
            )
        return False, None, None

    try:
        mcp_client = MovieLensMCPClient(
            server_script=mcp_server_script,
            db_path=db_status.db_path,
        )
        discovered_tools = mcp_client.discover_tools()
        if not discovered_tools:
            print(
                "[MCP Server Error]\nConnected to FastMCP server, but no tools were discovered.\n",
                file=sys.stderr,
            )
            return False, None, None
    except MCPUnavailableError as exc:
        print(f"[MCP Server Error]\n{exc}\n", file=sys.stderr)
        return False, None, None

    return True, db_status, discovered_tools


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CrewAI sequential multi-agent orchestration integrated with the "
            "MovieLens 25M FastMCP stdio server and local Ollama Qwen2.5."
        )
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help='Run a single query and exit (e.g., --query "How many movies are in the database?").',
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to shared movielens.db (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--mcp-server",
        type=Path,
        default=DEFAULT_MCP_SERVER_SCRIPT,
        help=f"Path to FastMCP server script (default: {DEFAULT_MCP_SERVER_SCRIPT}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Local Ollama model name (default: {DEFAULT_OLLAMA_MODEL}).",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_BASE_URL,
        help=f"Local Ollama base URL (default: {DEFAULT_OLLAMA_BASE_URL}).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed CrewAI agent reasoning and tool logs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ok, db_status, discovered_tools = run_preflight_checks(
        db_path=args.db,
        mcp_server_script=args.mcp_server,
        model=args.model,
        base_url=args.ollama_url,
    )
    if not ok or db_status is None or discovered_tools is None:
        return 1

    resolved_server = args.mcp_server.expanduser().resolve()
    print_banner(
        db_status=db_status,
        mcp_server_script=resolved_server,
        discovered_tools=discovered_tools,
        model=args.model,
        base_url=args.ollama_url,
    )

    if args.query:
        print(f"User Query: {args.query}\nRunning sequential CrewAI + MCP workflow...")
        try:
            result = run_movielens_mcp_query(
                user_query=args.query,
                db_path=db_status.db_path,
                mcp_server_script=resolved_server,
                model=args.model,
                base_url=args.ollama_url,
                verbose=args.verbose,
                skip_preflight=True,
                discovered_tools=discovered_tools,
            )
            display_result(result)
            return 0
        except Exception as exc:
            print(f"[Execution Error] {exc}", file=sys.stderr)
            return 1

    print(
        "Enter a MovieLens query (e.g., 'How many movies are in the database?')."
    )
    print("Type 'exit', 'quit', or 'q' to end the session cleanly.\n")

    while True:
        try:
            user_input = input("Query> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting cleanly. Goodbye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in EXIT_COMMANDS:
            print("Exiting cleanly. Goodbye!")
            return 0

        print("\nRunning sequential CrewAI + MCP workflow...")
        try:
            result = run_movielens_mcp_query(
                user_query=user_input,
                db_path=db_status.db_path,
                mcp_server_script=resolved_server,
                model=args.model,
                base_url=args.ollama_url,
                verbose=args.verbose,
                skip_preflight=True,
                discovered_tools=discovered_tools,
            )
            display_result(result)
        except KeyboardInterrupt:
            print(
                "\nQuery interrupted. You can enter another query or type 'exit'.\n"
            )
        except Exception as exc:
            print(f"\n[Execution Error] {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
