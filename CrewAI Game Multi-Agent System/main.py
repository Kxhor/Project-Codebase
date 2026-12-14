"""Interactive terminal interface for the CrewAI Game Multi-Agent System."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from config import (
    DATASET_NAME,
    DB_PATH,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    PRIMARY_DEMO_QUERY,
)
from crew_workflow import (
    GameMultiAgentWorkflow,
    OllamaUnavailableError,
    WorkflowResult,
    format_records_summary,
)


def _banner(title: str, char: str = "=", width: int = 80) -> str:
    line = char * width
    return f"\n{line}\n{title}\n{line}"


def display_workflow_result(result: WorkflowResult) -> None:
    """Print the full traceable output of the MCP tool and all three CrewAI agents."""
    print(_banner("1. ORIGINAL USER QUERY"))
    print(f"Query : {result.user_query}")
    print(f"Model : {result.model_used}")
    print(f"Time  : {result.elapsed_seconds:.2f}s")

    print(_banner("2. MCP TOOL EXECUTION & SQLITE MATCHING RECORDS"))
    if result.mcp_calls:
        for idx, call in enumerate(result.mcp_calls, start=1):
            print(
                f"Call #{idx}: tool='{call['tool']}' "
                f"args={call['arguments']} ({call['elapsed_ms']} ms)"
            )
    else:
        print("WARNING: No MCP tool call was recorded by Agent 1.")
    print("")
    print(format_records_summary(result.mcp_result))

    print(_banner("3. AGENT 1 — GAME DATA AGENT OUTPUT"))
    print(result.data_agent_output or "<empty>")

    print(_banner("4. AGENT 2 — GAME ANSWER AGENT OUTPUT"))
    print(result.answer_agent_output or "<empty>")

    print(_banner("5. AGENT 3 — GAME REVIEWER AGENT OUTPUT"))
    print(result.reviewer_agent_output or "<empty>")

    print(_banner("6. FINAL VERIFIED ANSWER"))
    print(result.final_answer or "<empty>")
    print("=" * 80)


def print_startup_header(preflight: dict) -> None:
    """Display startup environment diagnostics."""
    db_info = preflight["database"]
    mcp_info = preflight["mcp_server"]
    ollama_info = preflight["ollama"]
    tools_str = ", ".join(t["name"] for t in mcp_info.get("tools", []))

    print(_banner("CrewAI Multi-Agent Orchestration with MCP Server Integration (3 Agents)"))
    print(f"Dataset        : {DATASET_NAME}")
    print(
        f"SQLite Database: {db_info['database_path']} "
        f"({db_info['total_games']:,} genuine game records)"
    )
    print(f"FastMCP Server : {mcp_info['server_script']} (tools: {tools_str})")
    print(
        f"Local Ollama   : {ollama_info['base_url']} | "
        f"Model: {ollama_info['model_name']}"
    )
    print(
        "Workflow       : User Query -> Game Data Agent -> MCP search_games -> "
        "SQLite -> Game Answer Agent -> Game Reviewer Agent -> Final Answer"
    )
    print("-" * 80)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CrewAI Multi-Agent Orchestration with MCP Server Integration "
            "Using 3 Agents (Game Database)."
        )
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help=(
            "Run a single game query and exit (e.g., --query \"Minecraft Story Mode\"). "
            "Omit to launch interactive terminal mode."
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help=f"Run the primary demonstration query ('{PRIMARY_DEMO_QUERY}') and exit.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help=f"Path to SQLite game database (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=OLLAMA_MODEL_NAME,
        help=f"Local Ollama model name (default: {OLLAMA_MODEL_NAME}).",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=OLLAMA_BASE_URL,
        help=f"Local Ollama base URL (default: {OLLAMA_BASE_URL}).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show verbose CrewAI agent reasoning logs during execution.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    # Ensure Unicode titles (e.g., em-dash in "Minecraft: Story Mode — Season Two") print cleanly on Windows.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args(argv)
    workflow = GameMultiAgentWorkflow(
        db_path=args.db_path,
        ollama_base_url=args.ollama_url,
        ollama_model=args.model,
        verbose=args.verbose,
    )

    try:
        preflight = workflow.run_preflight_checks()
    except OllamaUnavailableError as exc:
        print(f"\n[OLLAMA CHECK FAILED]\n{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[PREFLIGHT CHECK FAILED]\n{exc}", file=sys.stderr)
        return 1

    print_startup_header(preflight)

    single_query = PRIMARY_DEMO_QUERY if args.demo else args.query
    if single_query is not None:
        try:
            print(f"Running 3-agent CrewAI workflow for query: \"{single_query}\"...\n")
            result = workflow.run(single_query, check_environment=False)
            display_workflow_result(result)
            return 0
        except Exception as exc:
            print(f"\n[EXECUTION ERROR] {exc}", file=sys.stderr)
            return 1

    print(
        f"Enter a game-related query (for example: {PRIMARY_DEMO_QUERY}).\n"
        "Type 'exit' or 'quit' to close the application.\n"
    )
    while True:
        try:
            user_input = input("Game Query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting cleanly. Goodbye!")
            return 0

        if not user_input:
            print("Please enter a non-empty game query, or type 'exit' to quit.")
            continue

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Exiting cleanly. Goodbye!")
            return 0

        try:
            print(f"\nRunning 3-agent CrewAI workflow for query: \"{user_input}\"...\n")
            result = workflow.run(user_input, check_environment=False)
            display_workflow_result(result)
        except Exception as exc:
            print(f"\n[EXECUTION ERROR] {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
