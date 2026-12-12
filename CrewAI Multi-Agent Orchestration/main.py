"""Terminal interface for the CrewAI Multi-Agent Orchestration system."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import (
    DEFAULT_DB_PATH,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    check_ollama_status,
)
from crew_workflow import WorkflowResult, run_movielens_query
from database import DatabaseUnavailableError, MovieLensDatabase

EXIT_COMMANDS = {"exit", "quit", "q"}


def print_banner(db_info: dict, model: str, base_url: str) -> None:
    """Display startup configuration and connection verification summary."""
    print("=" * 72)
    print("CrewAI Multi-Agent Orchestration — MovieLens 25M Query System")
    print("=" * 72)
    print(f"Database  : {db_info['db_path']} (read-only: {db_info['read_only']})")
    print(f"Tables    : {', '.join(db_info['tables'])}")
    print(f"LLM       : Ollama ({model}) @ {base_url}")
    print("Workflow  : MovieLens Data Lens Agent -> Result Verification Agent")
    print("-" * 72)


def display_result(result: WorkflowResult) -> None:
    """Print each agent's sequential task output and the verified final answer."""
    print("\n" + "=" * 72)
    print("AGENT 1 — MovieLens Data Lens Agent (Task Output)")
    print("-" * 72)
    print(result.data_lens_output or "(No output returned)")

    print("\n" + "=" * 72)
    print("AGENT 2 — Result Verification Agent (Verified Final Answer)")
    print("-" * 72)
    print(result.final_answer or result.verification_output or "(No output returned)")
    print("=" * 72 + "\n")


def run_preflight_checks(
    db_path: Path, model: str, base_url: str
) -> tuple[bool, dict | None]:
    """Verify SQLite database connectivity and local Ollama + Qwen2.5 availability."""
    db = MovieLensDatabase(db_path)
    try:
        db_info = db.verify_connection()
    except DatabaseUnavailableError as exc:
        print(f"[Database Error]\n{exc}\n", file=sys.stderr)
        return False, None

    ollama_status = check_ollama_status(base_url=base_url, model=model)
    if not ollama_status.running:
        print(f"[Ollama Error]\n{ollama_status.error}\n", file=sys.stderr)
        return False, None
    if not ollama_status.model_available:
        print(f"[Ollama Model Missing]\n{ollama_status.error}\n", file=sys.stderr)
        if ollama_status.installed_models:
            print(
                f"Currently installed Ollama models: {', '.join(ollama_status.installed_models)}\n",
                file=sys.stderr,
            )
        return False, None

    return True, db_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CrewAI sequential multi-agent system querying the shared MovieLens 25M "
            "SQLite database with local Ollama Qwen2.5."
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
        help=f"Path to movielens.db (default: {DEFAULT_DB_PATH}).",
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
        help="Show detailed CrewAI agent reasoning and tool execution logs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ok, db_info = run_preflight_checks(args.db, args.model, args.ollama_url)
    if not ok or db_info is None:
        return 1

    print_banner(db_info, args.model, args.ollama_url)

    if args.query:
        print(f"User Query: {args.query}\nRunning sequential CrewAI workflow...")
        try:
            result = run_movielens_query(
                user_query=args.query,
                db_path=args.db,
                model=args.model,
                base_url=args.ollama_url,
                verbose=args.verbose,
                skip_preflight=True,
            )
            display_result(result)
            return 0
        except Exception as exc:
            print(f"[Execution Error] {exc}", file=sys.stderr)
            return 1

    print("Enter a MovieLens database query (e.g., 'How many movies are in the database?').")
    print("Type 'exit', 'quit', or 'q' to leave.\n")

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

        print("\nRunning sequential CrewAI workflow...")
        try:
            result = run_movielens_query(
                user_query=user_input,
                db_path=args.db,
                model=args.model,
                base_url=args.ollama_url,
                verbose=args.verbose,
                skip_preflight=True,
            )
            display_result(result)
        except KeyboardInterrupt:
            print("\nQuery interrupted. You can ask another question or type 'exit'.\n")
        except Exception as exc:
            print(f"\n[Execution Error] {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
