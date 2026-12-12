"""Terminal interface for the AI Agent Development Using LangChain project.

Connects a LangChain AI agent powered by local Ollama (qwen2.5:1.5b) to the
shared read-only MovieLens 25M SQLite database.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from agent import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    MovieLensAgent,
    check_ollama_status,
)
from setup_database import get_default_db_path, is_valid_database

EXIT_COMMANDS = {"exit", "quit", "q", ":q"}

EXAMPLE_QUESTIONS = [
    "How many movies and ratings are in the database?",
    "Search for movies with 'Inception' in the title.",
    "What is the average rating and rating breakdown for Toy Story (1995)?",
    "Show the overall rating distribution across all ratings.",
    "What are the top 5 highest-rated Sci-Fi movies with at least 5000 ratings?",
    "Which 5 movies have the most ratings?",
]


def print_help() -> None:
    print("\nExample questions you can ask:")
    for q in EXAMPLE_QUESTIONS:
        print(f"  - {q}")
    print("\nSession commands:")
    print("  help   Show example questions and commands")
    print("  clear  Reset conversation history")
    print("  exit   Exit the application (also: quit, q, Ctrl+C)\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Agent Development Using LangChain (MovieLens 25M + Ollama Qwen2.5)"
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Path to the MovieLens SQLite database (default: <Project Codebase>/shared_data/movielens.db).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        help=f"Local Ollama model name (default: {DEFAULT_OLLAMA_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_BASE_URL}).",
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Ask a single question and exit (omit for interactive terminal session).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print intermediate LangChain tool calls and database observations.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db_path = (args.db_path or get_default_db_path()).resolve()

    if not is_valid_database(db_path):
        print(
            f"Error: Valid MovieLens SQLite database not found at:\n  {db_path}\n\n"
            "Run the database setup script first:\n"
            "  python setup_database.py",
            file=sys.stderr,
        )
        return 1

    status = check_ollama_status(model=args.model, base_url=args.base_url)
    if not status.ready:
        print(f"Error: {status.remediation_instructions()}", file=sys.stderr)
        return 1

    try:
        agent = MovieLensAgent(
            db_path=db_path,
            model=args.model,
            base_url=args.base_url,
            verbose=args.verbose,
        )
    except Exception as exc:
        print(f"Error initializing LangChain agent: {exc}", file=sys.stderr)
        return 1

    if args.question is not None:
        response = agent.ask(args.question)
        print(response.answer)
        if args.verbose and response.tools_used:
            print(f"\n[Tools used: {', '.join(response.tools_used)}]")
        return 0 if response.error is None else 1

    print("AI Agent Development Using LangChain - MovieLens 25M Analyst")
    print(f"Model   : {args.model} (Ollama @ {args.base_url})")
    print(f"Database: {db_path} (read-only)")
    print("Type 'help' for examples, 'clear' to reset history, or 'exit' to quit.")

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting MovieLens LangChain AI Agent. Goodbye!")
            return 0

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in EXIT_COMMANDS:
            print("Exiting MovieLens LangChain AI Agent. Goodbye!")
            return 0

        if lowered == "help":
            print_help()
            continue

        if lowered == "clear":
            agent.reset_history()
            print("Conversation history cleared.")
            continue

        print("Thinking (querying MovieLens database)...", flush=True)
        response = agent.ask(user_input)
        print(f"\nAgent> {response.answer}")
        if response.tools_used:
            print(f"  [SQL tools used: {', '.join(response.tools_used)}]")


if __name__ == "__main__":
    raise SystemExit(main())
