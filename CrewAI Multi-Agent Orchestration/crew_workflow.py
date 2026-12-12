"""CrewAI sequential multi-agent workflow for MovieLens SQLite queries."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

# Keep execution 100% local and disable external telemetry/tracing.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Crew, LLM, Process, Task

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

from config import (
    DEFAULT_DB_PATH,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    check_ollama_status,
)
from database import MovieLensDatabase
from tools import create_movielens_tools


@dataclass(frozen=True)
class WorkflowResult:
    """Structured result returned by the sequential CrewAI workflow."""

    user_query: str
    data_lens_output: str
    verification_output: str
    final_answer: str
    model: str
    db_path: str


def build_local_ollama_llm(
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    temperature: float = 0.0,
) -> LLM:
    """Create a CrewAI LLM configured strictly for local Ollama."""
    model_name = model if model.startswith("ollama/") else f"ollama/{model}"
    return LLM(
        model=model_name,
        base_url=base_url.rstrip("/"),
        temperature=temperature,
        context_window_size=32768,
    )


def create_movielens_crew(
    user_query: str,
    db: MovieLensDatabase,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    verbose: bool = False,
) -> tuple[Crew, Task, Task]:
    """Construct the two-agent sequential CrewAI pipeline for a user query."""
    llm = build_local_ollama_llm(model=model, base_url=base_url, temperature=0.0)
    tools = create_movielens_tools(db)

    data_lens_agent = Agent(
        role="MovieLens Data Lens Agent",
        goal=(
            "Analyze the user's movie database question, execute the appropriate "
            "read-only SQLite database tool, and report the exact database result."
        ),
        backstory=(
            "You are a senior movie database analyst specializing in the MovieLens 25M "
            "SQLite database. You never guess, estimate, or invent database figures. "
            "For every question, you call one of your read-only SQLite tools first and "
            "report the exact tool/SQL query executed along with the exact returned value."
        ),
        tools=tools,
        llm=llm,
        allow_delegation=False,
        max_iter=5,
        verbose=verbose,
    )

    verification_agent = Agent(
        role="Result Verification Agent",
        goal=(
            "Independently verify that the MovieLens Data Lens Agent's result is "
            "supported by the actual SQLite database and directly answers the user's "
            "original question with a concise, accurate final answer."
        ),
        backstory=(
            "You are a meticulous database result reviewer. You verify every claim "
            "returned by the MovieLens Data Lens Agent against the live MovieLens "
            "SQLite database using read-only SQLite tools. If a figure is unsupported "
            "or inaccurate, you correct it using the real database result."
        ),
        tools=tools,
        llm=llm,
        allow_delegation=False,
        max_iter=5,
        verbose=verbose,
    )

    data_analysis_task = Task(
        description=(
            f"Answer the following user question using ONLY the MovieLens SQLite database:\n"
            f'User Query: "{user_query}"\n\n'
            f"Instructions:\n"
            f"1. Identify which read-only SQLite tool best answers the question "
            f"(use count_movies for total movie count, count_movies_by_genre for genre counts, "
            f"search_movies for movie lookups, get_database_schema for schema questions, "
            f"or execute_readonly_sql for custom SELECT queries).\n"
            f"2. Call the tool to retrieve the real result from SQLite.\n"
            f"3. Return a factual summary stating:\n"
            f"   - Tool / SQL query executed\n"
            f"   - Exact raw result retrieved from SQLite\n"
            f"   - Direct answer to the user's question"
        ),
        expected_output=(
            "A factual database report containing the read-only tool/SQL query used, "
            "the exact value retrieved from the MovieLens SQLite database, and a direct "
            "answer to the user query."
        ),
        agent=data_lens_agent,
    )

    verification_task = Task(
        description=(
            f"Verify the MovieLens Data Lens Agent's result for this user query:\n"
            f'Original User Query: "{user_query}"\n\n'
            f"Instructions:\n"
            f"1. You MUST call the matching read-only SQLite tool yourself to independently "
            f"re-query the MovieLens SQLite database before replying.\n"
            f"2. Compare your live SQLite tool output with the MovieLens Data Lens Agent's "
            f"output in your context.\n"
            f"3. Confirm that the verified result accurately answers the user's question "
            f"without any unsupported or fabricated numbers.\n"
            f"4. Produce a concise, accurate final answer stating the verified database result."
        ),
        expected_output=(
            "A concise, accurate final answer verified directly against the MovieLens SQLite "
            "database, confirming that it answers the user's original query."
        ),
        agent=verification_agent,
        context=[data_analysis_task],
    )

    crew = Crew(
        agents=[data_lens_agent, verification_agent],
        tasks=[data_analysis_task, verification_task],
        process=Process.sequential,
        verbose=verbose,
    )
    return crew, data_analysis_task, verification_task


def run_movielens_query(
    user_query: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    verbose: bool = False,
    skip_preflight: bool = False,
) -> WorkflowResult:
    """Run the complete sequential CrewAI workflow for a MovieLens database query."""
    cleaned_query = user_query.strip()
    if not cleaned_query:
        raise ValueError("User query cannot be empty.")

    db = MovieLensDatabase(db_path)
    db.verify_connection()

    if not skip_preflight:
        ollama_status = check_ollama_status(base_url=base_url, model=model)
        if not ollama_status.running or not ollama_status.model_available:
            raise RuntimeError(ollama_status.error or "Ollama preflight check failed.")

    crew, data_task, verification_task = create_movielens_crew(
        user_query=cleaned_query,
        db=db,
        model=model,
        base_url=base_url,
        verbose=verbose,
    )

    crew_output = crew.kickoff()

    data_lens_raw = (
        data_task.output.raw.strip()
        if data_task.output and getattr(data_task.output, "raw", None)
        else ""
    )
    verification_raw = (
        verification_task.output.raw.strip()
        if verification_task.output and getattr(verification_task.output, "raw", None)
        else ""
    )
    final_raw = (
        crew_output.raw.strip()
        if getattr(crew_output, "raw", None)
        else str(crew_output).strip()
    )

    return WorkflowResult(
        user_query=cleaned_query,
        data_lens_output=data_lens_raw,
        verification_output=verification_raw or final_raw,
        final_answer=final_raw,
        model=model,
        db_path=str(db.db_path),
    )
