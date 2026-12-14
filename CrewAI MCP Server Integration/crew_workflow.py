"""CrewAI sequential multi-agent workflow integrated with the MovieLens FastMCP server."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from config import (
    DEFAULT_DB_PATH,
    DEFAULT_MCP_SERVER_SCRIPT,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DatabaseUnavailableError,
    OllamaUnavailableError,
    check_database_availability,
    check_ollama_status,
    configure_local_environment,
)

# Must be configured before importing CrewAI so tracing/telemetry stay off and localhost bypasses proxies.
configure_local_environment()

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool

from mcp_client import (
    MCPToolExecution,
    MCPToolMetadata,
    MovieLensMCPClient,
)

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)


@dataclass(frozen=True)
class WorkflowResult:
    """Structured output returned by the sequential CrewAI + MCP workflow."""

    user_query: str
    discovered_tools: list[str]
    mcp_executions: list[MCPToolExecution]
    data_lens_output: str
    verification_output: str
    final_answer: str
    model: str
    db_path: str
    mcp_server_script: str
    warnings: list[str] = field(default_factory=list)


def build_local_ollama_llm(
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    temperature: float = 0.0,
) -> LLM:
    """Create a CrewAI LLM configured strictly for local Ollama without external API keys."""
    configure_local_environment()
    model_name = model if model.startswith("ollama/") else f"ollama/{model}"
    return LLM(
        model=model_name,
        base_url=base_url.rstrip("/"),
        temperature=temperature,
        context_window_size=32768,
    )


def format_discovered_tools_summary(tools_meta: list[MCPToolMetadata]) -> str:
    """Render discovered MCP tool names and parameter schemas for agent guidance."""
    lines: list[str] = []
    for meta in tools_meta:
        props = (meta.input_schema or {}).get("properties") or {}
        required = set((meta.input_schema or {}).get("required") or [])
        if not props:
            sig = "no arguments (pass {})"
        else:
            parts: list[str] = []
            for param_name, spec in props.items():
                param_type = spec.get("type", "any")
                if not spec.get("type") and "anyOf" in spec:
                    types = [
                        item.get("type", "any")
                        for item in spec["anyOf"]
                        if isinstance(item, dict)
                    ]
                    param_type = " | ".join(types)
                req_label = "required" if param_name in required else "optional"
                parts.append(f"{param_name}: {param_type} ({req_label})")
            sig = ", ".join(parts)
        first_line_desc = (meta.description or "").splitlines()[0].strip()
        lines.append(f"- {meta.name}({sig}): {first_line_desc}")
    return "\n".join(lines)


def create_movielens_mcp_crew(
    user_query: str,
    mcp_tools: list[BaseTool],
    tools_meta: list[MCPToolMetadata] | None = None,
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    llm: LLM | None = None,
    verbose: bool = False,
) -> tuple[Crew, Task, Task]:
    """Build the two-agent sequential CrewAI pipeline connected to discovered MCP tools."""
    resolved_llm = llm or build_local_ollama_llm(
        model=model,
        base_url=base_url,
        temperature=0.0,
    )

    tools_summary = (
        format_discovered_tools_summary(tools_meta)
        if tools_meta
        else "\n".join(f"- {tool.name}: {tool.description}" for tool in mcp_tools)
    )

    data_lens_agent = Agent(
        role="MovieLens Data Lens Agent",
        goal=(
            "Understand the user's MovieLens question, select and invoke the matching "
            "MCP database tool, and return the exact MCP tool name and structured JSON result."
        ),
        backstory=(
            "You are a senior movie database analyst working exclusively through a "
            "Model Context Protocol (MCP) server connected to the MovieLens 25M SQLite database. "
            "You NEVER guess, estimate, or invent database values. For every query, you MUST "
            "invoke the appropriate MCP tool and report the exact tool name and raw structured "
            "result returned by the MCP server."
        ),
        tools=mcp_tools,
        llm=resolved_llm,
        allow_delegation=False,
        max_iter=5,
        verbose=verbose,
    )

    verification_agent = Agent(
        role="Result Verification Agent",
        goal=(
            "Review the MovieLens Data Lens Agent's MCP tool result, verify that it directly "
            "answers the user's original question with zero invented database values, and "
            "return a concise, verified final answer."
        ),
        backstory=(
            "You are a strict data verification specialist. You audit the MCP tool response "
            "produced by the MovieLens Data Lens Agent against the user's original question. "
            "You never fabricate or alter database numbers, never extrapolate beyond the MCP "
            "payload, and always express the verified answer clearly and concisely."
        ),
        tools=[],
        llm=resolved_llm,
        allow_delegation=False,
        max_iter=3,
        verbose=verbose,
    )

    data_lens_task = Task(
        description=(
            f"Answer the following user question using ONLY the MovieLens MCP database tools:\n"
            f'User Query: "{user_query}"\n\n'
            f"Discovered MCP Tools:\n{tools_summary}\n\n"
            "Tool selection rules:\n"
            "- Total number of ALL movies in the entire database -> get_movie_count\n"
            "- Number of movies in a specific genre (e.g., Comedy, Action, Drama, Sci-Fi) -> get_genre_count(genre=...)\n"
            "- Total number of ratings -> get_rating_count\n"
            "- Search movies by title or keyword -> search_movies(query=..., limit=...)\n"
            "- Average rating of a specific movie -> get_average_rating(movie_title=...)\n"
            "- Rating distribution of a movie or the database -> get_rating_distribution(movie_title=...)\n\n"
            "Instructions:\n"
            "1. Call the matching MCP tool now to retrieve the real database result.\n"
            "2. Never guess or invent numbers. Use ONLY the actual JSON output returned by the MCP tool.\n"
            "3. State the MCP tool name used, the exact JSON result returned by MCP, and a one-sentence factual summary."
        ),
        expected_output=(
            "A factual database report containing the exact MCP tool name executed, "
            "the exact JSON result retrieved from the MCP server, and a one-sentence "
            "factual summary answering the user query."
        ),
        agent=data_lens_agent,
    )

    verification_task = Task(
        description=(
            f"Verify the MovieLens Data Lens Agent's MCP result for this user query:\n"
            f'Original User Query: "{user_query}"\n\n'
            "Instructions:\n"
            "1. Review the MCP tool name and structured MCP response provided in your context.\n"
            "2. Verify that the retrieved database value directly answers the original question "
            "and contains zero invented or altered numbers.\n"
            "3. Preserve every exact digit from the MCP result (format large integer counts with "
            "commas for readability).\n"
            "4. Return a single concise, accurate final answer sentence (for a total movie count "
            'question, respond in the form: "The MovieLens database contains <count> movies.").'
        ),
        expected_output=(
            "A single concise, accurate final answer sentence verified strictly against "
            "the MCP database result, with no invented database values."
        ),
        agent=verification_agent,
        context=[data_lens_task],
    )

    crew = Crew(
        agents=[data_lens_agent, verification_agent],
        tasks=[data_lens_task, verification_task],
        process=Process.sequential,
        verbose=verbose,
    )
    return crew, data_lens_task, verification_task


def run_movielens_mcp_query(
    user_query: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    mcp_server_script: Path | str = DEFAULT_MCP_SERVER_SCRIPT,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    verbose: bool = False,
    skip_preflight: bool = False,
    mcp_client: MovieLensMCPClient | None = None,
    discovered_tools: list[MCPToolMetadata] | None = None,
    llm: LLM | None = None,
) -> WorkflowResult:
    """Execute the full CrewAI + FastMCP sequential workflow for a natural-language query."""
    cleaned_query = user_query.strip()
    if not cleaned_query:
        raise ValueError("User query cannot be empty.")

    resolved_db = Path(db_path).expanduser().resolve()
    resolved_server = Path(mcp_server_script).expanduser().resolve()

    if not skip_preflight:
        db_status = check_database_availability(resolved_db)
        if not db_status.available:
            raise DatabaseUnavailableError(
                db_status.error or f"MovieLens database unavailable at {resolved_db}"
            )

        ollama_status = check_ollama_status(base_url=base_url, model=model)
        if not ollama_status.running or not ollama_status.model_available:
            raise OllamaUnavailableError(
                ollama_status.error or "Local Ollama preflight check failed."
            )

    client = mcp_client or MovieLensMCPClient(
        server_script=resolved_server,
        db_path=resolved_db,
    )
    client.clear_execution_log()

    crewai_tools, tools_meta = client.create_crewai_tools(
        discovered_tools=discovered_tools
    )
    discovered_names = [meta.name for meta in tools_meta]

    crew, data_task, verification_task = create_movielens_mcp_crew(
        user_query=cleaned_query,
        mcp_tools=crewai_tools,
        tools_meta=tools_meta,
        model=model,
        base_url=base_url,
        llm=llm,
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

    executions = client.execution_log
    warnings: list[str] = []
    if not executions:
        warnings.append(
            "Warning: No MCP tool call was recorded during this workflow execution."
        )

    return WorkflowResult(
        user_query=cleaned_query,
        discovered_tools=discovered_names,
        mcp_executions=executions,
        data_lens_output=data_lens_raw,
        verification_output=verification_raw or final_raw,
        final_answer=final_raw,
        model=model,
        db_path=str(resolved_db),
        mcp_server_script=str(resolved_server),
        warnings=warnings,
    )
