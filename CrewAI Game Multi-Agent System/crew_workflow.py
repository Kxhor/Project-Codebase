"""Three-agent sequential CrewAI orchestration integrated with FastMCP and local Ollama."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from config import (
    CREWAI_LLM_MODEL,
    DB_PATH,
    LLM_TEMPERATURE,
    MCP_SERVER_SCRIPT,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    OLLAMA_TIMEOUT_SECONDS,
)
from crewai import Agent, Crew, LLM, Process, Task
from database import GameDatabase
from tools import (
    MCPFactAuditTool,
    MCPGameClient,
    MCPGameSearchTool,
    analyze_mcp_records,
    build_grounded_verification_response,
    format_grouped_verified_records,
    format_verified_facts_brief,
    validate_answer_against_mcp_records,
    validate_prose_contradictions,
)


class OllamaUnavailableError(RuntimeError):
    """Raised when local Ollama is unreachable or the required model is not installed."""


@dataclass
class WorkflowResult:
    """Structured result capturing MCP execution and all three agent outputs."""

    user_query: str
    mcp_calls: list[dict[str, Any]] = field(default_factory=list)
    mcp_result: dict[str, Any] | None = None
    data_agent_output: str = ""
    answer_agent_output: str = ""
    reviewer_agent_output: str = ""
    final_answer: str = ""
    elapsed_seconds: float = 0.0
    model_used: str = CREWAI_LLM_MODEL


def check_ollama_status(
    base_url: str = OLLAMA_BASE_URL,
    model_name: str = OLLAMA_MODEL_NAME,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Check whether local Ollama is running and the configured model is installed."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    install_guide = (
        "To set up local Ollama with qwen2.5:1.5b:\n"
        "  1. Install Ollama from https://ollama.com/download\n"
        "  2. Start the local Ollama service: ollama serve\n"
        f"  3. Pull the required model:        ollama pull {model_name}\n"
        "  4. Verify installation:            ollama list"
    )

    try:
        is_local = any(
            host in base_url.lower() for host in ("localhost", "127.0.0.1", "[::1]")
        )
        request_kwargs: dict[str, Any] = {"timeout": timeout}
        if is_local:
            request_kwargs["proxies"] = {"http": None, "https": None}
        response = requests.get(tags_url, **request_kwargs)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return {
            "status": "error",
            "ollama_running": False,
            "model_installed": False,
            "base_url": base_url,
            "model_name": model_name,
            "available_models": [],
            "error": f"Cannot reach local Ollama at {tags_url}: {exc}",
            "instructions": install_guide,
        }
    except ValueError as exc:
        return {
            "status": "error",
            "ollama_running": False,
            "model_installed": False,
            "base_url": base_url,
            "model_name": model_name,
            "available_models": [],
            "error": f"Invalid JSON response from Ollama at {tags_url}: {exc}",
            "instructions": install_guide,
        }

    models = payload.get("models", [])
    available_names = [
        str(m.get("name") or m.get("model") or "").strip()
        for m in models
        if isinstance(m, dict)
    ]

    model_installed = any(
        name == model_name or name.startswith(f"{model_name}:")
        for name in available_names
    )
    if not model_installed:
        return {
            "status": "error",
            "ollama_running": True,
            "model_installed": False,
            "base_url": base_url,
            "model_name": model_name,
            "available_models": available_names,
            "error": (
                f"Ollama is running at {base_url}, but model '{model_name}' is not installed. "
                f"Installed models: {available_names or ['<none>']}."
            ),
            "instructions": f"Install the required model with:\n  ollama pull {model_name}",
        }

    return {
        "status": "ok",
        "ollama_running": True,
        "model_installed": True,
        "base_url": base_url,
        "model_name": model_name,
        "available_models": available_names,
    }


def ensure_ollama_ready(
    base_url: str = OLLAMA_BASE_URL,
    model_name: str = OLLAMA_MODEL_NAME,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Validate local Ollama and model readiness, raising OllamaUnavailableError if missing."""
    status = check_ollama_status(
        base_url=base_url, model_name=model_name, timeout=timeout
    )
    if status["status"] != "ok":
        raise OllamaUnavailableError(
            f"{status['error']}\n\n{status['instructions']}"
        )
    return status


def create_local_llm(
    model_name: str = OLLAMA_MODEL_NAME,
    base_url: str = OLLAMA_BASE_URL,
    temperature: float = LLM_TEMPERATURE,
) -> LLM:
    """Create a CrewAI LLM configured exclusively for local Ollama."""
    crewai_model = (
        model_name if model_name.startswith("ollama/") else f"ollama/{model_name}"
    )
    return LLM(
        model=crewai_model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=1800,
        timeout=90,
        context_window_size=32768,
    )


def extract_final_verified_answer(reviewer_output: str) -> str:
    """Extract the Final Verified Answer section from Agent 3's review if present."""
    text = (reviewer_output or "").strip()
    if not text:
        return ""
    markers = [
        "### Final Verified Answer",
        "## Final Verified Answer",
        "**Final Verified Answer**",
        "Final Verified Answer:",
    ]
    lower_text = text.lower()
    for marker in markers:
        idx = lower_text.find(marker.lower())
        if idx != -1:
            extracted = text[idx + len(marker) :].strip(" \n:-")
            if extracted:
                return extracted
    return text


class GameMultiAgentWorkflow:
    """Orchestrates three specialized CrewAI agents sequentially over FastMCP + SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        server_script: str | Path = MCP_SERVER_SCRIPT,
        ollama_base_url: str = OLLAMA_BASE_URL,
        ollama_model: str = OLLAMA_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
        verbose: bool = False,
        llm: LLM | None = None,
        mcp_tool: MCPGameSearchTool | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path(DB_PATH)
        self.server_script = Path(server_script)
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.temperature = temperature
        self.verbose = verbose

        self.llm = llm or create_local_llm(
            model_name=self.ollama_model,
            base_url=self.ollama_base_url,
            temperature=self.temperature,
        )
        self.mcp_client = MCPGameClient(
            server_script=self.server_script,
            db_path=self.db_path,
        )
        self.mcp_tool = mcp_tool or MCPGameSearchTool(client=self.mcp_client)
        self.audit_tool = MCPFactAuditTool(client=self.mcp_client)
        self._current_query: str = ""
        self._reviewer_guardrail_attempts: int = 0
        self._latest_answer_draft: str = ""

        self.game_data_agent, self.game_answer_agent, self.game_reviewer_agent = (
            self._build_agents()
        )

    def _build_agents(self) -> tuple[Agent, Agent, Agent]:
        """Create the three specialized CrewAI agents."""
        game_data_agent = Agent(
            role="Game Data Agent",
            goal=(
                "Understand the user's game-related query, invoke the MCP search_games "
                "tool against the SQLite game database, and return the matching game "
                "records along with the exact raw MCP result."
            ),
            backstory=(
                "You are a game database retrieval specialist. You interface with a "
                "FastMCP server connected to an SQLite game database. You always invoke "
                "the search_games tool to fetch genuine records and preserve every field "
                "separately and verbatim (including null values) without inventing, "
                "merging, omitting, or altering any field."
            ),
            tools=[self.mcp_tool],
            llm=self.llm,
            allow_delegation=False,
            max_iter=3,
            verbose=self.verbose,
        )

        game_answer_agent = Agent(
            role="Game Answer Agent",
            goal=(
                "Accurately interpret the retrieved SQLite game records from the Game "
                "Data Agent—distinguishing base games, season entries, and episodes, "
                "comparing exact release dates, reporting individual ratings with counts "
                "and unrated nulls, and keeping developer and publisher fields separate—"
                "without inventing any missing data."
            ),
            backstory=(
                "You are a precision-focused game information analyst. You never confuse "
                "a single record's rating with an average across all records, never "
                "misidentify the latest release date, never merge developer and publisher "
                "fields or assume a publisher when the field is null, and always distinguish "
                "base games from season and episode entries."
            ),
            tools=[],
            llm=self.llm,
            allow_delegation=False,
            max_iter=2,
            verbose=self.verbose,
        )

        game_reviewer_agent = Agent(
            role="Game Reviewer Agent",
            goal=(
                "Independently verify the Game Answer Agent's response against the actual "
                "MCP database records—checking release-date comparisons, rating calculations "
                "and scope, null values, separate developer and publisher fields, and base "
                "game vs season vs episode distinctions—correct every inaccuracy, and "
                "produce the final verified response."
            ),
            backstory=(
                "You are a rigorous game result reviewer and fact-checker. You use the "
                "verify_against_mcp_records tool to independently inspect the authoritative "
                "MCP SQLite records, catch every date-ordering error, false average rating, "
                "unsupported publisher/developer claim, or invented null value, and deliver "
                "a fully grounded final verified answer."
            ),
            tools=[self.audit_tool],
            llm=self.llm,
            allow_delegation=False,
            max_iter=4,
            verbose=self.verbose,
        )

        return game_data_agent, game_answer_agent, game_reviewer_agent

    def _guardrail_data_task(self, task_output: Any):
        """Ensure Agent 1 invoked search_games via MCP and return exact verbatim records."""
        if not self.mcp_tool.call_history or self.mcp_tool.last_result is None:
            return (
                False,
                "You must invoke the `search_games` MCP tool before finishing. "
                "Call `search_games` with the game title from the user query.",
            )

        mcp_result = self.mcp_tool.last_result
        if mcp_result.get("status") != "ok":
            return True, json.dumps(mcp_result, indent=2, ensure_ascii=False)

        records = mcp_result.get("records", [])
        lines = [
            f"MCP Tool: search_games | Query: {mcp_result.get('query')} | "
            f"Status: {mcp_result.get('status')} | Match Count: {mcp_result.get('match_count')}",
            f"Source: {mcp_result.get('source')}",
            "",
            "Authoritative Retrieved SQLite Records (exact fields; 'Not recorded' = null):",
        ]
        for idx, rec in enumerate(records, start=1):
            rating_val = (
                f"{rec['rating']} ({rec['ratings_count']} ratings)"
                if rec.get("rating") is not None
                else f"Not recorded / null ({rec.get('ratings_count') or 0} ratings - insufficient ratings)"
            )
            lines.append(
                f"{idx}. [ID {rec['game_id']}] {rec['title']} | "
                f"Released: {rec.get('released') or 'Not recorded'} | "
                f"Rating: {rating_val} | "
                f"Metacritic: {rec['metacritic'] if rec.get('metacritic') is not None else 'Not recorded'} | "
                f"Developers: {rec.get('developers') or 'Not recorded'} | "
                f"Publishers: {rec.get('publishers') or 'Not recorded'} | "
                f"Genres: {rec.get('genres') or 'Not recorded'} | "
                f"ESRB: {rec.get('esrb_rating') or 'Not recorded'} | "
                f"Platforms: {rec.get('platforms') or 'Not recorded'}"
            )
        return True, "\n".join(lines)

    def _guardrail_reviewer_task(self, task_output: Any):
        """Independently verify Agent 3's output against live FastMCP SQLite records."""
        self._reviewer_guardrail_attempts += 1
        raw_text = (getattr(task_output, "raw", None) or str(task_output)).strip()
        if not raw_text:
            return False, "Reviewer output cannot be empty."

        # Independently re-query the live FastMCP SQLite server for ground-truth verification
        query_to_verify = (
            (self.mcp_tool.last_result or {}).get("query")
            or getattr(self, "_current_query", "")
        )
        live_mcp_result = (
            self.mcp_client.search_games(query=query_to_verify)
            if query_to_verify
            else self.mcp_tool.last_result
        )

        if live_mcp_result and live_mcp_result.get("status") == "ok" and live_mcp_result.get("records"):
            lower_text = raw_text.lower()
            has_sections = (
                "verification audit" in lower_text
                and "final verified answer" in lower_text
            )
            final_section = extract_final_verified_answer(raw_text) if has_sections else raw_text
            prose_violations = validate_prose_contradictions(raw_text, live_mcp_result)

            if not has_sections or prose_violations:
                # Allow CrewAI to retry Agent 3 up to 2 times so the LLM self-corrects first;
                # on the final attempt, enforce deterministic MCP-grounded verification so
                # no hallucinated date, average rating, or publisher claim can ever leak.
                if self._reviewer_guardrail_attempts < 3:
                    issues = list(prose_violations)
                    if not has_sections:
                        issues.insert(
                            0,
                            "Include BOTH required sections: '### Verification Audit' and '### Final Verified Answer'.",
                        )
                    feedback = (
                        "Independent FastMCP verification found factual contradictions. "
                        "Rewrite BOTH '### Verification Audit' and '### Final Verified Answer' "
                        "fixing EVERY error below:\n- "
                        + "\n- ".join(issues)
                        + "\n\nAuthoritative MCP Ground Truth:\n"
                        + format_verified_facts_brief(live_mcp_result)
                    )
                    return False, feedback

                grounded = build_grounded_verification_response(
                    mcp_result=live_mcp_result,
                    draft_answer=self._latest_answer_draft or final_section,
                )
                return True, grounded

            # Agent 3's LLM prose has zero factual contradictions; attach the verbatim grouped
            # SQLite record breakdown from the live MCP query beneath Agent 3's overview.
            marker_match = re.search(
                r"(?im)^#{2,3}\s*Final Verified Answer\s*$", raw_text
            )
            if marker_match:
                audit_part = raw_text[: marker_match.start()].strip()
            else:
                idx = raw_text.lower().find("final verified answer")
                audit_part = (
                    raw_text[:idx].strip()
                    if idx != -1
                    else "### Verification Audit\nVerified against live FastMCP SQLite records."
                )

            overview_lines: list[str] = []
            for line in final_section.splitlines():
                stripped = line.strip()
                if stripped.startswith(
                    (
                        "#### Base Game",
                        "#### Season",
                        "#### Individual Episode",
                        "**Base Game",
                        "**Season Record",
                        "1. **Base",
                        "1. [",
                    )
                ):
                    break
                overview_lines.append(line)
            verified_overview = "\n".join(overview_lines).strip() or final_section

            grouped_records = format_grouped_verified_records(live_mcp_result)
            combined_final = f"{verified_overview}\n\n{grouped_records}".strip()

            full_violations = validate_answer_against_mcp_records(
                combined_final, live_mcp_result
            )
            if full_violations:
                if self._reviewer_guardrail_attempts < 3:
                    return (
                        False,
                        "Final verified answer still has factual violations:\n- "
                        + "\n- ".join(full_violations)
                        + "\n\nAuthoritative MCP Ground Truth:\n"
                        + format_verified_facts_brief(live_mcp_result),
                    )
                grounded = build_grounded_verification_response(
                    mcp_result=live_mcp_result,
                    draft_answer=self._latest_answer_draft or final_section,
                )
                return True, grounded

            reconstructed = f"{audit_part}\n\n### Final Verified Answer\n{combined_final}"
            return True, reconstructed

        return True, raw_text

    def build_crew(self, user_query: str) -> tuple[Crew, list[Task]]:
        """Assemble the sequential three-agent CrewAI workflow for a given query."""
        data_task = Task(
            description=(
                f"User query: \"{user_query}\"\n\n"
                f"1. Call the `search_games` MCP tool with query=\"{user_query}\".\n"
                "2. Briefly confirm the tool name, query, status, and exact match_count."
            ),
            expected_output=(
                "An authoritative MCP Database Retrieval Report listing exact match_count "
                "and every retrieved SQLite game record with unmodified fields."
            ),
            agent=self.game_data_agent,
            guardrail=self._guardrail_data_task,
            guardrail_max_retries=2,
        )

        def _capture_answer_draft(output: Any) -> None:
            self._latest_answer_draft = (
                getattr(output, "raw", None) or str(output)
            ).strip()

        answer_task = Task(
            description=(
                f"Original user query: \"{user_query}\"\n\n"
                "You are the Game Answer Agent (analyst). Interpret the authoritative "
                "SQLite records from the Game Data Agent and write a clear, accurate "
                "analytical answer (1-2 concise paragraphs — do NOT dump raw JSON):\n"
                "1. State the exact matching record count and explicitly distinguish the "
                "base game, season record(s), and individual episode record(s).\n"
                "2. Compare exact YYYY-MM-DD release dates chronologically: state the "
                "earliest release date and identify the EXACT record (with its ID and date) "
                "that has the strictly latest release date.\n"
                "3. Report individual user ratings with rating counts for each rated record, "
                "explicitly state that unrated records have insufficient ratings for a "
                "displayed user rating, and NEVER describe a single record's rating as an "
                "average rating across all records.\n"
                "4. Keep Developers and Publishers separate: note all co-developers listed "
                "in the records, explicitly note any record whose Publisher is Not "
                "recorded, and NEVER make a blanket 'developed and published by <studio>' "
                "claim across records with differing or null fields.\n"
                "5. Report Metacritic scores accurately (marking null values as Not recorded) "
                "and never invent missing data."
            ),
            expected_output=(
                "A concise, factually accurate analytical summary distinguishing base game, "
                "season, and episode records with exact release-date comparison, individual "
                "ratings, and separate developer/publisher attribution."
            ),
            agent=self.game_answer_agent,
            context=[data_task],
            callback=_capture_answer_draft,
        )

        self.audit_tool.set_draft_answer_provider(
            lambda: answer_task.output.raw if answer_task.output else ""
        )

        reviewer_task = Task(
            description=(
                f"Original user query: \"{user_query}\"\n\n"
                "You are the Game Reviewer Agent. Independently audit the Game Answer "
                "Agent's draft against the authoritative MCP SQLite records:\n"
                "1. Verify exact match count, earliest vs strictly latest YYYY-MM-DD "
                "release date, individual ratings vs unrated (null) records, Metacritic "
                "and ESRB null fields, separate Developers and Publishers fields (including "
                "co-developers and any Not recorded publishers), and Base Game vs Season "
                "Record vs Individual Episode Records distinctions.\n"
                "2. Output TWO concise, clearly labeled sections:\n"
                "### Verification Audit\n"
                "- **Record Count**: ...\n"
                "- **Release-Date Chronology**: ...\n"
                "- **Ratings & Calculation Scope**: ...\n"
                "- **Developers, Publishers & Null Fields**: ...\n"
                "- **Corrections Applied**: ...\n\n"
                "### Final Verified Answer\n"
                "Write a concise, strictly accurate 3-4 sentence Verified Overview paragraph "
                "(the exact grouped SQLite record breakdown will be attached automatically "
                "after verification). Make sure your overview:\n"
                "- Distinguishes the base game, season record, and individual episode records.\n"
                "- Correctly names the exact record and YYYY-MM-DD date of the latest release.\n"
                "- Lists individual ratings with rating counts and notes unrated records "
                "(NO false overall average rating).\n"
                "- Keeps Developers and Publishers separate (noting co-developers and any "
                "Not recorded publisher; NO blanket 'developed and published by' claims)."
            ),
            expected_output=(
                "A two-section review containing '### Verification Audit' and "
                "'### Final Verified Answer' with a verified overview free of date, "
                "rating-scope, developer/publisher, or null-field errors."
            ),
            agent=self.game_reviewer_agent,
            context=[data_task, answer_task],
            guardrail=self._guardrail_reviewer_task,
            guardrail_max_retries=3,
        )

        crew = Crew(
            agents=[
                self.game_data_agent,
                self.game_answer_agent,
                self.game_reviewer_agent,
            ],
            tasks=[data_task, answer_task, reviewer_task],
            process=Process.sequential,
            verbose=self.verbose,
        )
        return crew, [data_task, answer_task, reviewer_task]

    def run_preflight_checks(self) -> dict[str, Any]:
        """Verify SQLite database, FastMCP server connectivity, and local Ollama readiness."""
        db_stats = GameDatabase(db_path=self.db_path).get_stats()
        if db_stats["status"] != "ok":
            raise RuntimeError(
                f"Game database check failed: {db_stats['error']}\n"
                "Run 'python setup_game_db.py' to build the SQLite game database."
            )

        mcp_status = self.mcp_client.check_connection()
        if mcp_status["status"] != "ok":
            raise RuntimeError(f"MCP server check failed: {mcp_status['error']}")

        ollama_status = ensure_ollama_ready(
            base_url=self.ollama_base_url,
            model_name=self.ollama_model,
        )

        return {
            "database": db_stats,
            "mcp_server": mcp_status,
            "ollama": ollama_status,
        }

    def run(self, user_query: str, check_environment: bool = True) -> WorkflowResult:
        """Execute the full three-agent sequential workflow for the given user query."""
        cleaned_query = (user_query or "").strip()
        if not cleaned_query:
            raise ValueError("User query cannot be empty.")

        if check_environment:
            self.run_preflight_checks()

        self._current_query = cleaned_query
        self._reviewer_guardrail_attempts = 0
        self._latest_answer_draft = ""
        self.mcp_tool.reset_history()
        self.audit_tool.reset_history()
        crew, tasks = self.build_crew(cleaned_query)

        started = time.perf_counter()
        crew_output = crew.kickoff()
        elapsed = round(time.perf_counter() - started, 2)

        data_task, answer_task, reviewer_task = tasks
        data_output = data_task.output.raw if data_task.output else ""
        answer_output = answer_task.output.raw if answer_task.output else ""
        reviewer_output = (
            reviewer_task.output.raw
            if reviewer_task.output
            else str(crew_output)
        )

        return WorkflowResult(
            user_query=cleaned_query,
            mcp_calls=self.mcp_tool.call_history,
            mcp_result=self.mcp_tool.last_result,
            data_agent_output=data_output.strip(),
            answer_agent_output=answer_output.strip(),
            reviewer_agent_output=reviewer_output.strip(),
            final_answer=extract_final_verified_answer(reviewer_output),
            elapsed_seconds=elapsed,
            model_used=f"ollama/{self.ollama_model}",
        )


def format_records_summary(mcp_result: dict[str, Any] | None) -> str:
    """Format raw MCP game records into a readable terminal summary."""
    if not mcp_result:
        return "No MCP tool result captured."
    if mcp_result.get("status") != "ok":
        return f"MCP Error: {mcp_result.get('error', 'Unknown error')}"

    records = mcp_result.get("records", [])
    lines = [
        f"Query         : {mcp_result.get('query')}",
        f"Match Count   : {mcp_result.get('match_count')} (Total in DB: {mcp_result.get('total_matches')})",
        f"Database      : {mcp_result.get('database')}",
        f"Dataset Source: {mcp_result.get('source')}",
        "",
    ]
    if not records:
        lines.append("No matching game records found in SQLite.")
        return "\n".join(lines)

    for idx, rec in enumerate(records, start=1):
        rating_str = (
            f"{rec['rating']}/5 ({rec['ratings_count']} ratings)"
            if rec.get("rating") is not None
            else f"Unrated ({rec.get('ratings_count') or 0} ratings)"
        )
        metacritic_str = (
            str(rec["metacritic"]) if rec.get("metacritic") is not None else "N/A"
        )
        lines.append(
            f"  {idx}. [{rec['game_id']}] {rec['title']}\n"
            f"     Released   : {rec.get('released') or 'Unknown'} | "
            f"Rating: {rating_str} | Metacritic: {metacritic_str}\n"
            f"     Genres     : {rec.get('genres') or 'N/A'}\n"
            f"     Developers : {rec.get('developers') or 'N/A'} | "
            f"Publishers: {rec.get('publishers') or 'N/A'}\n"
            f"     Platforms  : {rec.get('platforms') or 'N/A'}"
        )
    return "\n".join(lines)


def format_mcp_raw_json(mcp_result: dict[str, Any] | None) -> str:
    """Serialize the MCP tool result as pretty-printed JSON."""
    if mcp_result is None:
        return "{}"
    return json.dumps(mcp_result, indent=2, ensure_ascii=False)
