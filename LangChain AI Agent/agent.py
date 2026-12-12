"""LangChain AI Agent connected to local Ollama (Qwen2.5) and MovieLens SQLite."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import requests
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

try:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
except ImportError:  # pragma: no cover - LangChain 0.3 fallback
    from langchain.agents import AgentExecutor, create_tool_calling_agent  # type: ignore[no-redef]

from db_tools import ReadOnlyMovieLensDB, create_movielens_tools
from setup_database import get_default_db_path

DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
MAX_HISTORY_TURNS = 4

DESTRUCTIVE_INTENT_RE = re.compile(
    r"\b(?:(?:delete|drop|truncate|update|insert|alter|remove|erase|wipe|modify)\s+"
    r"(?:all|every|the|from|into|table|tables|row|rows|record|records|movie|movies|rating|ratings|database|db|data)"
    r"|drop\s+table|create\s+table)\b",
    re.IGNORECASE,
)

OFF_TOPIC_REFUSAL_MARKERS = (
    "read-only",
    "only answer questions about",
    "cannot modify",
    "not allowed",
    "cannot delete",
)

SYSTEM_PROMPT = """You are a MovieLens 25M SQL data analyst AI agent running locally via Ollama.
You have read-only SQL tools connected to the MovieLens SQLite database with two tables:
  - movies(movie_id, title, genres)
  - ratings(user_id, movie_id, rating, timestamp)

STRICT RULES:
1. NEVER invent, estimate, or recall movie counts, ratings, averages, directors, or distributions from memory.
2. For EVERY question about movies, ratings, genres, users, or statistics, you MUST call one of the SQL tools FIRST before answering.
3. Report ONLY exact facts and numbers returned by the tool output. Do not add unverified trivia.
4. Choose the best tool for the user's question:
   - Total movies, total ratings, unique users, overall average rating -> get_database_overview
   - Find or search movies by title or genre -> search_movies
   - Detailed info, average rating, rating count, stats, and rating breakdown for a specific movie -> get_movie_rating_analysis
   - Rating score distribution (0.5 to 5.0) overall, by genre, or by movie -> get_rating_distribution
   - Highest-rated or most-rated movies -> get_top_rated_movies
   - Any other custom SQL question (e.g. count movies in a genre, movies by year) -> run_readonly_sql_query (use get_database_schema if unsure)
5. Never attempt to modify, insert, update, or delete data. If asked to change or delete database records, refuse politely and state that database access is strictly read-only.
6. If a tool returns no matching movie or an error, report that clearly without fabricating data.
7. If a question is completely unrelated to movies or ratings in the MovieLens database, briefly state that you only answer questions about the MovieLens database.
8. Keep answers clear, accurate, and concise using the exact tool results.

{session_context}"""


@dataclass
class OllamaStatus:
    """Result of checking the local Ollama server and requested model."""

    base_url: str
    model: str
    running: bool
    model_available: bool
    installed_models: list[str] = field(default_factory=list)
    error_message: str = ""

    @property
    def ready(self) -> bool:
        return self.running and self.model_available

    def remediation_instructions(self) -> str:
        """Return clear installation/startup commands when Ollama or model is missing."""
        if not self.running:
            return (
                f"Ollama is not reachable at {self.base_url}.\n"
                "To fix this:\n"
                "  1. Install Ollama (if not installed): https://ollama.com/download\n"
                "  2. Start the Ollama service:\n"
                "       ollama serve\n"
                f"  3. Download the required model:\n"
                f"       ollama pull {self.model}"
            )
        if not self.model_available:
            installed_text = (
                ", ".join(self.installed_models) if self.installed_models else "(none)"
            )
            return (
                f"Ollama is running at {self.base_url}, but model '{self.model}' is not installed.\n"
                f"Installed models: {installed_text}\n"
                "Download the required model with:\n"
                f"  ollama pull {self.model}"
            )
        return f"Ollama is running at {self.base_url} and model '{self.model}' is ready."


def _model_matches(requested: str, installed_name: str) -> bool:
    """Match Ollama model names accounting for optional :latest tag."""
    req = requested.strip().lower()
    inst = installed_name.strip().lower()
    if req == inst:
        return True
    if ":" not in req and inst == f"{req}:latest":
        return True
    if req.endswith(":latest") and inst == req[:-7]:
        return True
    return False


def check_ollama_status(
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 5.0,
) -> OllamaStatus:
    """Check whether Ollama is running locally and has the requested model installed."""
    url = base_url.rstrip("/")
    try:
        response = requests.get(f"{url}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return OllamaStatus(
            base_url=url,
            model=model,
            running=False,
            model_available=False,
            error_message=str(exc),
        )
    except ValueError as exc:
        return OllamaStatus(
            base_url=url,
            model=model,
            running=False,
            model_available=False,
            error_message=f"Invalid JSON response from Ollama: {exc}",
        )

    models_raw = payload.get("models", [])
    installed = [
        str(item.get("name", ""))
        for item in models_raw
        if isinstance(item, dict) and item.get("name")
    ]
    available = any(_model_matches(model, name) for name in installed)

    return OllamaStatus(
        base_url=url,
        model=model,
        running=True,
        model_available=available,
        installed_models=installed,
    )


@dataclass
class AgentResponse:
    """Structured response from a single agent turn."""

    answer: str
    tools_used: list[str] = field(default_factory=list)
    tool_outputs: list[tuple[str, str]] = field(default_factory=list)
    error: str | None = None


class MovieLensAgent:
    """LangChain tool-calling agent over the read-only MovieLens SQLite database."""

    def __init__(
        self,
        db_path: Path | None = None,
        model: str | None = None,
        base_url: str | None = None,
        verbose: bool = False,
        max_iterations: int = 6,
    ) -> None:
        self.db_path = (db_path or get_default_db_path()).resolve()
        self.model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        ).rstrip("/")
        self.verbose = verbose

        self.db = ReadOnlyMovieLensDB(self.db_path)
        self.tools = create_movielens_tools(self.db)
        self.llm = ChatOllama(
            model=self.model,
            base_url=self.base_url,
            temperature=0,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        agent = create_tool_calling_agent(self.llm, self.tools, prompt)
        self.executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=self.verbose,
            max_iterations=max_iterations,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )
        self.recent_turns: list[tuple[str, str]] = []

    def reset_history(self) -> None:
        """Clear conversational memory for the current session."""
        self.recent_turns.clear()

    def _format_session_context(self) -> str:
        """Format compact session context without emitting tool-less AIMessage turns."""
        if not self.recent_turns:
            return ""
        lines = [
            "Recent conversation topics (ONLY for resolving follow-up references like 'it' or 'that movie'; "
            "you MUST still call a SQL tool to answer any new question):"
        ]
        for prev_q, prev_summary in self.recent_turns[-MAX_HISTORY_TURNS:]:
            lines.append(f"  - User asked: {prev_q} | Topic summary: {prev_summary}")
        return "\n".join(lines)

    @staticmethod
    def _is_destructive_request(question: str) -> bool:
        return bool(DESTRUCTIVE_INTENT_RE.search(question))

    @staticmethod
    def _looks_like_refusal(answer: str) -> bool:
        lowered = answer.lower()
        return any(marker in lowered for marker in OFF_TOPIC_REFUSAL_MARKERS)

    def _invoke_once(self, question: str, session_context: str) -> tuple[str, list[str], list[tuple[str, str]]]:
        result: dict[str, Any] = self.executor.invoke(
            {
                "input": question,
                "session_context": session_context,
            }
        )
        answer = str(result.get("output", "")).strip()
        steps = result.get("intermediate_steps", []) or []
        tools_used: list[str] = []
        tool_outputs: list[tuple[str, str]] = []

        for step in steps:
            if isinstance(step, tuple) and len(step) == 2:
                action, observation = step
                tool_name = getattr(action, "tool", "unknown_tool")
                tools_used.append(str(tool_name))
                tool_outputs.append((str(tool_name), str(observation)))

        return answer, tools_used, tool_outputs

    def ask(self, question: str) -> AgentResponse:
        """Answer a natural-language question using live SQL database tools."""
        cleaned = question.strip()
        if not cleaned:
            return AgentResponse(
                answer="Please enter a non-empty question about movies or ratings in the MovieLens database.",
                error="Empty question",
            )

        # Immediately refuse destructive SQL requests without touching the database.
        if self._is_destructive_request(cleaned):
            return AgentResponse(
                answer=(
                    "I cannot modify, insert, update, or delete records. "
                    "This agent connects to the MovieLens SQLite database in strict read-only mode "
                    "and only supports read-only retrieval and rating analysis."
                ),
            )

        session_context = self._format_session_context()

        try:
            answer, tools_used, tool_outputs = self._invoke_once(
                cleaned, session_context
            )

            # Grounding safeguard: if a small local model skips calling a SQL tool
            # on a substantive question (and didn't politely refuse an off-topic prompt),
            # retry once with an explicit tool-call instruction so answers are never fabricated.
            if not tools_used and not self._looks_like_refusal(answer):
                retry_prompt = (
                    f"{cleaned}\n\n"
                    "[IMPORTANT: You MUST call an appropriate SQL tool to query the MovieLens "
                    "database before answering. Do not answer from memory.]"
                )
                answer, tools_used, tool_outputs = self._invoke_once(
                    retry_prompt, session_context
                )
        except Exception as exc:
            return AgentResponse(
                answer=(
                    "I encountered an error while processing your question against the "
                    f"local Ollama model or database: {exc}"
                ),
                error=str(exc),
            )

        if not answer:
            answer = (
                "I could not generate an answer from the database results. "
                "Please rephrase your movie or rating question."
            )

        if not tools_used and not self._looks_like_refusal(answer):
            return AgentResponse(
                answer=(
                    "I could not verify that answer from the MovieLens database because no SQL query "
                    "was executed. Please try rephrasing your question (for example: "
                    "'What is the average rating for Toy Story (1995)?' or "
                    "'Show the overall rating distribution')."
                ),
                error="No SQL tool invoked",
            )

        summary = answer.splitlines()[0][:160]
        self.recent_turns.append((cleaned, summary))
        if len(self.recent_turns) > MAX_HISTORY_TURNS:
            self.recent_turns = self.recent_turns[-MAX_HISTORY_TURNS:]

        return AgentResponse(
            answer=answer,
            tools_used=tools_used,
            tool_outputs=tool_outputs,
        )
