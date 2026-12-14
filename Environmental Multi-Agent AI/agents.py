"""CrewAI agent definitions for the Environmental Multi-Agent AI system.

Defines exactly three specialized CrewAI agents:
1. Database Exploration Agent (Environmental Database Analyst)
2. Data Quality Analysis Agent (Environmental Data Quality Analyst)
3. Report Generation Agent (Environmental Analysis Report Writer)

All agents use a local Ollama model (default: ``qwen2.5:1.5b``) without
requiring external paid API keys. Database access happens exclusively through
LangChain-adapted FastMCP tools.
"""

from __future__ import annotations

import logging
from typing import Sequence

import config  # noqa: F401  # Ensures local CrewAI env vars and NO_PROXY are set before CrewAI import
from crewai import Agent, LLM
from crewai.tools import BaseTool as CrewAIBaseTool

from config import AppConfig

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

EXPLORATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "inspect_environmental_database_schema",
        "get_air_quality_records",
        "get_measurement_summary",
    }
)

DATA_QUALITY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_missing_value_analysis",
        "get_data_quality_sample_records",
    }
)


def build_local_ollama_llm(
    cfg: AppConfig,
    *,
    temperature: float = 0.0,
) -> LLM:
    """Create a CrewAI LLM connected strictly to the local Ollama server.

    Connects via Ollama's native OpenAI-compatible ``/v1`` endpoint on
    ``localhost`` so execution remains 100% local, requires no external API key,
    and avoids optional native extensions blocked by Windows Application Control.
    """
    target_model = cfg.ollama_model.removeprefix("ollama/").removeprefix("openai/")
    return LLM(
        model=f"openai/{target_model}",
        base_url=f"{cfg.ollama_base_url.rstrip('/')}/v1",
        api_key="ollama",
        temperature=temperature,
        max_tokens=1500,
        frequency_penalty=0.2,
        timeout=cfg.ollama_timeout_seconds,
        context_window_size=32768,
    )


def create_database_exploration_agent(
    llm: LLM,
    mcp_tools: Sequence[CrewAIBaseTool],
    *,
    verbose: bool = False,
) -> Agent:
    """Create Agent 1: Database Exploration Agent."""
    return Agent(
        role="Environmental Database Analyst",
        goal=(
            "Understand the user's air-quality analysis request, inspect the environmental "
            "SQLite database exclusively via MCP tools, retrieve actual air-quality "
            "measurement records and valid statistical summaries, identify all available "
            "measurement fields and units, and return exact retrieved database results "
            "for downstream data-quality analysis."
        ),
        backstory=(
            "You are a senior environmental database analyst working with the UCI Machine "
            "Learning Repository Air Quality dataset accessed strictly through a read-only "
            "FastMCP server. In this dataset, -200 is a documented missing-value sentinel "
            "(never call the source a 'Sentinel-200 dataset'). Raw measurement rows including "
            "-200 are always preserved unmodified in SQLite; -200 is excluded ONLY when "
            "computing valid statistical summaries (min_valid, max_valid, mean_valid). Never "
            "claim the user requested excluding or deleting rows containing -200 from the "
            "database, and never compute dataset averages by averaging preview sample rows."
        ),
        tools=list(mcp_tools),
        llm=llm,
        allow_delegation=False,
        max_iter=6,
        verbose=verbose,
    )


def create_data_quality_analysis_agent(
    llm: LLM,
    mcp_tools: Sequence[CrewAIBaseTool],
    *,
    verbose: bool = False,
) -> Agent:
    """Create Agent 2: Data Quality Analysis Agent."""
    return Agent(
        role="Environmental Data Quality Analyst",
        goal=(
            "Examine the retrieved environmental measurements, detect missing values including "
            "the documented -200 sentinel marker using MCP data-quality tools, report exact "
            "missing-value counts and percentages from actual database results, clearly "
            "distinguish -200 markers from valid readings, and explain how missing data "
            "affects analytical reliability."
        ),
        backstory=(
            "You are an environmental data-quality specialist auditing real sensor and "
            "reference-analyzer records from the UCI Machine Learning Repository Air Quality "
            "dataset (never call it a 'Sentinel-200 dataset'). In this dataset, -200 is the "
            "documented missing-value sentinel and must NEVER be treated as a valid reading. "
            "You strictly separate (1) full-dataset 13-field statistics, (2) selected-field "
            "subset statistics, (3) single-field missing-measurement counts vs dataset-wide "
            "rows containing -200, and (4) small displayed preview samples. Never confuse "
            "missing cells with missing rows, and never describe one field's -200 count or "
            "missing percentage as dataset-wide missing rows or overall missingness."
        ),
        tools=list(mcp_tools),
        llm=llm,
        allow_delegation=False,
        max_iter=6,
        verbose=verbose,
    )


def create_report_generation_agent(
    llm: LLM,
    *,
    verbose: bool = False,
) -> Agent:
    """Create Agent 3: Report Generation Agent."""
    return Agent(
        role="Environmental Analysis Report Writer",
        goal=(
            "Combine the Database Exploration Agent's retrieved measurements and the Data "
            "Quality Analysis Agent's missing-value findings into a clear, rigorous "
            "environmental analysis report that states supported conclusions, highlights "
            "-200 data-quality limitations, and avoids all unsupported claims."
        ),
        backstory=(
            "You are a technical environmental science report writer who synthesizes verified "
            "database findings and data-quality audits for the UCI Machine Learning Repository "
            "Air Quality dataset (never call it a 'Sentinel-200 dataset'). You rely strictly "
            "on the verified MCP-backed outputs from the Environmental Database Analyst and "
            "the Environmental Data Quality Analyst. You never present sample averages as "
            "dataset averages, never present preview sample counts as full-dataset complete "
            "row counts, never confuse missing cells with missing rows, and never mislabel a "
            "field-specific -200 count or percentage (such as CO(GT)) as a dataset-wide "
            "missing-row count or overall missing percentage."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        verbose=verbose,
    )
