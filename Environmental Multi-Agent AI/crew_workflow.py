"""Sequential CrewAI orchestration coordinating the three environmental AI agents.

Workflow:
    User Request
        -> Database Exploration Agent (via FastMCP / LangChain MCP Tools)
        -> Data Quality Analysis Agent (via FastMCP / LangChain MCP Tools)
        -> Report Generation Agent (synthesizes both outputs)
        -> Final Environmental Analysis Report
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import config  # noqa: F401
from crewai import Crew, Process, Task

from agents import (
    DATA_QUALITY_TOOL_NAMES,
    EXPLORATION_TOOL_NAMES,
    build_local_ollama_llm,
    create_data_quality_analysis_agent,
    create_database_exploration_agent,
    create_report_generation_agent,
)
from config import (
    MEASUREMENT_COLUMNS,
    MISSING_VALUE_SENTINEL,
    AppConfig,
    check_ollama_health,
    get_config,
)
from database import EnvironmentalDatabase
from mcp_client import (
    EnvironmentalMCPClient,
    MCPConnectionError,
    MCPExecutionRecorder,
    build_crewai_mcp_tools,
)


class WorkflowError(RuntimeError):
    """Base error for failures in the environmental multi-agent workflow."""


class OllamaUnavailableError(WorkflowError):
    """Raised when local Ollama or the configured model is not available."""


class DatabaseUnavailableError(WorkflowError):
    """Raised when the environmental SQLite database cannot be queried via MCP."""


@dataclass
class WorkflowResult:
    """Complete structured output from the three-agent sequential CrewAI run."""

    user_request: str
    start_date: str | None
    end_date: str | None
    selected_columns: list[str]
    record_limit: int
    model: str
    ollama_base_url: str
    db_path: str
    database_info: dict[str, Any]
    discovered_tools: list[dict[str, Any]]
    exploration_output: str
    data_quality_output: str
    report_output: str
    mcp_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    verified_metrics: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_scope_instructions(
    *,
    start_date: str | None,
    end_date: str | None,
    columns: list[str] | None,
    record_limit: int,
) -> tuple[str, str]:
    """Return human-readable scope text and comma-separated column argument."""
    cols_csv = ",".join(columns) if columns else ""
    parts = [
        f"start_date='{start_date or ''}'",
        f"end_date='{end_date or ''}'",
        f"columns='{cols_csv}'",
        f"limit={record_limit}",
    ]
    return ", ".join(parts), cols_csv


def _is_subset_columns(columns: list[str] | None) -> bool:
    """Return True when a strict subset of the 13 measurement columns is selected."""
    return bool(columns) and len(columns) < len(MEASUREMENT_COLUMNS)


def _contains_number(text: str, value: int | float) -> bool:
    """Return True if text contains value (either plain or comma-formatted)."""
    if isinstance(value, int) or float(value).is_integer():
        int_val = int(value)
        plain = str(int_val)
        comma = f"{int_val:,}"
        return plain in text or comma in text
    return f"{value:.2f}" in text or f"{value:.1f}" in text or str(value) in text


def _claims_no_missing_values(text: str) -> bool:
    """Detect false claims that the dataset as a whole has zero -200 missing values."""
    lower = text.lower()
    false_patterns = (
        r"\bdataset (does not contain|has) (any )?(no |0 )?missing values\b",
        r"\bno missing values marked (as )?-200\b",
        r"\bzero missing values in the dataset\b",
        r"\b0 missing values in the dataset\b",
        r"\babsence of missing values in the dataset\b",
        r"\bthere are no missing values (marked|in the dataset)\b",
    )
    return any(re.search(pattern, lower) for pattern in false_patterns)


def _misidentifies_sentinel_200_dataset(text: str) -> bool:
    """Detect incorrect description of the UCI Air Quality source as a 'Sentinel-200 dataset'."""
    patterns = (
        r"\bsentinel[- ]?200\s+(dataset|data\s*set|database|repository|monitoring\s+system|satellite)\b",
        r"\bfrom\s+the\s+sentinel[- ]?200\b",
        r"\bsentinel[- ]?200\s+is\s+(a|the)\s+(dataset|database)\b",
    )
    lower = text.lower()
    return any(re.search(pattern, lower) for pattern in patterns)


def _compute_sample_column_means(records_payload: dict[str, Any] | None) -> dict[str, float]:
    """Dynamically compute arithmetic means of displayed preview sample rows (never hardcoded)."""
    if not isinstance(records_payload, dict):
        return {}
    rows = records_payload.get("records") or []
    if not rows:
        return {}
    means: dict[str, float] = {}
    for col in MEASUREMENT_COLUMNS:
        vals = [
            float(row[col])
            for row in rows
            if col in row and row[col] is not None and float(row[col]) != MISSING_VALUE_SENTINEL
        ]
        if vals:
            means[col] = round(sum(vals) / len(vals), 4)
    return means


def find_factual_violations(
    text: str,
    verified_metrics: dict[str, Any],
) -> list[str]:
    """Validate an agent narrative dynamically against actual MCP responses from the current run.

    Zero statistical values are hardcoded here; every check reads exclusively from
    ``verified_metrics`` produced by real FastMCP tool calls.
    """
    violations: list[str] = []
    if not text or not text.strip():
        return ["Output is empty."]

    lower = text.lower()

    # 1. Dataset misidentification (Issue 4)
    if _misidentifies_sentinel_200_dataset(text):
        violations.append(
            "Incorrectly calls the dataset a 'Sentinel-200 dataset'. The actual source is the "
            "UCI Machine Learning Repository Air Quality dataset; -200 is only its missing-value sentinel."
        )

    full_missing = verified_metrics.get("full_dataset_missing_value_analysis")
    selected_missing = verified_metrics.get("missing_value_analysis")
    active_missing = selected_missing or full_missing
    records_payload = verified_metrics.get("records")
    samples_payload = verified_metrics.get("data_quality_samples")
    full_summary = verified_metrics.get("full_dataset_measurement_summary") or verified_metrics.get(
        "measurement_summary"
    )

    # 2. False claim of zero missing values
    if isinstance(active_missing, dict):
        total_sentinel = int(active_missing.get("total_sentinel_200_cells", 0))
        if total_sentinel > 0 and _claims_no_missing_values(text):
            violations.append(
                f"Falsely claims there are no missing values when MCP reported "
                f"{total_sentinel:,} cells marked -200."
            )

        # Non-zero SQL NULL claim when MCP reports 0 SQL NULL cells
        if int(active_missing.get("total_null_cells", 0)) == 0:
            null_match = re.search(
                r"(?:total\s+null\s+cells|sql\s+null\s+cells)\s*[:=]\s*([1-9][0-9,]*)",
                lower,
            )
            if null_match:
                violations.append(
                    f"Claims {null_match.group(1)} SQL NULL cells, but MCP reported 0 SQL NULL cells."
                )

    # 3. Mixing displayed sample counts with full-dataset complete rows (Issue 1)
    sample_counts: set[int] = set()
    if isinstance(records_payload, dict) and records_payload.get("returned_count"):
        sample_counts.add(int(records_payload["returned_count"]))
    if isinstance(samples_payload, dict) and samples_payload.get("complete_valid_sample_count"):
        sample_counts.add(int(samples_payload["complete_valid_sample_count"]))

    full_complete_rows: int | None = None
    if isinstance(full_missing, dict) and full_missing.get("complete_rows") is not None:
        full_complete_rows = int(full_missing["complete_rows"])

    for sc in sample_counts:
        if full_complete_rows is not None and sc != full_complete_rows:
            sample_as_dataset_patterns = (
                rf"\bwith\s+{sc}\s+(rows|records)\s+being\s+complete\b",
                rf"\bincludes?\s+{sc}\s+complete\s+(and\s+)?valid\s+(rows|records|samples)\b",
                rf"\bthere\s+are\s+{sc}\s+complete\s+(and\s+)?valid\s+(rows|records|samples)\b",
                rf"\bdataset\s+(?:contains|has|includes)\s+{sc}\s+complete\b",
                rf"\bonly\s+{sc}\s+complete\s+(and\s+)?valid\s+(rows|records)\b",
            )
            for pattern in sample_as_dataset_patterns:
                if re.search(pattern, lower):
                    violations.append(
                        f"Confuses the {sc} displayed preview sample records with the full-dataset "
                        f"complete-row count ({full_complete_rows:,} complete rows across all 13 fields)."
                    )
                    break

    # 4. Misattributing a per-column valid % (e.g. 82.01%) as complete-rows %
    if isinstance(full_missing, dict):
        actual_complete_pct = float(full_missing.get("complete_rows_percentage", 0.0))
        comp_pct_match = re.search(
            r"(\d+(?:\.\d+)?)%\s+of\s+the\s+complete\s+rows",
            lower,
        )
        if comp_pct_match:
            claimed_pct = float(comp_pct_match.group(1))
            if abs(claimed_pct - actual_complete_pct) > 1.0:
                violations.append(
                    f"Misstates complete-row percentage as {claimed_pct}% (full-dataset "
                    f"complete rows are {actual_complete_pct:.2f}%)."
                )

    # 5. Sample arithmetic mean presented as dataset average (Issue 2)
    if re.search(r"\(\s*\d+(?:\.\d+)?\s*(?:\+\s*\d+(?:\.\d+)?\s*){2,}\)\s*/\s*\d+", text):
        violations.append(
            "Contains a manual arithmetic average over preview sample rows; dataset averages "
            "must come directly from MCP get_measurement_summary (excluding -200)."
        )

    sample_means = _compute_sample_column_means(records_payload)
    if isinstance(full_summary, dict) and sample_means:
        summary_by_col = {
            item["column_name"]: item for item in full_summary.get("summaries", [])
        }
        temp_item = summary_by_col.get("temperature_c")
        sample_temp = sample_means.get("temperature_c")
        if temp_item and temp_item.get("mean_valid") is not None and sample_temp is not None:
            actual_temp_mean = float(temp_item["mean_valid"])
            if abs(sample_temp - actual_temp_mean) > 1.5:
                # Check if text states an overall/average temperature near the sample mean instead of actual_temp_mean
                for match in re.finditer(
                    r"(?:overall|dataset|average|mean)\s+temperature[^\n\.;]{0,40}?(-?\d+(?:\.\d+)?)\s*(?:°c|degc|c\b)",
                    lower,
                ):
                    claimed_val = float(match.group(1))
                    if (
                        abs(claimed_val - sample_temp) <= 1.2
                        and abs(claimed_val - actual_temp_mean) > 1.5
                    ):
                        violations.append(
                            f"Presents sample temperature average ({claimed_val}°C) as dataset "
                            f"average instead of MCP full-dataset temperature mean "
                            f"({actual_temp_mean}°C, excluding -200)."
                        )
                        break

    # 6. Field-specific missing counts/percentages mislabeled as dataset-wide missing rows or overall missing %
    #    AND missing cells confused with missing rows (Fixes 1, 2, 4)
    def _num_pattern(val: int) -> str:
        plain = re.escape(str(val))
        comma = re.escape(f"{val:,}")
        return rf"(?:{comma}|{plain})" if plain != comma else plain

    full_rows_with_200: int | None = None
    full_s200_cells: int | None = None
    full_overall_pct: float | None = None
    sel_s200_cells: int | None = None
    sel_overall_pct: float | None = None

    if isinstance(full_missing, dict):
        if full_missing.get("rows_with_sentinel_200") is not None:
            full_rows_with_200 = int(full_missing["rows_with_sentinel_200"])
        if full_missing.get("total_sentinel_200_cells") is not None:
            full_s200_cells = int(full_missing["total_sentinel_200_cells"])
        if full_missing.get("overall_missing_cell_percentage") is not None:
            full_overall_pct = float(full_missing["overall_missing_cell_percentage"])

    if isinstance(selected_missing, dict):
        if selected_missing.get("total_sentinel_200_cells") is not None:
            sel_s200_cells = int(selected_missing["total_sentinel_200_cells"])
        if selected_missing.get("overall_missing_cell_percentage") is not None:
            sel_overall_pct = float(selected_missing["overall_missing_cell_percentage"])

    # Gather per-column breakdowns dynamically across both scopes
    col_breakdowns: list[dict[str, Any]] = []
    seen_cols: set[str] = set()
    for src in (selected_missing, full_missing):
        if isinstance(src, dict):
            for item in src.get("column_breakdown") or []:
                cname = item.get("column_name", "")
                if cname and cname not in seen_cols:
                    seen_cols.add(cname)
                    col_breakdowns.append(item)

    for item in col_breakdowns:
        col_s200 = int(item.get("sentinel_200_count") or 0)
        col_pct = float(item.get("missing_percentage") or 0.0)
        col_label = item.get("source_header") or item.get("column_name") or "field"
        if col_s200 > 0 and full_rows_with_200 is not None and col_s200 != full_rows_with_200:
            np = _num_pattern(col_s200)
            row_mislabel_patterns = (
                rf"\bmissing\s+{np}\s+rows\b",
                rf"\b{np}\s+missing\s+rows\b",
                rf"\b{np}\s+rows\s+(?:marked|tagged|containing|with)\s+(?:as\s+)?-200\b",
                rf"\b{np}\s+rows\s+(?:are|were)\s+missing\b",
                rf"marked\s+`?-200`?\s*:\s*{np}\s+rows\b",
            )
            for pat in row_mislabel_patterns:
                if re.search(pat, lower):
                    violations.append(
                        f"Describes field-specific count ({col_s200:,} {col_label} measurements marked -200) "
                        f"as dataset-wide missing rows (actual rows with >=1 -200: {full_rows_with_200:,})."
                    )
                    break

        if col_pct > 0:
            is_distinct_pct = (
                (full_overall_pct is None or abs(col_pct - full_overall_pct) > 0.1)
                and (sel_overall_pct is None or abs(col_pct - sel_overall_pct) > 0.1)
            )
            if is_distinct_pct:
                pct_pat = re.escape(f"{col_pct:.2f}")
                pct_mislabel_patterns = (
                    rf"\b{pct_pat}%\s+of\s+(?:the\s+)?(?:total\s+)?valid\b",
                    rf"\boverall\s+missing(?:\s+cell)?\s+percentage\s+(?:is|of)\s+{pct_pat}%",
                    rf"\b{pct_pat}%\s+overall\s+missing\b",
                    rf"\b{pct_pat}%\s+of\s+the\s+(?:entire\s+|full\s+)?(?:dataset|database)\s+(?:is|are)\s+missing\b",
                )
                for pat in pct_mislabel_patterns:
                    if re.search(pat, lower):
                        violations.append(
                            f"Presents field-specific missing percentage ({col_pct:.2f}% for {col_label}) "
                            "as an overall missing percentage or percentage of valid rows."
                        )
                        break

    # Missing cells vs missing rows confusion
    for cell_count, scope_tag in (
        (full_s200_cells, "full-dataset"),
        (sel_s200_cells, "selected-scope"),
    ):
        if cell_count and full_rows_with_200 is not None and cell_count != full_rows_with_200:
            np = _num_pattern(cell_count)
            if re.search(
                rf"\b(?:missing\s+{np}\s+rows|{np}\s+missing\s+rows|{np}\s+rows\s+(?:marked|tagged|with|containing)\s+(?:as\s+)?-200)\b",
                lower,
            ):
                violations.append(
                    f"Confuses {scope_tag} missing cells ({cell_count:,} cells marked -200) with "
                    f"missing rows (actual rows containing >=1 -200: {full_rows_with_200:,})."
                )

    if (
        full_rows_with_200
        and full_rows_with_200 != full_s200_cells
        and full_rows_with_200 != sel_s200_cells
    ):
        np_rows = _num_pattern(full_rows_with_200)
        if re.search(
            rf"\b(?:{np_rows}\s+missing\s+cells|{np_rows}\s+cells\s+(?:marked|tagged)\s+(?:as\s+)?-200)\b",
            lower,
        ):
            violations.append(
                f"Confuses rows containing -200 ({full_rows_with_200:,} rows) with missing cells "
                f"(full-dataset missing cells: {full_s200_cells:,})."
            )

    # 7. Incorrect user-request interpretation & claims that rows/preview rows were excluded from the DB (Fix 3 & 4)
    exclusion_misclaim_patterns = (
        r"\buser\s+(?:also\s+)?requested\s+(?:to\s+)?exclude\b",
        r"\brequested\s+to\s+exclude\s+(?:the\s+)?rows\b",
        r"\b(?:exclude|excluding|excluded)\s+rows\s+containing\s+(?:the\s+)?-200\b",
        r"\b(?:preview|sample|missing|-200)\s+rows\s+(?:were|are)\s+(?:excluded|removed|deleted)\s+from\s+the\s+(?:database|dataset)\b",
        r"\brows\s+(?:were|are)\s+(?:excluded|removed|deleted)\s+from\s+the\s+(?:database|dataset)\b",
    )
    for pat in exclusion_misclaim_patterns:
        if re.search(pat, lower):
            violations.append(
                "Incorrectly states that rows containing -200 or preview rows were excluded from "
                "the database or that the user requested row exclusion. Raw records are preserved "
                "intact; -200 is excluded only from valid statistical calculations."
            )
            break

    return violations


def _sanitize_qualitative_narrative(
    raw_text: str,
    verified_metrics: dict[str, Any],
    *,
    max_paragraphs: int = 3,
) -> str:
    """Keep clean, non-repetitive, factually valid qualitative prose from local Ollama output."""
    if not raw_text or not raw_text.strip():
        return ""

    # Strip echoed tool-call JSON blocks and pseudo-call wrappers produced by small local models.
    cleaned = re.sub(r"```[\s\S]*?```", "", raw_text)
    cleaned = re.sub(
        r"^\s*\*\*(?:Function Call|Result|Tool Call|Tool Output):\*\*\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE,
    )

    kept_lines: list[str] = []
    seen_normalized: set[str] = set()

    for paragraph in re.split(r"\n\s*\n", cleaned.strip()):
        cleaned_para = paragraph.strip()
        if not cleaned_para:
            continue
        # Drop stray horizontal rules, raw markdown tables, nested section headers, and raw JSON lines
        if (
            cleaned_para == "---"
            or cleaned_para.startswith("| ")
            or cleaned_para.startswith("#")
            or cleaned_para.startswith("{")
            or cleaned_para.startswith("- **")
        ):
            continue
        # Drop truncated trailing fragment lines
        if cleaned_para.endswith(("`", ":", "/")) and len(cleaned_para) < 120:
            continue

        # Validate paragraph-by-paragraph against dynamic MCP checks
        if find_factual_violations(cleaned_para, verified_metrics):
            sentences = re.split(r"(?<=[.!?])\s+", cleaned_para)
            safe_sentences: list[str] = []
            for sent in sentences:
                s = sent.strip()
                if not s or find_factual_violations(s, verified_metrics):
                    continue
                norm = re.sub(r"\s+", " ", s.lower())
                if norm not in seen_normalized:
                    seen_normalized.add(norm)
                    safe_sentences.append(s)
            if safe_sentences:
                kept_lines.append(" ".join(safe_sentences))
        else:
            norm_para = re.sub(r"\s+", " ", cleaned_para.lower())
            if norm_para in seen_normalized:
                continue
            seen_normalized.add(norm_para)
            kept_lines.append(cleaned_para)

        if len(kept_lines) >= max_paragraphs:
            break

    return "\n\n".join(kept_lines).strip()


def _extract_verified_metrics(
    mcp_calls: list[dict[str, Any]],
    selected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Extract authoritative structured figures for BOTH full-dataset and selected-field scopes."""
    is_subset = _is_subset_columns(selected_columns)
    all_col_count = len(MEASUREMENT_COLUMNS)

    metrics: dict[str, Any] = {
        "schema": None,
        "records": None,
        "measurement_summary": None,
        "full_dataset_measurement_summary": None,
        "missing_value_analysis": None,
        "full_dataset_missing_value_analysis": None,
        "data_quality_samples": None,
        "is_subset_scope": is_subset,
        "selected_columns": list(selected_columns) if selected_columns else list(MEASUREMENT_COLUMNS),
        "scope_label": (
            f"Selected Fields ({len(selected_columns)} of {all_col_count})"
            if is_subset and selected_columns
            else f"Full Dataset (All {all_col_count} Fields)"
        ),
        "tools_invoked": [],
    }

    for call in mcp_calls:
        tool_name = call.get("tool_name", "")
        if tool_name and tool_name not in metrics["tools_invoked"]:
            metrics["tools_invoked"].append(tool_name)
        parsed = call.get("parsed_response")
        if not isinstance(parsed, dict) or parsed.get("status") != "ok":
            continue

        if tool_name == "inspect_environmental_database_schema":
            metrics["schema"] = parsed
        elif tool_name == "get_air_quality_records":
            metrics["records"] = parsed
        elif tool_name == "get_data_quality_sample_records":
            metrics["data_quality_samples"] = parsed
        elif tool_name == "get_measurement_summary":
            returned_cols = (parsed.get("filters") or {}).get("columns") or []
            if len(returned_cols) == all_col_count:
                metrics["full_dataset_measurement_summary"] = parsed
                if not is_subset:
                    metrics["measurement_summary"] = parsed
            else:
                metrics["measurement_summary"] = parsed
        elif tool_name == "get_missing_value_analysis":
            cols_analyzed = int(parsed.get("columns_analyzed") or 0)
            if cols_analyzed == all_col_count:
                metrics["full_dataset_missing_value_analysis"] = parsed
                if not is_subset:
                    metrics["missing_value_analysis"] = parsed
            else:
                metrics["missing_value_analysis"] = parsed

    # Fallbacks when only one scope was queried
    if metrics["measurement_summary"] is None:
        metrics["measurement_summary"] = metrics["full_dataset_measurement_summary"]
    if metrics["full_dataset_measurement_summary"] is None and not is_subset:
        metrics["full_dataset_measurement_summary"] = metrics["measurement_summary"]
    if metrics["missing_value_analysis"] is None:
        metrics["missing_value_analysis"] = metrics["full_dataset_missing_value_analysis"]
    if metrics["full_dataset_missing_value_analysis"] is None and not is_subset:
        metrics["full_dataset_missing_value_analysis"] = metrics["missing_value_analysis"]

    return metrics


def _ensure_dual_scope_mcp_data(
    *,
    mcp_client: EnvironmentalMCPClient,
    recorder: MCPExecutionRecorder,
    start_date: str | None,
    end_date: str | None,
    selected_columns: list[str] | None,
    record_limit: int,
    invoker_prefix: str = "MCP scope audit",
) -> dict[str, Any]:
    """Ensure both full-dataset (13-field) and selected-field MCP metrics are retrieved via MCP."""
    metrics = _extract_verified_metrics(recorder.to_dicts(), selected_columns)
    cols_csv = ",".join(selected_columns) if selected_columns else ""
    start_str = start_date or ""
    end_str = end_date or ""

    if metrics["schema"] is None:
        mcp_client.invoke_tool(
            "inspect_environmental_database_schema",
            {},
            recorder=recorder,
            invoked_by=f"Database Exploration Agent ({invoker_prefix})",
        )
    if metrics["records"] is None:
        mcp_client.invoke_tool(
            "get_air_quality_records",
            {
                "start_date": start_str,
                "end_date": end_str,
                "columns": cols_csv,
                "limit": record_limit,
            },
            recorder=recorder,
            invoked_by=f"Database Exploration Agent ({invoker_prefix})",
        )
    if metrics["measurement_summary"] is None:
        mcp_client.invoke_tool(
            "get_measurement_summary",
            {"start_date": start_str, "end_date": end_str, "columns": cols_csv},
            recorder=recorder,
            invoked_by=f"Database Exploration Agent ({invoker_prefix})",
        )
    if metrics["full_dataset_measurement_summary"] is None:
        mcp_client.invoke_tool(
            "get_measurement_summary",
            {"start_date": start_str, "end_date": end_str, "columns": ""},
            recorder=recorder,
            invoked_by="Database Exploration Agent (full 13-field MCP baseline)",
        )
    if metrics["missing_value_analysis"] is None:
        mcp_client.invoke_tool(
            "get_missing_value_analysis",
            {"start_date": start_str, "end_date": end_str, "columns": cols_csv},
            recorder=recorder,
            invoked_by=f"Data Quality Analysis Agent ({invoker_prefix})",
        )
    if metrics["full_dataset_missing_value_analysis"] is None:
        mcp_client.invoke_tool(
            "get_missing_value_analysis",
            {"start_date": start_str, "end_date": end_str, "columns": ""},
            recorder=recorder,
            invoked_by="Data Quality Analysis Agent (full 13-field MCP baseline)",
        )
    if metrics["data_quality_samples"] is None:
        mcp_client.invoke_tool(
            "get_data_quality_sample_records",
            {"start_date": start_str, "end_date": end_str, "limit": min(5, record_limit)},
            recorder=recorder,
            invoked_by=f"Data Quality Analysis Agent ({invoker_prefix})",
        )

    return _extract_verified_metrics(recorder.to_dicts(), selected_columns)


def _format_exploration_output(
    metrics: dict[str, Any],
    agent_narrative: str,
) -> str:
    """Compose Agent 1's clean, non-blank, MCP-grounded exploration summary."""
    schema = metrics.get("schema") or {}
    meta = schema.get("dataset_metadata") or {}
    date_range = (metrics.get("measurement_summary") or schema).get("date_range") or {}
    selected_summary = metrics.get("measurement_summary") or {}
    full_summary = metrics.get("full_dataset_measurement_summary") or selected_summary
    records = metrics.get("records") or {}
    is_subset = bool(metrics.get("is_subset_scope"))

    lines: list[str] = []
    lines.append(
        f"**Dataset Source:** {meta.get('dataset_name', 'UCI Machine Learning Repository Air Quality Dataset')} "
        f"(UCI Repository ID `{meta.get('uci_repository_id', '360')}`, DOI `{meta.get('doi', '10.24432/C59K5F')}`, "
        f"License: {meta.get('license', 'CC BY 4.0')}). All raw measurement records—including values marked "
        f"`{schema.get('missing_value_sentinel', -200.0)}`—are preserved unmodified in read-only SQLite; "
        f"`{schema.get('missing_value_sentinel', -200.0)}` is excluded only when computing valid statistical summaries."
    )
    lines.append(
        f"**Active Exploration Scope:** `{metrics.get('scope_label')}` across "
        f"`{selected_summary.get('total_rows', schema.get('total_records', 0)):,}` hourly records "
        f"(`{date_range.get('start', 'N/A')}` to `{date_range.get('end', 'N/A')}`)."
    )

    # Full-scope valid statistical highlights directly from MCP measurement summary
    summaries_list = selected_summary.get("summaries") or []
    if summaries_list:
        highlights = []
        for item in summaries_list:
            highlights.append(
                f"- **{item['column_name']} (`{item['source_header']}`, {item['unit']}):** "
                f"mean `{item['mean_valid']}`, min `{item['min_valid']}`, max `{item['max_valid']}` "
                f"(valid: `{item['valid_count']:,}`, marked `-200`: `{item['sentinel_200_count']:,}` / `{item['missing_percentage']:.2f}%`)"
            )
        scope_heading = (
            f"Valid Statistics for Selected Scope ({len(summaries_list)} of {len(MEASUREMENT_COLUMNS)} Fields, "
            f"{selected_summary.get('total_rows', 0):,} Rows, `-200` Excluded):"
            if is_subset
            else f"Valid Statistics for Full Dataset (All {len(summaries_list)} Fields, "
            f"{selected_summary.get('total_rows', 0):,} Rows, `-200` Excluded):"
        )
        lines.append(f"**{scope_heading}**\n" + "\n".join(highlights))

    # Also surface full-dataset meteorological averages (e.g., Temperature & RH) from full 13-field MCP call
    if is_subset and isinstance(full_summary, dict):
        full_by_col = {s["column_name"]: s for s in full_summary.get("summaries", [])}
        extra_notes = []
        for meteo_col, label in (
            ("temperature_c", "Full-dataset Temperature (`T`) mean"),
            ("relative_humidity_pct", "Full-dataset Relative Humidity (`RH`) mean"),
        ):
            if meteo_col in full_by_col:
                item = full_by_col[meteo_col]
                extra_notes.append(
                    f"{label}: `{item['mean_valid']} {item['unit']}` "
                    f"(valid `{item['valid_count']:,}` of `{item['total_rows']:,}`, `-200` excluded)"
                )
        if extra_notes:
            lines.append("**Full-Dataset Meteorological Reference (MCP 13-Field Summary):** " + "; ".join(extra_notes) + ".")

    if isinstance(records, dict) and records.get("returned_count"):
        lines.append(
            f"**Preview Sample Records Retrieved:** `{records.get('returned_count')}` displayed rows out of "
            f"`{records.get('total_matching_rows', 0):,}` matching records (illustrative preview only; "
            "all averages above come from the full query scope via MCP `get_measurement_summary`, not the preview rows)."
        )

    clean_narrative = _sanitize_qualitative_narrative(agent_narrative, metrics)
    if clean_narrative:
        lines.append(f"**Analyst Commentary (Local Ollama):**\n{clean_narrative}")

    return "\n\n".join(lines).strip()


def _format_data_quality_output(
    metrics: dict[str, Any],
    agent_narrative: str,
) -> str:
    """Compose Agent 2's clean, non-blank, dual-scope MCP-grounded data-quality audit."""
    full_missing = metrics.get("full_dataset_missing_value_analysis") or {}
    selected_missing = metrics.get("missing_value_analysis") or full_missing
    samples = metrics.get("data_quality_samples") or {}
    is_subset = bool(metrics.get("is_subset_scope"))

    lines: list[str] = []
    lines.append(
        "**Dataset Identity & Sentinel Convention:** This audit evaluates the **UCI Machine Learning "
        "Repository Air Quality dataset**, where `-200` is the documented missing-value sentinel "
        "(and not a valid physical measurement or a separate dataset name). All raw `-200` values "
        "remain preserved untouched in the read-only SQLite database."
    )

    if isinstance(full_missing, dict) and full_missing.get("total_rows") is not None:
        lines.append(
            f"**Full-Dataset Audit (All {full_missing.get('columns_analyzed', len(MEASUREMENT_COLUMNS))} Measurement Fields — "
            f"{full_missing.get('total_rows', 0):,} Hourly Records):**\n"
            f"- Total measurement cells: `{full_missing.get('total_measurement_cells', 0):,}`\n"
            f"- Cells marked `-200`: `{full_missing.get('total_sentinel_200_cells', 0):,}` "
            f"(`{full_missing.get('overall_missing_cell_percentage', 0.0):.2f}%` overall missing)\n"
            f"- SQL `NULL` cells: `{full_missing.get('total_null_cells', 0):,}`\n"
            f"- Completely valid rows (zero `-200` across all {full_missing.get('columns_analyzed', 13)} fields): "
            f"`{full_missing.get('complete_rows', 0):,}` (`{full_missing.get('complete_rows_percentage', 0.0):.2f}%`)\n"
            f"- Rows containing at least one `-200`: `{full_missing.get('rows_with_sentinel_200', 0):,}` "
            f"(`{full_missing.get('rows_with_sentinel_200_percentage', 0.0):.2f}%`)"
        )

    if is_subset and isinstance(selected_missing, dict) and selected_missing.get("total_rows") is not None:
        sel_cols = ", ".join(f"`{c}`" for c in (selected_missing.get("filters") or {}).get("columns", []))
        lines.append(
            f"**Selected-Field Audit ({selected_missing.get('columns_analyzed', 0)} of {len(MEASUREMENT_COLUMNS)} Fields: {sel_cols} — "
            f"{selected_missing.get('total_rows', 0):,} Hourly Records):**\n"
            f"- Measurement cells in selected scope: `{selected_missing.get('total_measurement_cells', 0):,}`\n"
            f"- Cells marked `-200` in selected scope: `{selected_missing.get('total_sentinel_200_cells', 0):,}` "
            f"(`{selected_missing.get('overall_missing_cell_percentage', 0.0):.2f}%` missing within selected fields)\n"
            f"- SQL `NULL` cells in selected scope: `{selected_missing.get('total_null_cells', 0):,}`\n"
            f"- Rows with zero `-200` across selected fields: `{selected_missing.get('complete_rows', 0):,}` "
            f"(`{selected_missing.get('complete_rows_percentage', 0.0):.2f}%`) | "
            f"Rows with >=1 `-200` in selected fields: `{selected_missing.get('rows_with_sentinel_200', 0):,}` "
            f"(`{selected_missing.get('rows_with_sentinel_200_percentage', 0.0):.2f}%`)"
        )

    breakdown = (selected_missing if is_subset else full_missing).get("column_breakdown") or []
    if breakdown:
        scope_rows = int((selected_missing if is_subset else full_missing).get("total_rows") or 0)
        field_details = [
            f"- **{c['source_header']} (`{c['column_name']}`):** contains `{c['sentinel_200_count']:,}` "
            f"measurements marked `-200`, representing `{c['missing_percentage']:.2f}%` of the "
            f"`{scope_rows:,}` records (`{c['valid_count']:,}` valid measurements)."
            for c in breakdown[:5]
        ]
        lines.append(
            "**Per-Field Missing Measurements (Field-Specific Cell Counts, Not Dataset-Wide Missing Rows):**\n"
            + "\n".join(field_details)
        )

    sentinel_examples = samples.get("records_with_sentinel_200") or []
    valid_examples = samples.get("complete_valid_sample_records") or []
    if sentinel_examples or valid_examples:
        sample_notes: list[str] = []
        if sentinel_examples:
            ex = sentinel_examples[0]
            sample_notes.append(
                f"Retrieved `{len(sentinel_examples)}` preview records containing `-200` "
                f"(e.g., `id={ex.get('id')}` at `{ex.get('recorded_at')}`, with `-200` in "
                f"`{', '.join(ex.get('sentinel_200_columns', []))}`)"
            )
        if valid_examples:
            vx = valid_examples[0]
            sample_notes.append(
                f"and `{len(valid_examples)}` complete valid preview rows "
                f"(e.g., `id={vx.get('id')}` at `{vx.get('recorded_at')}`)"
            )
        lines.append(
            "**Displayed Preview Samples (Not Full-Dataset Counts):** "
            + " ".join(sample_notes)
            + f". These small preview samples are strictly illustrative and do NOT represent the "
            f"`{full_missing.get('complete_rows', 0):,}` complete rows across the full "
            f"`{full_missing.get('total_rows', 0):,}`-record database."
        )

    clean_narrative = _sanitize_qualitative_narrative(agent_narrative, metrics)
    if clean_narrative:
        lines.append(f"**Data-Quality Analyst Commentary (Local Ollama):**\n{clean_narrative}")

    return "\n\n".join(lines).strip()


def _format_grounded_report_fallback(
    metrics: dict[str, Any],
    agent_narrative: str,
) -> str:
    """Assemble a strictly MCP-verified 5-section report preserving clean qualitative LLM prose."""
    schema = metrics.get("schema") or {}
    meta = schema.get("dataset_metadata") or {}
    selected_summary = metrics.get("measurement_summary") or {}
    full_summary = metrics.get("full_dataset_measurement_summary") or selected_summary
    selected_missing = metrics.get("missing_value_analysis") or {}
    full_missing = metrics.get("full_dataset_missing_value_analysis") or selected_missing
    records = metrics.get("records") or {}
    samples = metrics.get("data_quality_samples") or {}
    is_subset = bool(metrics.get("is_subset_scope"))
    date_range = (selected_summary or schema).get("date_range") or {}

    total_rows = int(full_missing.get("total_rows") or schema.get("total_records") or 0)
    full_cols = int(full_missing.get("columns_analyzed") or len(MEASUREMENT_COLUMNS))
    full_cells = int(full_missing.get("total_measurement_cells") or 0)
    full_s200 = int(full_missing.get("total_sentinel_200_cells") or 0)
    full_nulls = int(full_missing.get("total_null_cells") or 0)
    full_pct = float(full_missing.get("overall_missing_cell_percentage") or 0.0)
    full_complete = int(full_missing.get("complete_rows") or 0)
    full_complete_pct = float(full_missing.get("complete_rows_percentage") or 0.0)
    full_incomplete = int(full_missing.get("rows_with_sentinel_200") or 0)
    full_incomplete_pct = float(full_missing.get("rows_with_sentinel_200_percentage") or 0.0)

    sections: list[str] = []

    # Section 1: Executive Summary
    exec_text = (
        f"## 1. Executive Summary\n\n"
        f"This environmental analysis evaluates authentic hourly monitoring records from the "
        f"**{meta.get('dataset_name', 'UCI Machine Learning Repository Air Quality Dataset')}** "
        f"(UCI ID `{meta.get('uci_repository_id', '360')}`, DOI `{meta.get('doi', '10.24432/C59K5F')}`), "
        f"covering `{total_rows:,}` hourly observations from `{date_range.get('start', 'N/A')}` to "
        f"`{date_range.get('end', 'N/A')}`. Missing measurements in this dataset are encoded with the "
        f"documented `-200` sentinel value (zero SQL `NULL` cells) and are excluded from all statistical "
        f"averages and ranges. Across all `{full_cols}` measurement fields (`{full_cells:,}` cells), "
        f"`{full_s200:,}` cells (`{full_pct:.2f}%`) are marked `-200`, leaving `{full_complete:,}` "
        f"completely valid rows (`{full_complete_pct:.2f}%`) and `{full_incomplete:,}` rows "
        f"(`{full_incomplete_pct:.2f}%`) containing at least one `-200` sentinel."
    )
    if is_subset and isinstance(selected_missing, dict):
        exec_text += (
            f" Within the user-selected `{selected_missing.get('columns_analyzed', 0)}`-field subset "
            f"(`{selected_missing.get('total_measurement_cells', 0):,}` cells), "
            f"`{selected_missing.get('total_sentinel_200_cells', 0):,}` cells "
            f"(`{selected_missing.get('overall_missing_cell_percentage', 0.0):.2f}%`) are marked `-200`."
        )
    sections.append(exec_text)

    # Section 2: Environmental Dataset & Retrieved Measurement Findings
    summary_lines = []
    for item in (selected_summary.get("summaries") or []):
        summary_lines.append(
            f"- **{item['column_name']} (`{item['source_header']}`, {item['unit']}):** "
            f"valid mean `{item['mean_valid']}`, valid range `{item['min_valid']}` to `{item['max_valid']}` "
            f"across `{item['valid_count']:,}` valid observations (`{item['sentinel_200_count']:,}` marked `-200`, "
            f"`{item['missing_percentage']:.2f}%` missing)."
        )
    meteo_note = ""
    if isinstance(full_summary, dict):
        full_by_col = {s["column_name"]: s for s in full_summary.get("summaries", [])}
        meteo_parts = []
        if "temperature_c" in full_by_col:
            t_item = full_by_col["temperature_c"]
            meteo_parts.append(
                f"full-dataset Temperature (`T`) mean `{t_item['mean_valid']} {t_item['unit']}` "
                f"(valid range `{t_item['min_valid']}` to `{t_item['max_valid']} {t_item['unit']}`)"
            )
        if "relative_humidity_pct" in full_by_col:
            rh_item = full_by_col["relative_humidity_pct"]
            meteo_parts.append(
                f"full-dataset Relative Humidity (`RH`) mean `{rh_item['mean_valid']} {rh_item['unit']}` "
                f"(valid range `{rh_item['min_valid']}` to `{rh_item['max_valid']} {rh_item['unit']}`)"
            )
        if meteo_parts:
            meteo_note = (
                "\n\nFull-dataset meteorological baselines (MCP 13-field summary, `-200` excluded): "
                + "; ".join(meteo_parts)
                + "."
            )
    preview_note = ""
    if isinstance(records, dict) and records.get("returned_count"):
        preview_note = (
            f" Note: The `{records.get('returned_count')}` sample records retrieved by "
            "`get_air_quality_records` serve strictly as a row-level display preview and are NOT "
            "used to compute dataset averages."
        )
    sections.append(
        "## 2. Environmental Dataset & Retrieved Measurement Findings\n\n"
        f"All measurements below were retrieved directly via FastMCP `get_measurement_summary` "
        f"over `{selected_summary.get('total_rows', total_rows):,}` hourly records with `-200` excluded:\n\n"
        + "\n".join(summary_lines)
        + meteo_note
        + preview_note
    )

    # Section 3: Data Quality & -200 Missing-Value Assessment
    dq_block = (
        "## 3. Data Quality & -200 Missing-Value Assessment\n\n"
        f"- **Full-Dataset Scope (All {full_cols} Fields, {total_rows:,} Records):** "
        f"`{full_s200:,}` of `{full_cells:,}` measurement cells (`{full_pct:.2f}%`) are marked `-200`, "
        f"with `{full_nulls:,}` SQL `NULL` cells. At the row level, `{full_complete:,}` rows "
        f"(`{full_complete_pct:.2f}%`) are completely valid across all {full_cols} fields, while "
        f"`{full_incomplete:,}` rows (`{full_incomplete_pct:.2f}%`) contain at least one `-200` value.\n"
    )
    if is_subset and isinstance(selected_missing, dict):
        dq_block += (
            f"- **Selected-Field Scope ({selected_missing.get('columns_analyzed', 0)} of {full_cols} Fields, "
            f"{selected_missing.get('total_rows', total_rows):,} Records):** "
            f"`{selected_missing.get('total_sentinel_200_cells', 0):,}` of "
            f"`{selected_missing.get('total_measurement_cells', 0):,}` measurement cells "
            f"(`{selected_missing.get('overall_missing_cell_percentage', 0.0):.2f}%`) are marked `-200`, "
            f"with `{selected_missing.get('total_null_cells', 0):,}` SQL `NULL` cells.\n"
        )
    active_col_breakdown = (selected_missing if is_subset else full_missing).get("column_breakdown") or []
    if active_col_breakdown:
        per_field_notes = "; ".join(
            f"{c['source_header']} contains `{c['sentinel_200_count']:,}` measurements marked `-200` "
            f"(`{c['missing_percentage']:.2f}%` of `{total_rows:,}` records)"
            for c in active_col_breakdown[:5]
        )
        dq_block += (
            f"- **Field-Specific Missing Measurements (Cell Counts per Field, Distinct from Missing Rows):** "
            f"{per_field_notes}.\n"
        )
    sentinel_examples = samples.get("records_with_sentinel_200") or []
    if sentinel_examples:
        ex = sentinel_examples[0]
        dq_block += (
            f"- **Illustrative `-200` Record (Preview Sample):** `id={ex.get('id')}` at "
            f"`{ex.get('recorded_at')}` contains `-200` in `{', '.join(ex.get('sentinel_200_columns', []))}`, "
            "confirming raw records are preserved untouched while `-200` is excluded only from valid statistics."
        )
    sections.append(dq_block)

    # Section 4: Conclusions Supported by the Available Data
    active_breakdown = (selected_missing if is_subset else full_missing).get("column_breakdown") or []
    high_comp = [c for c in active_breakdown if float(c.get("completeness_percentage", 0)) >= 90.0]
    low_comp = [c for c in active_breakdown if float(c.get("missing_percentage", 0)) >= 15.0]
    supported_lines = []
    if high_comp:
        supported_lines.append(
            "- **High-completeness measurements (>=90% valid):** "
            + ", ".join(
                f"`{c['column_name']}` (`{c['completeness_percentage']:.2f}%` valid)"
                for c in high_comp
            )
            + " provide strong coverage for valid-only summary statistics."
        )
    if low_comp:
        supported_lines.append(
            "- **Severely or moderately incomplete reference analyzers (>=15% `-200`):** "
            + ", ".join(
                f"`{c['column_name']}` (`{c['missing_percentage']:.2f}%` missing)"
                for c in low_comp
            )
            + " require explicit missing-data caveats before drawing long-term trend conclusions."
        )
    supported_lines.append(
        "- Excluding `-200` before computing `min`, `max`, and `mean` prevents severe downward "
        "statistical distortion while preserving raw database integrity."
    )
    sections.append(
        "## 4. Conclusions Supported by the Available Data\n\n" + "\n".join(supported_lines)
    )

    # Section 5: Limitations & Unsupported Claims to Avoid
    lim_lines = [
        "- **Do not generalize preview samples to the full dataset:** Displayed sample rows "
        "(such as the first 5 hourly observations) reflect only a narrow time window and cannot "
        "replace full-scope MCP averages or complete-row counts.",
        "- **Do not mix selected-field and full-dataset missing percentages:** Selecting a subset "
        "heavily weighted toward sparse reference analyzers yields a different cell-level missing "
        "percentage than auditing all 13 fields together.",
        "- **Do not impute or fabricate missing sensor readings:** Periods where analyzers logged "
        "`-200` (especially `nmhc_gt`) cannot support continuous year-round trend claims without "
        "external validation.",
    ]
    clean_qualitative = _sanitize_qualitative_narrative(agent_narrative, metrics)
    if clean_qualitative:
        lim_lines.append(f"\n**Additional Qualitative Synthesis (Local Ollama):**\n{clean_qualitative}")
    sections.append(
        "## 5. Data-Quality Limitations & Unsupported Claims to Avoid\n\n" + "\n".join(lim_lines)
    )

    return "\n\n".join(sections).strip()


def _make_exploration_guardrail(
    recorder: MCPExecutionRecorder,
    mcp_client: EnvironmentalMCPClient,
    *,
    start_date: str | None,
    end_date: str | None,
    selected_columns: list[str] | None,
    record_limit: int,
) -> Callable[[Any], tuple[bool, Any]]:
    """Ensure Agent 1 calls real MCP tools, retrieves dual-scope baselines, and avoids sample errors."""
    attempts = {"count": 0}

    def guardrail(task_output):
        attempts["count"] += 1
        text = (getattr(task_output, "raw", str(task_output)) or "").strip()
        called_ok = {
            entry.tool_name
            for entry in recorder.records
            if entry.invoked_by == "Database Exploration Agent" and entry.status == "ok"
        }
        missing_tools = [
            name
            for name in (
                "inspect_environmental_database_schema",
                "get_measurement_summary",
                "get_air_quality_records",
            )
            if name not in called_ok
        ]
        if missing_tools:
            return (
                False,
                f"You MUST invoke these MCP tools before finishing: {missing_tools}. "
                "Call them now via your MCP tools and report valid statistics from "
                "get_measurement_summary (never average the preview sample rows).",
            )

        # Ensure full 13-field baseline summary is also fetched via real MCP when a subset is active
        metrics = _extract_verified_metrics(recorder.to_dicts(), selected_columns)
        if metrics["full_dataset_measurement_summary"] is None:
            mcp_client.invoke_tool(
                "get_measurement_summary",
                {
                    "start_date": start_date or "",
                    "end_date": end_date or "",
                    "columns": "",
                },
                recorder=recorder,
                invoked_by="Database Exploration Agent (full 13-field MCP baseline)",
            )
            metrics = _extract_verified_metrics(recorder.to_dicts(), selected_columns)

        violations = find_factual_violations(text, metrics)
        if violations and attempts["count"] == 1:
            return (
                False,
                "Fix these factual issues using exact MCP results before finishing: "
                + " | ".join(violations),
            )

        grounded = _format_exploration_output(metrics, text)
        return (True, grounded)

    return guardrail


def _make_data_quality_guardrail(
    recorder: MCPExecutionRecorder,
    mcp_client: EnvironmentalMCPClient,
    *,
    start_date: str | None,
    end_date: str | None,
    selected_columns: list[str] | None,
    record_limit: int,
) -> Callable[[Any], tuple[bool, Any]]:
    """Ensure Agent 2 audits both full-dataset (13 fields) and selected-field scopes accurately via MCP."""
    attempts = {"count": 0}
    cols_csv = ",".join(selected_columns) if selected_columns else ""

    def guardrail(task_output):
        attempts["count"] += 1
        text = (getattr(task_output, "raw", str(task_output)) or "").strip()
        called_ok = {
            entry.tool_name
            for entry in recorder.records
            if entry.invoked_by == "Data Quality Analysis Agent" and entry.status == "ok"
        }
        missing_tools = [
            name
            for name in ("get_missing_value_analysis", "get_data_quality_sample_records")
            if name not in called_ok
        ]

        if missing_tools and attempts["count"] == 1:
            return (
                False,
                f"Call your MCP tools {missing_tools} now to obtain exact -200 counts, "
                "SQL NULL counts, complete vs incomplete row counts, and illustrative preview samples.",
            )

        # Ensure both selected-field and full-dataset (13-field) missing analyses exist via real MCP
        metrics = _ensure_dual_scope_mcp_data(
            mcp_client=mcp_client,
            recorder=recorder,
            start_date=start_date,
            end_date=end_date,
            selected_columns=selected_columns,
            record_limit=record_limit,
            invoker_prefix="MCP audit",
        )

        violations = find_factual_violations(text, metrics)
        if violations and attempts["count"] == 1:
            return (
                False,
                "Fix these factual issues using the exact MCP results: "
                + " | ".join(violations),
            )

        grounded = _format_data_quality_output(metrics, text)
        return (True, grounded)

    return guardrail


def _make_report_guardrail(
    recorder: MCPExecutionRecorder,
    selected_columns: list[str] | None,
) -> Callable[[Any], tuple[bool, Any]]:
    """Ensure Agent 3's final report has zero unsupported quantitative claims or scope confusion."""
    attempts = {"count": 0}

    def guardrail(task_output):
        attempts["count"] += 1
        text = (getattr(task_output, "raw", str(task_output)) or "").strip()
        metrics = _extract_verified_metrics(recorder.to_dicts(), selected_columns)
        full_missing = metrics.get("full_dataset_missing_value_analysis") or {}
        selected_missing = metrics.get("missing_value_analysis") or full_missing
        is_subset = bool(metrics.get("is_subset_scope"))

        violations = find_factual_violations(text, metrics)

        # Verify required grounded numbers are actually present in the report
        full_rows = int(full_missing.get("total_rows") or 0)
        full_complete = int(full_missing.get("complete_rows") or 0)
        full_s200 = int(full_missing.get("total_sentinel_200_cells") or 0)
        if full_s200 > 0 and "-200" not in text:
            violations.append("Report must explicitly discuss the -200 missing-value sentinel.")
        if full_rows > 0 and not _contains_number(text, full_rows):
            violations.append(f"Report must cite the verified total record count ({full_rows:,}).")
        if full_complete > 0 and not _contains_number(text, full_complete):
            violations.append(
                f"Report must cite the verified full-dataset complete-row count ({full_complete:,})."
            )
        if full_s200 > 0 and not _contains_number(text, full_s200):
            violations.append(
                f"Report must cite the verified full-dataset -200 cell count ({full_s200:,})."
            )
        if is_subset and isinstance(selected_missing, dict):
            sel_s200 = int(selected_missing.get("total_sentinel_200_cells") or 0)
            if sel_s200 > 0 and not _contains_number(text, sel_s200):
                violations.append(
                    f"Report must clearly separate and cite the selected-field -200 count ({sel_s200:,})."
                )

        if violations and attempts["count"] == 1:
            return (
                False,
                "Correct these issues in your final report using ONLY the verified upstream MCP figures: "
                + " | ".join(violations),
            )

        if violations:
            # On final attempt, build the strictly MCP-verified 5-section report while retaining
            # only validated qualitative observations from the local Ollama agent.
            return (True, _format_grounded_report_fallback(metrics, text))

        return (True, text)

    return guardrail


def inspect_database_via_mcp(
    *,
    db_path: str | Path | None = None,
    server_script: str | Path | None = None,
    timeout_seconds: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify FastMCP server connectivity and inspect database metadata via MCP."""
    mcp_client = EnvironmentalMCPClient(
        db_path=db_path,
        server_script=server_script,
        timeout_seconds=timeout_seconds,
    )
    discovered = mcp_client.list_tool_metadata()
    schema_record = mcp_client.invoke_tool(
        "inspect_environmental_database_schema",
        {},
        invoked_by="system_preflight",
    )
    parsed = schema_record.parsed_response
    if not isinstance(parsed, dict) or parsed.get("status") != "ok":
        message = (
            parsed.get("message", schema_record.raw_response)
            if isinstance(parsed, dict)
            else str(schema_record.raw_response)
        )
        raise DatabaseUnavailableError(
            f"Environmental database unavailable via MCP: {message}"
        )
    return parsed, discovered


def build_environmental_crew(
    *,
    user_request: str,
    cfg: AppConfig,
    mcp_client: EnvironmentalMCPClient,
    recorder: MCPExecutionRecorder,
    start_date: str | None = None,
    end_date: str | None = None,
    columns: list[str] | None = None,
    record_limit: int = 10,
    verbose: bool = False,
) -> tuple[Crew, Task, Task, Task, list[dict[str, Any]]]:
    """Assemble the three specialized CrewAI agents and sequential tasks."""
    validated_start, validated_end = EnvironmentalDatabase.validate_date_range(
        start_date, end_date
    )
    validated_columns = EnvironmentalDatabase.validate_columns(columns) if columns else []
    validated_limit = EnvironmentalDatabase.validate_limit(record_limit, max_limit=50)

    discovered_meta = mcp_client.list_tool_metadata()
    exploration_tools = build_crewai_mcp_tools(
        mcp_client,
        recorder=recorder,
        allowed_tool_names=set(EXPLORATION_TOOL_NAMES),
        invoked_by="Database Exploration Agent",
    )
    data_quality_tools = build_crewai_mcp_tools(
        mcp_client,
        recorder=recorder,
        allowed_tool_names=set(DATA_QUALITY_TOOL_NAMES),
        invoked_by="Data Quality Analysis Agent",
    )

    if not exploration_tools or not data_quality_tools:
        raise MCPConnectionError(
            "Required MCP tools were not discovered from the FastMCP server."
        )

    llm = build_local_ollama_llm(cfg, temperature=0.0)
    exploration_agent = create_database_exploration_agent(
        llm=llm,
        mcp_tools=exploration_tools,
        verbose=verbose,
    )
    data_quality_agent = create_data_quality_analysis_agent(
        llm=llm,
        mcp_tools=data_quality_tools,
        verbose=verbose,
    )
    report_agent = create_report_generation_agent(
        llm=llm,
        verbose=verbose,
    )

    scope_desc, cols_csv = _format_scope_instructions(
        start_date=validated_start,
        end_date=validated_end,
        columns=validated_columns or None,
        record_limit=validated_limit,
    )
    effective_start = validated_start or ""
    effective_end = validated_end or ""

    exploration_task = Task(
        description=(
            f"Explore the UCI Machine Learning Repository Air Quality SQLite database via MCP:\n"
            f'User Request: "{user_request}"\n'
            f"Scope: {scope_desc}\n\n"
            "You MUST call ALL THREE of your MCP tools before writing your final answer:\n"
            "1. Call `inspect_environmental_database_schema` with {}.\n"
            f"2. Call `get_measurement_summary` with "
            f'{{"start_date": "{effective_start}", "end_date": "{effective_end}", "columns": "{cols_csv}"}}.\n'
            f"3. Call `get_air_quality_records` with "
            f'{{"start_date": "{effective_start}", "end_date": "{effective_end}", '
            f'"columns": "{cols_csv}", "limit": {validated_limit}}}.\n\n'
            "STRICT RULES:\n"
            "- The source is the UCI Machine Learning Repository Air Quality dataset "
            "(NEVER call it a 'Sentinel-200 dataset'; -200 is only its missing-value sentinel).\n"
            "- The user requested identifying missing values and evaluating data-quality limitations—"
            "NEVER say the user requested excluding rows containing -200 from the database. "
            "Clarify that raw records are preserved intact and -200 is excluded only from valid statistical calculations.\n"
            "- NEVER compute averages by averaging the small preview sample of rows returned by "
            "`get_air_quality_records`. Use ONLY `mean_valid`, `min_valid`, and `max_valid` from "
            "`get_measurement_summary` (which cover all rows in scope with -200 excluded).\n"
            "- Summarize key environmental measurement patterns concisely in plain prose."
        ),
        expected_output=(
            "A concise, factually accurate database exploration summary referencing the UCI "
            "Air Quality dataset, exact MCP measurement-summary statistics (with -200 excluded), "
            "and clearly distinguishing the small preview sample from full-scope statistics."
        ),
        agent=exploration_agent,
        guardrail=_make_exploration_guardrail(
            recorder,
            mcp_client,
            start_date=validated_start,
            end_date=validated_end,
            selected_columns=validated_columns or None,
            record_limit=validated_limit,
        ),
        guardrail_max_retries=2,
    )

    data_quality_task = Task(
        description=(
            f"Perform an environmental data-quality audit for the UCI Air Quality dataset:\n"
            f'User Request: "{user_request}"\n'
            f'Scope: start_date="{effective_start}", end_date="{effective_end}", columns="{cols_csv}"\n\n'
            "You MUST call BOTH of your MCP data-quality tools BEFORE writing your answer:\n"
            f"1. Call `get_missing_value_analysis` with "
            f'{{"start_date": "{effective_start}", "end_date": "{effective_end}", "columns": "{cols_csv}"}}.\n'
            f"2. Call `get_data_quality_sample_records` with "
            f'{{"start_date": "{effective_start}", "end_date": "{effective_end}", "limit": 5}}.\n\n'
            "CRITICAL RULES:\n"
            "- The dataset is the UCI Machine Learning Repository Air Quality dataset; -200 is "
            "strictly its documented missing-value sentinel (NEVER call it a 'Sentinel-200 dataset').\n"
            "- Clearly distinguish missing CELLS (per-field `-200` measurements or total `-200` cells) "
            "from ROWS containing at least one `-200`. NEVER state that a single field's `-200` count "
            "(e.g., CO(GT)) is a dataset-wide missing-row count.\n"
            "- NEVER confuse the 5 displayed preview sample records returned by "
            "`get_data_quality_sample_records` with the total complete rows in the full database.\n"
            "- Clearly distinguish full-dataset statistics from selected-field subset statistics.\n"
            "- Explain why -200 must be excluded from statistical calculations (while raw records remain preserved) "
            "and how missing sensor/analyzer readings affect analytical reliability."
        ),
        expected_output=(
            "A clear data-quality audit grounded strictly in MCP missing-value counts and "
            "percentages, distinguishing preview samples from full-dataset complete rows and "
            "explaining reliability limitations caused by -200 missing measurements."
        ),
        agent=data_quality_agent,
        context=[exploration_task],
        guardrail=_make_data_quality_guardrail(
            recorder,
            mcp_client,
            start_date=validated_start,
            end_date=validated_end,
            selected_columns=validated_columns or None,
            record_limit=validated_limit,
        ),
        guardrail_max_retries=2,
    )

    report_task = Task(
        description=(
            f'Write a concise, rigorous Environmental Analysis Report (under 650 words) answering: "{user_request}"\n\n'
            "Synthesize ONLY the verified MCP-backed findings provided by Agent 1 and Agent 2 in context.\n"
            "STRICT RULES:\n"
            "- Source name: UCI Machine Learning Repository Air Quality dataset (NEVER call it 'Sentinel-200 dataset').\n"
            "- Clearly separate Full-Dataset (all 13 fields) missing-value metrics from Selected-Field subset metrics.\n"
            "- Clearly distinguish missing cells from rows containing missing values; NEVER report a single field's "
            "missing count or percentage (such as CO(GT)) as dataset-wide missing rows or an overall missing percentage.\n"
            "- Raw records are preserved unmodified; NEVER claim rows containing -200 or preview rows were excluded from the database.\n"
            "- NEVER present preview sample counts (e.g., 5 displayed rows) as full-dataset complete row counts.\n"
            "- NEVER present manual sample averages (e.g., average of 5 sample temperatures) as overall dataset averages.\n"
            "- Copy every quantitative metric directly from the verified upstream MCP results without alteration.\n"
            "- Do NOT repeat identical sentences across sections.\n\n"
            "Complete ALL FIVE Markdown sections:\n"
            "## 1. Executive Summary\n"
            "## 2. Environmental Dataset & Retrieved Measurement Findings\n"
            "## 3. Data Quality & -200 Missing-Value Assessment\n"
            "## 4. Conclusions Supported by the Available Data\n"
            "## 5. Data-Quality Limitations & Unsupported Claims to Avoid"
        ),
        expected_output=(
            "A 5-section Markdown environmental analysis report with verified scope-specific "
            "statistics, zero sample-vs-dataset confusion, and clear reliability caveats."
        ),
        agent=report_agent,
        context=[exploration_task, data_quality_task],
        guardrail=_make_report_guardrail(recorder, validated_columns or None),
        guardrail_max_retries=2,
    )

    crew = Crew(
        agents=[exploration_agent, data_quality_agent, report_agent],
        tasks=[exploration_task, data_quality_task, report_task],
        process=Process.sequential,
        verbose=verbose,
    )
    return crew, exploration_task, data_quality_task, report_task, discovered_meta


def run_environmental_analysis(
    user_request: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    columns: list[str] | None = None,
    record_limit: int = 10,
    db_path: str | Path | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
    ollama_timeout_seconds: int | None = None,
    server_script: str | Path | None = None,
    verbose: bool = False,
) -> WorkflowResult:
    """Execute the full end-to-end 3-agent CrewAI + FastMCP + Ollama workflow."""
    if not user_request or not user_request.strip():
        raise WorkflowError("User analysis request must not be empty.")

    cfg = get_config(
        db_path=db_path,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        ollama_timeout_seconds=ollama_timeout_seconds,
    )

    validated_start, validated_end = EnvironmentalDatabase.validate_date_range(
        start_date, end_date
    )
    validated_columns = EnvironmentalDatabase.validate_columns(columns) if columns else []
    validated_limit = EnvironmentalDatabase.validate_limit(record_limit, max_limit=50)

    # 1. Verify FastMCP + SQLite connectivity (strictly through MCP).
    database_info, discovered_tools = inspect_database_via_mcp(
        db_path=cfg.db_path,
        server_script=server_script or cfg.mcp_server_script,
        timeout_seconds=cfg.mcp_call_timeout_seconds,
    )

    # 2. Verify local Ollama server and required model.
    ollama_health = check_ollama_health(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
    )
    if not ollama_health["ollama_running"] or not ollama_health["model_available"]:
        raise OllamaUnavailableError(
            f"{ollama_health['error']} {ollama_health['remediation'] or ''}".strip()
        )

    # 3. Build and run the sequential 3-agent CrewAI pipeline.
    recorder = MCPExecutionRecorder()
    mcp_client = EnvironmentalMCPClient(
        db_path=cfg.db_path,
        server_script=server_script or cfg.mcp_server_script,
        timeout_seconds=cfg.mcp_call_timeout_seconds,
    )

    started = time.perf_counter()
    crew, exploration_task, data_quality_task, report_task, discovered_meta = (
        build_environmental_crew(
            user_request=user_request.strip(),
            cfg=cfg,
            mcp_client=mcp_client,
            recorder=recorder,
            start_date=validated_start,
            end_date=validated_end,
            columns=validated_columns or None,
            record_limit=validated_limit,
            verbose=verbose,
        )
    )

    crew_output = crew.kickoff()

    # Ensure both selected-field and full 13-field MCP metrics are present in recorded evidence.
    verified_metrics = _ensure_dual_scope_mcp_data(
        mcp_client=mcp_client,
        recorder=recorder,
        start_date=validated_start,
        end_date=validated_end,
        selected_columns=validated_columns or None,
        record_limit=validated_limit,
        invoker_prefix="verification",
    )

    duration_seconds = round(time.perf_counter() - started, 2)

    exploration_text = (
        exploration_task.output.raw
        if exploration_task.output is not None and exploration_task.output.raw
        else ""
    )
    data_quality_text = (
        data_quality_task.output.raw
        if data_quality_task.output is not None and data_quality_task.output.raw
        else ""
    )
    report_text = (
        report_task.output.raw
        if report_task.output is not None and report_task.output.raw
        else (crew_output.raw if getattr(crew_output, "raw", None) else str(crew_output))
    )

    # Guarantee non-empty verified outputs even if an upstream output string was unexpectedly empty.
    if not exploration_text.strip():
        exploration_text = _format_exploration_output(verified_metrics, "")
    if not data_quality_text.strip():
        data_quality_text = _format_data_quality_output(verified_metrics, "")
    if not report_text.strip():
        report_text = _format_grounded_report_fallback(verified_metrics, "")

    mcp_calls = recorder.to_dicts()

    return WorkflowResult(
        user_request=user_request.strip(),
        start_date=validated_start,
        end_date=validated_end,
        selected_columns=validated_columns,
        record_limit=validated_limit,
        model=cfg.ollama_model,
        ollama_base_url=cfg.ollama_base_url,
        db_path=str(cfg.db_path),
        database_info=database_info,
        discovered_tools=discovered_meta or discovered_tools,
        exploration_output=exploration_text.strip(),
        data_quality_output=data_quality_text.strip(),
        report_output=report_text.strip(),
        mcp_tool_calls=mcp_calls,
        verified_metrics=verified_metrics,
        duration_seconds=duration_seconds,
    )


if __name__ == "__main__":
    sample_result = run_environmental_analysis(
        "Analyze air-quality measurements in the database, identify missing values "
        "marked -200, and generate an environmental analysis report.",
        columns=["co_gt", "nmhc_gt", "c6h6_gt", "no2_gt", "temperature_c"],
        record_limit=5,
        verbose=False,
    )
    print("\n=== MCP CALLS EXECUTED ===")
    print(json.dumps([c["tool_name"] for c in sample_result.mcp_tool_calls], indent=2))
    print("\n=== REPORT OUTPUT ===\n")
    print(sample_result.report_output)
