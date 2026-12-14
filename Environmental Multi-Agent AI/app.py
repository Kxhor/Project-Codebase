"""Streamlit web interface for the Environmental Multi-Agent AI System.

Architecture:
    Streamlit UI
        -> CrewAI Sequential Multi-Agent Pipeline (3 specialized agents)
        -> LangChain MultiServerMCPClient + CrewAI Tool Adapters
        -> FastMCP Server (stdio)
        -> Read-Only SQLite Database (shared_data/air_quality.db)
        -> Local Ollama Inference (qwen2.5:1.5b)
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from config import MEASUREMENT_COLUMNS, check_ollama_health, get_config
from crew_workflow import (
    DatabaseUnavailableError,
    OllamaUnavailableError,
    WorkflowError,
    WorkflowResult,
    inspect_database_via_mcp,
    run_environmental_analysis,
)
from database import ValidationError
from mcp_client import MCPConnectionError

DEFAULT_ANALYSIS_REQUEST = (
    "Analyze the air-quality measurements in the environmental database, "
    "identify missing values marked -200, evaluate data-quality limitations, "
    "and produce a comprehensive environmental analysis report."
)

PRESET_REQUESTS = [
    DEFAULT_ANALYSIS_REQUEST,
    "Inspect CO, NMHC, Benzene (C6H6), NO2, and Temperature measurements across the full monitoring period, quantify -200 missing values, and explain which conclusions are reliable.",
    "Analyze air-quality measurements and -200 sensor outages during March–May 2004 and summarize valid pollutant ranges and data-quality risks.",
    "Evaluate reference analyzer missingness (CO, NMHC, NOx, NO2) versus metal-oxide sensor completeness and generate a grounded reliability report.",
]

DEFAULT_SUBSET_COLUMNS = ["co_gt", "nmhc_gt", "c6h6_gt", "no2_gt", "temperature_c"]


def _load_system_status() -> dict[str, Any]:
    """Check FastMCP/SQLite status (via MCP) and local Ollama status."""
    cfg = get_config()
    ollama_status = check_ollama_health(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
    )
    db_status: dict[str, Any] = {
        "connected": False,
        "info": None,
        "discovered_tools": [],
        "error": None,
    }
    try:
        info, tools = inspect_database_via_mcp(
            db_path=cfg.db_path,
            server_script=cfg.mcp_server_script,
            timeout_seconds=cfg.mcp_call_timeout_seconds,
        )
        db_status["connected"] = True
        db_status["info"] = info
        db_status["discovered_tools"] = tools
    except (DatabaseUnavailableError, MCPConnectionError, Exception) as exc:
        db_status["error"] = str(exc)

    return {
        "config": cfg,
        "ollama": ollama_status,
        "database": db_status,
    }


def _render_database_information(db_status: dict[str, Any]) -> None:
    """Section 1: Environmental Database Information (strictly from MCP)."""
    st.header("1. Environmental Database Information")

    if not db_status["connected"] or not db_status["info"]:
        st.error(
            f"Environmental database unavailable via FastMCP: {db_status.get('error', 'Unknown error')}"
        )
        st.info(
            "Build the independent UCI Air Quality database first:\n\n"
            "`python setup_air_quality_db.py`"
        )
        return

    info = db_status["info"]
    meta = info.get("dataset_metadata") or {}
    date_range = info.get("date_range") or {}
    fields = info.get("measurement_fields") or []
    tools = db_status.get("discovered_tools") or []

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Connection Status", "Connected (Read-Only)")
    c2.metric("Total Hourly Records", f"{info.get('total_records', 0):,}")
    c3.metric("Measurement Fields", str(len(fields)))
    c4.metric("Missing-Value Sentinel", str(info.get("missing_value_sentinel", -200)))

    st.caption(
        f"**Source:** {meta.get('dataset_name', 'UCI Machine Learning Repository Air Quality Dataset')} "
        f"(UCI Repository ID {meta.get('uci_repository_id', '360')}, "
        f"DOI `{meta.get('doi', '10.24432/C59K5F')}`, License: {meta.get('license', 'CC BY 4.0')})  \n"
        f"**Missing-Value Convention:** `-200` is the documented missing-value sentinel within the UCI Air Quality dataset (raw values preserved unmodified).  \n"
        f"**Monitoring Period:** `{date_range.get('start', 'N/A')}` to `{date_range.get('end', 'N/A')}`  \n"
        f"**SQLite Path:** `{info.get('database_path', '')}`  \n"
        f"**Discovered FastMCP Tools ({len(tools)}):** "
        + ", ".join(f"`{t['name']}`" for t in tools)
    )

    if fields:
        with st.expander("Available Measurement Fields & Units (from MCP schema inspection)", expanded=False):
            fields_df = pd.DataFrame(fields)[
                ["column_name", "source_header", "unit", "category", "missing_sentinel", "description"]
            ]
            st.dataframe(fields_df, use_container_width=True, hide_index=True)


def _render_exploration_section(result: WorkflowResult) -> None:
    """Section 2: Database Exploration Agent Output."""
    st.header("2. Database Exploration Agent Output")
    is_subset = bool(result.verified_metrics.get("is_subset_scope"))
    scope_label = result.verified_metrics.get(
        "scope_label",
        f"Selected Fields ({len(result.selected_columns)} of {len(MEASUREMENT_COLUMNS)})"
        if is_subset
        else f"Full Dataset (All {len(MEASUREMENT_COLUMNS)} Fields)",
    )
    st.caption(
        f"Agent 1 (`Environmental Database Analyst`) inspects the UCI Air Quality SQLite database "
        f"exclusively via FastMCP tools adapted through LangChain `MultiServerMCPClient`. "
        f"Active Scope: **{scope_label}**."
    )

    exploration_calls = [
        call
        for call in result.mcp_tool_calls
        if call.get("tool_name")
        in {
            "inspect_environmental_database_schema",
            "get_air_quality_records",
            "get_measurement_summary",
        }
    ]
    invoked_names = sorted({call["tool_name"] for call in exploration_calls})
    st.markdown(
        "**Relevant MCP Tools Invoked:** "
        + (", ".join(f"`{name}`" for name in invoked_names) if invoked_names else "_None_")
    )

    exploration_text = (result.exploration_output or "").strip()
    if exploration_text:
        st.subheader("AI-Generated Exploration Summary (Agent 1 — Local Ollama)")
        st.markdown(exploration_text)

    st.subheader("Retrieved Database Summaries & Preview Records (Raw MCP Data)")
    summary_payload = result.verified_metrics.get("measurement_summary")
    full_summary_payload = result.verified_metrics.get("full_dataset_measurement_summary")

    if isinstance(summary_payload, dict) and summary_payload.get("summaries"):
        summary_scope_title = (
            f"Selected-Field Measurement Summary ({len(summary_payload['summaries'])} of {len(MEASUREMENT_COLUMNS)} Fields)"
            if is_subset
            else f"Full-Dataset Measurement Summary (All {len(summary_payload['summaries'])} Fields)"
        )
        st.markdown(
            f"**{summary_scope_title}** — `{summary_payload.get('total_rows', 0):,}` hourly rows in scope; "
            f"sentinel `{summary_payload.get('missing_value_sentinel_excluded_from_stats', -200)}` "
            "strictly excluded from `min_valid`, `max_valid`, and `mean_valid`:"
        )
        summary_df = pd.DataFrame(summary_payload["summaries"])[
            [
                "column_name",
                "source_header",
                "unit",
                "valid_count",
                "sentinel_200_count",
                "missing_percentage",
                "min_valid",
                "max_valid",
                "mean_valid",
            ]
        ]
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if (
        is_subset
        and isinstance(full_summary_payload, dict)
        and full_summary_payload.get("summaries")
    ):
        with st.expander(
            f"Full-Dataset Measurement Summary (All {len(full_summary_payload['summaries'])} Fields — Raw MCP, -200 Excluded)",
            expanded=False,
        ):
            full_df = pd.DataFrame(full_summary_payload["summaries"])[
                [
                    "column_name",
                    "source_header",
                    "unit",
                    "valid_count",
                    "sentinel_200_count",
                    "missing_percentage",
                    "min_valid",
                    "max_valid",
                    "mean_valid",
                ]
            ]
            st.dataframe(full_df, use_container_width=True, hide_index=True)

    records_payload = result.verified_metrics.get("records")
    if isinstance(records_payload, dict) and records_payload.get("records"):
        st.markdown(
            f"**Preview Sample Hourly Records (Display Sample Only — Not Used for Dataset Averages):** "
            f"showing `{records_payload.get('returned_count', 0)}` preview rows out of "
            f"`{records_payload.get('total_matching_rows', 0):,}` matching records "
            "(raw `-200` values preserved verbatim):"
        )
        st.dataframe(
            pd.DataFrame(records_payload["records"]),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Raw MCP Responses for Database Exploration", expanded=False):
        for idx, call in enumerate(exploration_calls, 1):
            st.markdown(
                f"**Call #{idx}:** `{call['tool_name']}` "
                f"(caller: `{call['invoked_by']}`, status: `{call['status']}`, "
                f"`{call['duration_ms']} ms`)"
            )
            st.code(json.dumps(call["arguments"], indent=2), language="json")
            st.code(call["raw_response"], language="json")


def _render_data_quality_section(result: WorkflowResult) -> None:
    """Section 3: Data Quality Analysis Agent Output."""
    st.header("3. Data Quality Analysis Agent Output")
    st.caption(
        "Agent 2 (`Environmental Data Quality Analyst`) audits retrieved records from the UCI "
        "Air Quality dataset, separates full-dataset (all 13 fields) metrics from selected-field "
        "subset metrics, detects `-200` missing-value markers, and explains analytical reliability limits."
    )

    is_subset = bool(result.verified_metrics.get("is_subset_scope"))
    selected_missing = result.verified_metrics.get("missing_value_analysis")
    full_missing = (
        result.verified_metrics.get("full_dataset_missing_value_analysis")
        or selected_missing
    )

    # Always display Full-Dataset (All 13 Fields) Audit clearly labeled
    if isinstance(full_missing, dict):
        st.markdown(
            f"**Full-Dataset Audit (All {full_missing.get('columns_analyzed', len(MEASUREMENT_COLUMNS))} Measurement Fields — "
            f"{full_missing.get('total_rows', 0):,} Records, Raw MCP):**"
        )
        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric(
            "Full-Dataset Cells",
            f"{full_missing.get('total_measurement_cells', 0):,}",
        )
        f2.metric(
            "Full-Dataset -200 Cells",
            f"{full_missing.get('total_sentinel_200_cells', 0):,}",
        )
        f3.metric(
            "Full-Dataset Missing %",
            f"{full_missing.get('overall_missing_cell_percentage', 0.0):.2f}%",
        )
        f4.metric(
            "Full-Dataset Complete Rows",
            f"{full_missing.get('complete_rows', 0):,} "
            f"({full_missing.get('complete_rows_percentage', 0.0):.2f}%)",
        )
        f5.metric(
            "Rows Containing -200",
            f"{full_missing.get('rows_with_sentinel_200', 0):,} "
            f"({full_missing.get('rows_with_sentinel_200_percentage', 0.0):.2f}%)",
        )

    # When a subset of fields is selected, display the Selected-Field Audit separately & unambiguously
    if is_subset and isinstance(selected_missing, dict):
        sel_cols = (selected_missing.get("filters") or {}).get("columns") or result.selected_columns
        st.markdown(
            f"**Selected-Field Audit ({selected_missing.get('columns_analyzed', len(sel_cols))} of "
            f"{len(MEASUREMENT_COLUMNS)} Fields: {', '.join(f'`{c}`' for c in sel_cols)} — "
            f"{selected_missing.get('total_rows', 0):,} Records, Raw MCP):**"
        )
        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            "Selected-Scope Cells",
            f"{selected_missing.get('total_measurement_cells', 0):,}",
        )
        s2.metric(
            "Selected-Scope -200 Cells",
            f"{selected_missing.get('total_sentinel_200_cells', 0):,}",
        )
        s3.metric(
            "Selected-Scope Missing %",
            f"{selected_missing.get('overall_missing_cell_percentage', 0.0):.2f}%",
        )
        s4.metric(
            "SQL NULL Cells",
            f"{selected_missing.get('total_null_cells', 0):,}",
        )

    dq_text = (result.data_quality_output or "").strip()
    if dq_text:
        st.subheader("AI-Generated Data-Quality Audit (Agent 2 — Local Ollama)")
        st.markdown(dq_text)

    active_missing = selected_missing if is_subset and isinstance(selected_missing, dict) else full_missing
    if isinstance(active_missing, dict) and active_missing.get("column_breakdown"):
        scope_tag = (
            f"Selected {active_missing.get('columns_analyzed')} of {len(MEASUREMENT_COLUMNS)} Fields"
            if is_subset
            else f"All {active_missing.get('columns_analyzed')} Fields"
        )
        st.subheader(f"Actual Missing-Value Counts & Percentages by Field ({scope_tag} — Raw MCP Data)")
        col_df = pd.DataFrame(active_missing["column_breakdown"])[
            [
                "column_name",
                "source_header",
                "unit",
                "total_rows",
                "valid_count",
                "sentinel_200_count",
                "null_count",
                "missing_percentage",
                "completeness_percentage",
            ]
        ]
        st.dataframe(col_df, use_container_width=True, hide_index=True)

    if is_subset and isinstance(full_missing, dict) and full_missing.get("column_breakdown"):
        with st.expander(
            f"Full-Dataset Missing-Value Breakdown (All {full_missing.get('columns_analyzed')} Fields — Raw MCP Data)",
            expanded=False,
        ):
            full_col_df = pd.DataFrame(full_missing["column_breakdown"])[
                [
                    "column_name",
                    "source_header",
                    "unit",
                    "total_rows",
                    "valid_count",
                    "sentinel_200_count",
                    "null_count",
                    "missing_percentage",
                    "completeness_percentage",
                ]
            ]
            st.dataframe(full_col_df, use_container_width=True, hide_index=True)

    sample_payload = result.verified_metrics.get("data_quality_samples")
    if isinstance(sample_payload, dict):
        with st.expander(
            "Illustrative Preview Sample Records (-200 Examples vs Complete Valid Preview Rows — Sample Only, Not Full-Dataset Totals)",
            expanded=False,
        ):
            sentinel_rows = sample_payload.get("records_with_sentinel_200") or []
            valid_rows = sample_payload.get("complete_valid_sample_records") or []
            if sentinel_rows:
                st.markdown(
                    f"**Preview Records Containing `-200` Missing-Value Sentinels** "
                    f"(`{len(sentinel_rows)}` displayed preview rows):"
                )
                st.dataframe(pd.DataFrame(sentinel_rows), use_container_width=True, hide_index=True)
            if valid_rows:
                st.markdown(
                    f"**Preview Complete Valid Records** (`{len(valid_rows)}` displayed preview rows; "
                    f"full-dataset complete rows across all 13 fields = "
                    f"`{full_missing.get('complete_rows', 0):,}`):"
                    if isinstance(full_missing, dict)
                    else f"**Preview Complete Valid Records** (`{len(valid_rows)}` displayed preview rows):"
                )
                st.dataframe(pd.DataFrame(valid_rows), use_container_width=True, hide_index=True)


def _render_report_section(result: WorkflowResult) -> None:
    """Section 4: Report Generation Agent Output."""
    st.header("4. Report Generation Agent Output")
    st.caption(
        "Agent 3 (`Environmental Analysis Report Writer`) synthesizes Agent 1's verified "
        "database findings and Agent 2's scope-separated data-quality audit into a final "
        "environmental analysis report."
    )
    report_text = (result.report_output or "").strip()
    if report_text:
        st.subheader("AI-Generated Final Environmental Analysis Report (Agent 3 — Local Ollama)")
        st.markdown(report_text)


def _render_raw_mcp_section(result: WorkflowResult) -> None:
    """Section 5: Raw MCP Responses (clearly separated from AI explanations)."""
    st.header("5. Raw MCP Responses")
    st.info(
        "The expandable sections below contain the **unmodified structured JSON responses** "
        "returned directly by the FastMCP server over stdio via LangChain "
        "`MultiServerMCPClient`. They are displayed separately from the AI-generated "
        "explanations above for full auditability."
    )

    if not result.mcp_tool_calls:
        st.warning("No MCP tool calls were recorded.")
        return

    for idx, call in enumerate(result.mcp_tool_calls, 1):
        label = (
            f"MCP Call #{idx}: {call['tool_name']} | "
            f"Caller: {call['invoked_by']} | "
            f"Status: {call['status']} | "
            f"{call['duration_ms']} ms"
        )
        with st.expander(label, expanded=False):
            st.markdown(f"**Timestamp (UTC):** `{call['timestamp_utc']}`")
            st.markdown("**Tool Arguments:**")
            st.code(json.dumps(call["arguments"], indent=2), language="json")
            st.markdown("**Raw Structured MCP Response:**")
            st.code(call["raw_response"], language="json")


def main() -> None:
    st.set_page_config(
        page_title="Environmental Multi-Agent AI System",
        layout="wide",
    )

    st.title("Multi-Agent AI System Using MCP, CrewAI, Ollama, and Streamlit")
    st.caption(
        "Three-agent sequential environmental analysis over the UCI Machine Learning Repository "
        "Air Quality SQLite database using FastMCP, LangChain MultiServerMCPClient, CrewAI, "
        "and local Ollama."
    )

    if "system_status" not in st.session_state:
        st.session_state["system_status"] = _load_system_status()
    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None

    status = st.session_state["system_status"]
    cfg = status["config"]
    ollama_status = status["ollama"]
    db_status = status["database"]

    with st.sidebar:
        st.header("Runtime & Query Controls")
        if st.button("Refresh System Status", use_container_width=True):
            st.session_state["system_status"] = _load_system_status()
            st.rerun()

        st.subheader("Local Ollama Status")
        if ollama_status["ollama_running"] and ollama_status["model_available"]:
            st.success(f"Running: `{ollama_status['target_model']}`")
        else:
            st.error(ollama_status.get("error") or "Ollama unavailable")
            if ollama_status.get("remediation"):
                st.info(ollama_status["remediation"])

        st.subheader("Analysis Scope Filters")
        scope_mode = st.radio(
            "Measurement Field Scope",
            options=[
                "Selected Measurement Fields (Subset)",
                "All 13 Measurement Fields (Full Dataset)",
            ],
            index=0,
            help=(
                "Choose whether to focus on a subset of fields or all 13 fields. "
                "When a subset is chosen, both Selected-Field and Full-Dataset (13-field) "
                "audits are retrieved via MCP and displayed separately."
            ),
        )

        if scope_mode == "Selected Measurement Fields (Subset)":
            selected_columns = st.multiselect(
                "Selected Measurement Fields",
                options=list(MEASUREMENT_COLUMNS),
                default=list(DEFAULT_SUBSET_COLUMNS),
            )
            if not selected_columns:
                st.warning("No subset fields selected — defaulting to all 13 fields (Full Dataset).")
        else:
            selected_columns = []

        use_date_filter = st.checkbox("Filter by date range", value=False)
        start_date_str = ""
        end_date_str = ""
        if use_date_filter:
            start_date_str = st.text_input("Start Date (YYYY-MM-DD)", value="2004-03-10")
            end_date_str = st.text_input("End Date (YYYY-MM-DD)", value="2004-05-31")

        record_limit = st.slider(
            "Preview Sample Rows to Display",
            min_value=3,
            max_value=25,
            value=5,
            step=1,
            help="Controls only the displayed row preview; dataset statistics always use all matching rows via MCP.",
        )

        active_scope_desc = (
            f"Selected Fields ({len(selected_columns)} of {len(MEASUREMENT_COLUMNS)}): "
            f"{', '.join(selected_columns)} + Full 13-Field Baseline"
            if selected_columns and len(selected_columns) < len(MEASUREMENT_COLUMNS)
            else f"Full Dataset (All {len(MEASUREMENT_COLUMNS)} Fields)"
        )
        st.info(
            f"**Active Scope:** {active_scope_desc}  \n"
            f"**Preview Sample Limit:** {record_limit} rows (display preview only)"
        )

        st.divider()
        st.caption(
            f"**Ollama URL:** `{cfg.ollama_base_url}`  \n"
            f"**Model:** `{cfg.ollama_model}`  \n"
            f"**MCP Transport:** `stdio` (FastMCP)"
        )

    # Always render Section 1 (live environmental DB info via MCP).
    _render_database_information(db_status)

    st.divider()
    st.subheader("Run Environmental Multi-Agent Analysis")

    preset_choice = st.selectbox(
        "Example Analysis Requests",
        options=PRESET_REQUESTS,
        index=0,
    )
    user_request = st.text_area(
        "Environmental Analysis Request",
        value=preset_choice,
        height=90,
    )

    run_disabled = not (
        db_status["connected"]
        and ollama_status["ollama_running"]
        and ollama_status["model_available"]
    )
    if st.button(
        "Run 3-Agent CrewAI Analysis",
        type="primary",
        disabled=run_disabled,
        use_container_width=False,
    ):
        with st.spinner(
            "Executing sequential CrewAI workflow (Database Exploration -> "
            "Data Quality Analysis -> Report Generation) using local Ollama..."
        ):
            try:
                result = run_environmental_analysis(
                    user_request=user_request,
                    start_date=start_date_str or None,
                    end_date=end_date_str or None,
                    columns=selected_columns or None,
                    record_limit=record_limit,
                )
                st.session_state["analysis_result"] = result
            except (
                ValidationError,
                OllamaUnavailableError,
                DatabaseUnavailableError,
                MCPConnectionError,
                WorkflowError,
            ) as exc:
                st.error(f"Analysis could not complete: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error during multi-agent execution: {exc}")

    result: WorkflowResult | None = st.session_state.get("analysis_result")
    if result is not None:
        st.success(
            f"Completed 3-agent sequential analysis in {result.duration_seconds:.2f}s "
            f"using `{result.model}` ({len(result.mcp_tool_calls)} MCP tool calls recorded | "
            f"Scope: {result.verified_metrics.get('scope_label', 'Full Dataset')})."
        )
        st.divider()
        _render_exploration_section(result)
        st.divider()
        _render_data_quality_section(result)
        st.divider()
        _render_report_section(result)
        st.divider()
        _render_raw_mcp_section(result)


if __name__ == "__main__":
    main()
