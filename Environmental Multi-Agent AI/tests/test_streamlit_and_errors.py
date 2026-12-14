"""Tests for Streamlit UI startup, display of all 3 agents + raw MCP outputs, and error handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from config import check_ollama_health
from crew_workflow import (
    DatabaseUnavailableError,
    OllamaUnavailableError,
    WorkflowResult,
    run_environmental_analysis,
)
from mcp_client import EnvironmentalMCPClient, MCPConnectionError


def _build_real_mcp_backed_workflow_result() -> WorkflowResult:
    """Create a WorkflowResult backed by REAL FastMCP tool calls for deterministic UI rendering tests."""
    client = EnvironmentalMCPClient()
    discovered = client.list_tool_metadata()

    calls = client.invoke_batch(
        [
            ("inspect_environmental_database_schema", {}),
            (
                "get_air_quality_records",
                {"columns": "co_gt,nmhc_gt,no2_gt", "limit": 3},
            ),
            ("get_measurement_summary", {"columns": "co_gt,nmhc_gt,no2_gt"}),
            ("get_missing_value_analysis", {"columns": "co_gt,nmhc_gt,no2_gt"}),
            ("get_data_quality_sample_records", {"column_name": "co_gt", "limit": 2}),
        ],
        invoked_by="Database Exploration Agent",
    )
    call_dicts = [c.to_dict() for c in calls]
    schema_info = calls[0].parsed_response
    summary_info = calls[2].parsed_response
    missing_info = calls[3].parsed_response
    sample_info = calls[4].parsed_response

    assert isinstance(schema_info, dict) and schema_info["status"] == "ok"
    assert isinstance(missing_info, dict) and missing_info["status"] == "ok"

    return WorkflowResult(
        user_request="Analyze CO, NMHC, and NO2 air-quality measurements and -200 missing values.",
        start_date=None,
        end_date=None,
        selected_columns=["co_gt", "nmhc_gt", "no2_gt"],
        record_limit=3,
        model="qwen2.5:1.5b",
        ollama_base_url="http://localhost:11434",
        db_path=str(client.db_path),
        database_info=schema_info,
        discovered_tools=discovered,
        exploration_output=(
            "Retrieved 9,357 UCI Air Quality records spanning 2004-03-10 to 2005-04-04. "
            "Valid CO mean is 2.1527 mg/m^3 (7,674 valid, 1,683 marked -200)."
        ),
        data_quality_output=(
            f"Detected {missing_info['total_sentinel_200_cells']} cells marked -200 "
            f"({missing_info['overall_missing_cell_percentage']}% overall missing across "
            "co_gt, nmhc_gt, and no2_gt; 0 SQL NULL cells)."
        ),
        report_output=(
            "## 1. Executive Summary\n"
            "Real UCI Air Quality measurements show severe NMHC missingness (8,443 -200 entries, 90.23%) "
            "and moderate CO/NO2 missingness (~18%). All -200 sentinels were excluded from statistics."
        ),
        mcp_tool_calls=call_dicts,
        verified_metrics={
            "schema": schema_info,
            "records": calls[1].parsed_response,
            "measurement_summary": summary_info,
            "missing_value_analysis": missing_info,
            "data_quality_samples": sample_info,
            "tools_invoked": [c["tool_name"] for c in call_dicts],
        },
        duration_seconds=1.25,
    )


def test_streamlit_startup_and_database_info_display() -> None:
    """Test 14: Verify Streamlit app starts cleanly and renders Environmental Database Info via MCP."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception, f"Streamlit raised unexpected exception: {at.exception}"
    headers = [h.value for h in at.header]
    assert any("Environmental Database Information" in h for h in headers)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics.get("Connection Status") == "Connected (Read-Only)"
    assert metrics.get("Total Hourly Records") == "9,357"
    assert metrics.get("Missing-Value Sentinel") == "-200.0"


def test_streamlit_displays_all_three_agents_and_raw_mcp_responses() -> None:
    """Test 15 & 16: Verify Streamlit displays all 3 agent outputs and raw MCP tool responses distinctly."""
    real_result = _build_real_mcp_backed_workflow_result()
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.session_state["analysis_result"] = real_result
    at.run()

    assert not at.exception, f"Streamlit raised unexpected exception: {at.exception}"

    headers = [h.value for h in at.header]
    assert any("1. Environmental Database Information" in h for h in headers)
    assert any("2. Database Exploration Agent Output" in h for h in headers)
    assert any("3. Data Quality Analysis Agent Output" in h for h in headers)
    assert any("4. Report Generation Agent Output" in h for h in headers)
    assert any("5. Raw MCP Responses" in h for h in headers)

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "Valid CO mean is 2.1527 mg/m^3" in all_markdown
    assert "Detected 11768 cells marked -200" in all_markdown
    assert "severe NMHC missingness" in all_markdown

    # Verify raw MCP responses appear in expandable code blocks separately from AI prose.
    expander_labels = [e.label for e in at.expander]
    assert any("MCP Call #1: inspect_environmental_database_schema" in lbl for lbl in expander_labels)
    assert any("MCP Call #4: get_missing_value_analysis" in lbl for lbl in expander_labels)

    code_blocks = "\n".join(c.value for c in at.code)
    assert '"total_sentinel_200_cells": 11768' in code_blocks
    assert '"missing_value_sentinel": -200.0' in code_blocks


def test_error_handling_when_ollama_mcp_or_sqlite_unavailable(tmp_path: Path) -> None:
    """Test 17: Verify graceful error handling when Ollama, MCP, or SQLite is unavailable."""
    # 1. Unreachable Ollama server
    unreachable = check_ollama_health(base_url="http://127.0.0.1:19999", model="qwen2.5:1.5b", timeout=2)
    assert unreachable["ollama_running"] is False
    assert unreachable["model_available"] is False
    assert "ollama serve" in (unreachable["remediation"] or "")

    with pytest.raises(OllamaUnavailableError):
        run_environmental_analysis(
            "Analyze air quality.",
            ollama_base_url="http://127.0.0.1:19999",
            ollama_model="qwen2.5:1.5b",
        )

    # 2. Ollama running, but requested model not installed
    with pytest.raises(OllamaUnavailableError) as exc_info:
        run_environmental_analysis(
            "Analyze air quality.",
            ollama_model="nonexistent-model-xyz:99b",
        )
    assert "ollama pull nonexistent-model-xyz:99b" in str(exc_info.value)

    # 3. Missing SQLite database (via MCP)
    with pytest.raises(DatabaseUnavailableError):
        run_environmental_analysis(
            "Analyze air quality.",
            db_path=tmp_path / "missing_air_quality.db",
        )

    # 4. Missing MCP server script
    with pytest.raises(MCPConnectionError):
        run_environmental_analysis(
            "Analyze air quality.",
            server_script=tmp_path / "missing_mcp_server.py",
        )
