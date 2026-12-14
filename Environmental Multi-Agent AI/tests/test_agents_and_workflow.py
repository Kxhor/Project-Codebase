"""Tests for the three CrewAI agents, sequential workflow, and live local Ollama E2E consistency."""

from __future__ import annotations

import pytest

from config import check_ollama_health, get_config
from crewai import Process

from agents import DATA_QUALITY_TOOL_NAMES, EXPLORATION_TOOL_NAMES
from crew_workflow import (
    build_environmental_crew,
    find_factual_violations,
    run_environmental_analysis,
)
from mcp_client import EnvironmentalMCPClient, MCPExecutionRecorder


def test_crew_structure_has_three_specialized_sequential_agents() -> None:
    """Tests 9, 10, 11, 12 (structure): Verify 3 distinct CrewAI agents in sequential order with MCP tools."""
    cfg = get_config()
    mcp_client = EnvironmentalMCPClient(db_path=cfg.db_path)
    recorder = MCPExecutionRecorder()

    crew, exploration_task, data_quality_task, report_task, discovered = (
        build_environmental_crew(
            user_request="Analyze air-quality measurements and -200 missing values.",
            cfg=cfg,
            mcp_client=mcp_client,
            recorder=recorder,
            columns=["co_gt", "nmhc_gt", "no2_gt"],
            record_limit=5,
        )
    )

    assert crew.process == Process.sequential
    assert len(crew.agents) == 3
    assert len(crew.tasks) == 3
    assert len(discovered) >= 5

    agent1, agent2, agent3 = crew.agents
    assert agent1.role == "Environmental Database Analyst"
    assert agent2.role == "Environmental Data Quality Analyst"
    assert agent3.role == "Environmental Analysis Report Writer"

    # Agent 1 & Agent 2 use MCP tools; Agent 3 synthesizes upstream outputs without direct DB tools.
    assert {t.name for t in agent1.tools} == set(EXPLORATION_TOOL_NAMES)
    assert {t.name for t in agent2.tools} == set(DATA_QUALITY_TOOL_NAMES)
    assert len(agent3.tools) == 0

    # Verify sequential task context handoffs: Task 2 receives Task 1; Task 3 receives Tasks 1 & 2.
    assert exploration_task in (data_quality_task.context or [])
    assert exploration_task in (report_task.context or [])
    assert data_quality_task in (report_task.context or [])


def test_live_end_to_end_three_agent_workflow_with_local_ollama() -> None:
    """Tests 9, 10, 11, 12, 13: Run real end-to-end CrewAI workflow with local Ollama and verify consistency."""
    health = check_ollama_health()
    if not (health["ollama_running"] and health["model_available"]):
        pytest.fail(
            f"Local Ollama with qwen2.5:1.5b is required for live E2E test: "
            f"{health['error']} {health['remediation']}"
        )

    result = run_environmental_analysis(
        user_request=(
            "Analyze CO, NMHC, Benzene (C6H6), NO2, and Temperature measurements from the "
            "environmental database, quantify missing measurements marked -200, and generate "
            "a comprehensive environmental analysis report."
        ),
        columns=["co_gt", "nmhc_gt", "c6h6_gt", "no2_gt", "temperature_c"],
        record_limit=5,
        verbose=False,
    )

    # All three specialized agents actually produced distinct, substantial outputs.
    assert len(result.exploration_output) > 100
    assert len(result.data_quality_output) > 100
    assert len(result.report_output) > 150
    assert result.exploration_output != result.data_quality_output
    assert result.data_quality_output != result.report_output
    assert result.exploration_output != result.report_output

    # Verify real MCP tool invocations occurred across both exploration and data-quality tools.
    invoked_tools = {call["tool_name"] for call in result.mcp_tool_calls if call["status"] == "ok"}
    assert "inspect_environmental_database_schema" in invoked_tools
    assert "get_air_quality_records" in invoked_tools
    assert "get_measurement_summary" in invoked_tools
    assert "get_missing_value_analysis" in invoked_tools
    assert "get_data_quality_sample_records" in invoked_tools

    # Verify consistency between raw MCP responses and generated agent outputs across both scopes.
    missing_metrics = result.verified_metrics["missing_value_analysis"]
    full_missing_metrics = result.verified_metrics["full_dataset_missing_value_analysis"]
    summary_metrics = result.verified_metrics["measurement_summary"]
    full_summary_metrics = result.verified_metrics["full_dataset_measurement_summary"]
    assert missing_metrics is not None
    assert full_missing_metrics is not None
    assert summary_metrics is not None
    assert full_summary_metrics is not None
    assert result.verified_metrics["is_subset_scope"] is True

    actual_total_rows = full_missing_metrics["total_rows"]
    actual_full_complete_rows = full_missing_metrics["complete_rows"]
    actual_full_sentinel_cells = full_missing_metrics["total_sentinel_200_cells"]
    actual_sel_sentinel_cells = missing_metrics["total_sentinel_200_cells"]
    assert actual_total_rows > 0
    assert actual_full_sentinel_cells > actual_sel_sentinel_cells > 0

    # Zero factual violations (no sample-vs-dataset mixing, no Sentinel-200 dataset misnaming, no bad sample means).
    assert find_factual_violations(result.exploration_output, result.verified_metrics) == []
    assert find_factual_violations(result.data_quality_output, result.verified_metrics) == []
    assert find_factual_violations(result.report_output, result.verified_metrics) == []

    # Agent 1 reports the MCP full-dataset temperature mean (excluding -200).
    full_by_col = {s["column_name"]: s for s in full_summary_metrics["summaries"]}
    temp_mean_str = str(full_by_col["temperature_c"]["mean_valid"])
    assert temp_mean_str in result.exploration_output

    # Agent 2 and Agent 3 clearly cite BOTH full-dataset (13-field) and selected-field (5-field) -200 counts
    # plus full-dataset complete rows, and never misidentify the source as a 'Sentinel-200 dataset'.
    for output in (result.data_quality_output, result.report_output):
        assert "-200" in output
        assert "sentinel-200 dataset" not in output.lower()
        assert (
            str(actual_full_complete_rows) in output
            or f"{actual_full_complete_rows:,}" in output
        )
        assert (
            str(actual_full_sentinel_cells) in output
            or f"{actual_full_sentinel_cells:,}" in output
        )
        assert (
            str(actual_sel_sentinel_cells) in output
            or f"{actual_sel_sentinel_cells:,}" in output
        )
