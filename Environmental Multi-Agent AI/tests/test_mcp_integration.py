"""Tests for FastMCP server connectivity, LangChain MultiServerMCPClient discovery, and tool execution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_client import (
    EnvironmentalMCPClient,
    MCPConnectionError,
    MCPExecutionRecorder,
    build_crewai_mcp_tools,
)

EXPECTED_MCP_TOOLS = {
    "inspect_environmental_database_schema",
    "get_air_quality_records",
    "get_measurement_summary",
    "get_missing_value_analysis",
    "get_data_quality_sample_records",
}


def test_fastmcp_connectivity_and_tool_discovery() -> None:
    """Test 6 & 7: Connect to FastMCP server over stdio and discover all 5 tools via LangChain."""
    client = EnvironmentalMCPClient()
    discovered_meta = client.list_tool_metadata()
    discovered_names = {item["name"] for item in discovered_meta}

    assert EXPECTED_MCP_TOOLS.issubset(discovered_names)
    for item in discovered_meta:
        assert item["description"]
        assert isinstance(item["input_schema"], dict)


def test_actual_mcp_tool_execution_and_crewai_adapter() -> None:
    """Test 8: Execute real FastMCP tools through CrewAI adapters and verify structured results."""
    recorder = MCPExecutionRecorder()
    client = EnvironmentalMCPClient()
    crew_tools = build_crewai_mcp_tools(client, recorder=recorder, invoked_by="pytest")
    tool_map = {tool.name: tool for tool in crew_tools}

    assert EXPECTED_MCP_TOOLS.issubset(tool_map.keys())

    schema = json.loads(tool_map["inspect_environmental_database_schema"]._run())
    assert schema["status"] == "ok"
    assert schema["total_records"] == 9357
    assert schema["missing_value_sentinel"] == -200.0

    records = json.loads(
        tool_map["get_air_quality_records"]._run(
            start_date="2004-03-10",
            end_date="2004-03-12",
            columns="co_gt,nmhc_gt,no2_gt",
            limit=5,
        )
    )
    assert records["status"] == "ok"
    assert records["returned_count"] == 5
    assert records["total_matching_rows"] > 0

    summary = json.loads(
        tool_map["get_measurement_summary"]._run(columns="co_gt,nmhc_gt,c6h6_gt")
    )
    assert summary["status"] == "ok"
    assert summary["missing_value_sentinel_excluded_from_stats"] == -200.0
    summary_by_col = {s["column_name"]: s for s in summary["summaries"]}
    assert summary_by_col["nmhc_gt"]["sentinel_200_count"] == 8443
    assert summary_by_col["co_gt"]["min_valid"] > 0

    missing = json.loads(tool_map["get_missing_value_analysis"]._run())
    assert missing["status"] == "ok"
    assert missing["total_sentinel_200_cells"] == 16701
    assert missing["overall_missing_cell_percentage"] == 13.73

    samples = json.loads(
        tool_map["get_data_quality_sample_records"]._run(column_name="co_gt", limit=3)
    )
    assert samples["status"] == "ok"
    assert samples["records_with_sentinel_200_count"] == 3
    for rec in samples["records_with_sentinel_200"]:
        assert rec["co_gt"] == -200.0
        assert "co_gt" in rec["sentinel_200_columns"]
    assert samples["complete_valid_sample_count"] >= 1

    # Verify invalid argument handling returns structured error JSON without crashing MCP.
    invalid = json.loads(
        tool_map["get_measurement_summary"]._run(columns="not_a_real_column")
    )
    assert invalid["status"] == "error"
    assert invalid["error_type"] == "ValidationError"

    # Recorder captured all 6 real MCP calls.
    assert len(recorder.records) == 6


def test_mcp_error_handling_for_missing_server_and_missing_db(tmp_path: Path) -> None:
    """Verify clear errors when FastMCP server script or SQLite database is unavailable."""
    bad_server = EnvironmentalMCPClient(server_script=tmp_path / "missing_server.py")
    with pytest.raises(MCPConnectionError):
        bad_server.discover_tools()

    bad_db_client = EnvironmentalMCPClient(db_path=tmp_path / "missing_air_quality.db")
    record = bad_db_client.invoke_tool("inspect_environmental_database_schema", {})
    assert record.status == "error"
    assert isinstance(record.parsed_response, dict)
    assert record.parsed_response["error_type"] == "DatabaseError"
