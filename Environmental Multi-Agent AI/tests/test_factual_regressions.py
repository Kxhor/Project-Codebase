"""Regression tests for all 9 factual accuracy, scope-separation, and UI presentation checks.

Zero statistical figures are hardcoded as magic constants; expected values are
derived dynamically via independent read-only SQLite queries and real FastMCP
tool invocations.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config import MEASUREMENT_COLUMNS, MISSING_VALUE_SENTINEL
from crew_workflow import (
    WorkflowResult,
    _extract_verified_metrics,
    _format_data_quality_output,
    _format_exploration_output,
    _format_grounded_report_fallback,
    find_factual_violations,
)
from database import EnvironmentalDatabase
from mcp_client import EnvironmentalMCPClient

FIVE_SELECTED_FIELDS = ["co_gt", "nmhc_gt", "c6h6_gt", "no2_gt", "temperature_c"]


def _fetch_dual_scope_mcp_bundle() -> tuple[list[dict], dict]:
    """Execute real FastMCP calls for both 5-field subset and full 13-field scopes."""
    client = EnvironmentalMCPClient()
    cols_csv = ",".join(FIVE_SELECTED_FIELDS)
    calls = client.invoke_batch(
        [
            ("inspect_environmental_database_schema", {}),
            ("get_air_quality_records", {"columns": cols_csv, "limit": 5}),
            ("get_measurement_summary", {"columns": cols_csv}),
            ("get_measurement_summary", {"columns": ""}),
            ("get_missing_value_analysis", {"columns": cols_csv}),
            ("get_missing_value_analysis", {"columns": ""}),
            ("get_data_quality_sample_records", {"limit": 5}),
        ],
        invoked_by="regression_test",
    )
    call_dicts = [c.to_dict() for c in calls]
    metrics = _extract_verified_metrics(call_dicts, FIVE_SELECTED_FIELDS)
    return call_dicts, metrics


def test_regression_1_and_5_five_selected_fields_vs_all_13_fields_via_mcp() -> None:
    """Checks 1 & 5: Five selected fields vs all 13 fields match SQLite dynamically and remain separate."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    db = EnvironmentalDatabase()

    full_missing = metrics["full_dataset_missing_value_analysis"]
    sel_missing = metrics["missing_value_analysis"]
    assert metrics["is_subset_scope"] is True
    assert full_missing is not None and sel_missing is not None

    # Cross-check dynamically against direct read-only SQLite queries (no hardcoded numbers).
    with db._connect_readonly() as conn:
        total_rows = int(conn.execute("SELECT COUNT(*) FROM air_quality_measurements").fetchone()[0])

        full_s200 = sum(
            int(
                conn.execute(
                    f"SELECT COUNT(*) FROM air_quality_measurements WHERE {c} = ?",
                    (MISSING_VALUE_SENTINEL,),
                ).fetchone()[0]
            )
            for c in MEASUREMENT_COLUMNS
        )
        sel_s200 = sum(
            int(
                conn.execute(
                    f"SELECT COUNT(*) FROM air_quality_measurements WHERE {c} = ?",
                    (MISSING_VALUE_SENTINEL,),
                ).fetchone()[0]
            )
            for c in FIVE_SELECTED_FIELDS
        )
        all_valid_cond = " AND ".join(
            f"({c} IS NOT NULL AND {c} != ?)" for c in MEASUREMENT_COLUMNS
        )
        full_complete_rows = int(
            conn.execute(
                f"SELECT COUNT(*) FROM air_quality_measurements WHERE {all_valid_cond}",
                [MISSING_VALUE_SENTINEL] * len(MEASUREMENT_COLUMNS),
            ).fetchone()[0]
        )

    assert full_missing["columns_analyzed"] == len(MEASUREMENT_COLUMNS)
    assert sel_missing["columns_analyzed"] == len(FIVE_SELECTED_FIELDS)
    assert full_missing["total_rows"] == total_rows
    assert sel_missing["total_rows"] == total_rows

    assert full_missing["total_measurement_cells"] == total_rows * len(MEASUREMENT_COLUMNS)
    assert sel_missing["total_measurement_cells"] == total_rows * len(FIVE_SELECTED_FIELDS)
    assert full_missing["total_sentinel_200_cells"] == full_s200
    assert sel_missing["total_sentinel_200_cells"] == sel_s200
    assert full_missing["total_null_cells"] == 0
    assert sel_missing["total_null_cells"] == 0

    assert full_missing["overall_missing_cell_percentage"] == round(
        (full_s200 / (total_rows * len(MEASUREMENT_COLUMNS))) * 100.0, 2
    )
    assert sel_missing["overall_missing_cell_percentage"] == round(
        (sel_s200 / (total_rows * len(FIVE_SELECTED_FIELDS))) * 100.0, 2
    )
    assert full_missing["complete_rows"] == full_complete_rows
    assert full_missing["rows_with_sentinel_200"] == total_rows - full_complete_rows

    # Scopes must remain distinct when subset is chosen.
    assert full_missing["total_sentinel_200_cells"] != sel_missing["total_sentinel_200_cells"]
    assert (
        full_missing["overall_missing_cell_percentage"]
        != sel_missing["overall_missing_cell_percentage"]
    )


def test_regression_2_and_4_sample_records_vs_full_records_and_complete_rows() -> None:
    """Checks 2 & 4: Five preview sample records are never conflated with full-dataset counts or complete rows."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    full_missing = metrics["full_dataset_missing_value_analysis"]
    records = metrics["records"]

    assert records["returned_count"] == 5
    assert records["total_matching_rows"] == full_missing["total_rows"]
    assert full_missing["complete_rows"] != records["returned_count"]

    # Validator MUST reject sample-count-as-dataset-complete-row misstatements.
    bad_sample_claims = [
        "There are 5 complete valid samples in the database.",
        "The dataset includes 9,357 rows, with 5 rows being complete and valid.",
        "Analysis shows 82.01% of the complete rows contain valid measurements.",
    ]
    for claim in bad_sample_claims:
        violations = find_factual_violations(claim, metrics)
        assert violations, f"Expected violation to be detected for: {claim!r}"

    # Formatted Agent 2 output must state real full-dataset complete_rows and clear preview caveat.
    dq_output = _format_data_quality_output(metrics, "There are 5 complete valid samples.")
    assert f"{full_missing['complete_rows']:,}" in dq_output
    assert f"{full_missing['total_rows']:,}" in dq_output
    assert find_factual_violations(dq_output, metrics) == []


def test_regression_3_overall_temperature_mean_vs_sample_temperature_mean() -> None:
    """Check 3: MCP full-dataset temperature & RH means (excluding -200) differ from 5-row sample average."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    db = EnvironmentalDatabase()

    full_summary = metrics["full_dataset_measurement_summary"]
    records = metrics["records"]["records"]
    by_col = {s["column_name"]: s for s in full_summary["summaries"]}

    # Independently verify temperature & RH means via SQL excluding -200.
    with db._connect_readonly() as conn:
        sql_temp_mean = conn.execute(
            "SELECT AVG(temperature_c) FROM air_quality_measurements WHERE temperature_c != ?",
            (MISSING_VALUE_SENTINEL,),
        ).fetchone()[0]
        sql_rh_mean = conn.execute(
            "SELECT AVG(relative_humidity_pct) FROM air_quality_measurements WHERE relative_humidity_pct != ?",
            (MISSING_VALUE_SENTINEL,),
        ).fetchone()[0]

    mcp_temp_mean = by_col["temperature_c"]["mean_valid"]
    mcp_rh_mean = by_col["relative_humidity_pct"]["mean_valid"]
    assert mcp_temp_mean == pytest.approx(round(sql_temp_mean, 4))
    assert mcp_rh_mean == pytest.approx(round(sql_rh_mean, 4))

    sample_temps = [r["temperature_c"] for r in records if r["temperature_c"] != MISSING_VALUE_SENTINEL]
    sample_temp_mean = sum(sample_temps) / len(sample_temps)
    assert abs(mcp_temp_mean - sample_temp_mean) > 2.0

    # Validator MUST reject manual sample-row temperature averaging presented as dataset average.
    bad_temp_prose = (
        "The overall average temperature is (13.6 + 13.3 + 11.9 + 11.0 + 11.2) / 5 = 12.2°C."
    )
    assert find_factual_violations(bad_temp_prose, metrics)

    # Formatted Agent 1 output must report the real MCP temperature mean and sanitize bad sample math.
    exploration_output = _format_exploration_output(metrics, bad_temp_prose)
    assert str(mcp_temp_mean) in exploration_output
    assert str(mcp_rh_mean) in exploration_output
    assert find_factual_violations(exploration_output, metrics) == []


def test_regression_6_no_sentinel_200_dataset_misidentification() -> None:
    """Check 6: Source is identified as UCI Air Quality dataset, never 'Sentinel-200 dataset'."""
    _, metrics = _fetch_dual_scope_mcp_bundle()

    bad_prose = "These readings come from the Sentinel-200 dataset collected in Italy."
    violations = find_factual_violations(bad_prose, metrics)
    assert any("Sentinel-200" in v for v in violations)

    exp_out = _format_exploration_output(metrics, bad_prose)
    dq_out = _format_data_quality_output(metrics, bad_prose)
    rep_out = _format_grounded_report_fallback(metrics, bad_prose)

    for output in (exp_out, dq_out, rep_out):
        assert "UCI" in output
        assert "sentinel-200 dataset" not in output.lower()
        assert "sentinel 200 dataset" not in output.lower()
        assert find_factual_violations(output, metrics) == []


def test_regression_7_8_9_streamlit_non_blank_agents_scope_separation_and_raw_mcp() -> None:
    """Checks 7, 8, 9: Streamlit renders non-blank Agent 1/2/3 outputs, both scopes, and all raw MCP JSON."""
    call_dicts, metrics = _fetch_dual_scope_mcp_bundle()
    client = EnvironmentalMCPClient()
    discovered = client.list_tool_metadata()

    exploration_text = _format_exploration_output(metrics, "")
    dq_text = _format_data_quality_output(metrics, "")
    report_text = _format_grounded_report_fallback(metrics, "")

    assert find_factual_violations(report_text, metrics) == []

    result = WorkflowResult(
        user_request="Analyze selected air-quality fields and full-dataset -200 missingness.",
        start_date=None,
        end_date=None,
        selected_columns=list(FIVE_SELECTED_FIELDS),
        record_limit=5,
        model="qwen2.5:1.5b",
        ollama_base_url="http://localhost:11434",
        db_path=str(client.db_path),
        database_info=metrics["schema"],
        discovered_tools=discovered,
        exploration_output=exploration_text,
        data_quality_output=dq_text,
        report_output=report_text,
        mcp_tool_calls=call_dicts,
        verified_metrics=metrics,
        duration_seconds=2.5,
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.session_state["analysis_result"] = result
    at.run()

    assert not at.exception, f"Streamlit raised unexpected exception: {at.exception}"

    # Check 7: Agent 1, Agent 2, and Agent 3 headings exist and have non-blank rendered outputs.
    subheaders = [s.value for s in at.subheader]
    assert "AI-Generated Exploration Summary (Agent 1 — Local Ollama)" in subheaders
    assert "AI-Generated Data-Quality Audit (Agent 2 — Local Ollama)" in subheaders
    assert "AI-Generated Final Environmental Analysis Report (Agent 3 — Local Ollama)" in subheaders

    markdown_values = [m.value for m in at.markdown]
    assert any(
        "Dataset Source:" in mv and "Active Exploration Scope:" in mv for mv in markdown_values
    ), "Agent 1 output content not rendered."
    assert any(
        "Full-Dataset Audit" in mv and "Selected-Field Audit" in mv for mv in markdown_values
    ), "Agent 2 dual-scope output content not rendered."
    assert any(
        "## 1. Executive Summary" in mv and "## 5. Data-Quality Limitations" in mv
        for mv in markdown_values
    ), "Agent 3 report content not rendered."

    # Check dual-scope metric cards appear separately in Section 3.
    metric_map = {m.label: m.value for m in at.metric}
    full_m = metrics["full_dataset_missing_value_analysis"]
    sel_m = metrics["missing_value_analysis"]
    assert metric_map["Full-Dataset Cells"] == f"{full_m['total_measurement_cells']:,}"
    assert metric_map["Full-Dataset -200 Cells"] == f"{full_m['total_sentinel_200_cells']:,}"
    assert metric_map["Full-Dataset Missing %"] == f"{full_m['overall_missing_cell_percentage']:.2f}%"
    assert metric_map["Selected-Scope Cells"] == f"{sel_m['total_measurement_cells']:,}"
    assert metric_map["Selected-Scope -200 Cells"] == f"{sel_m['total_sentinel_200_cells']:,}"
    assert metric_map["Selected-Scope Missing %"] == f"{sel_m['overall_missing_cell_percentage']:.2f}%"

    # Check 9: All raw MCP responses remain available in expandable sections with unmodified JSON.
    expander_labels = [e.label for e in at.expander]
    for idx, call in enumerate(call_dicts, 1):
        expected_prefix = f"MCP Call #{idx}: {call['tool_name']}"
        assert any(lbl.startswith(expected_prefix) for lbl in expander_labels), (
            f"Missing raw MCP expander for {expected_prefix}"
        )

    code_text = "\n".join(c.value for c in at.code)
    assert f'"total_sentinel_200_cells": {full_m["total_sentinel_200_cells"]}' in code_text
    assert f'"total_sentinel_200_cells": {sel_m["total_sentinel_200_cells"]}' in code_text


def test_targeted_1_rejects_co_field_count_as_missing_rows() -> None:
    """Targeted Check 1: Reject field-specific CO(GT) -200 count mislabeled as missing rows."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    breakdown = {
        c["column_name"]: c for c in metrics["missing_value_analysis"]["column_breakdown"]
    }
    co_count = breakdown["co_gt"]["sentinel_200_count"]

    bad_agent2 = f"The environmental measurements are missing {co_count:,} rows."
    bad_agent3 = f"The dataset has {co_count:,} rows marked as -200."

    v2 = find_factual_violations(bad_agent2, metrics)
    v3 = find_factual_violations(bad_agent3, metrics)
    assert v2, f"Expected violation for: {bad_agent2!r}"
    assert v3, f"Expected violation for: {bad_agent3!r}"

    # Formatted Agent 2 & Agent 3 outputs sanitize the false claim cleanly.
    dq_out = _format_data_quality_output(metrics, bad_agent2)
    rep_out = _format_grounded_report_fallback(metrics, bad_agent3)
    assert f"missing {co_count:,} rows" not in dq_out.lower()
    assert f"{co_count:,} rows marked as -200" not in rep_out.lower()
    assert find_factual_violations(dq_out, metrics) == []
    assert find_factual_violations(rep_out, metrics) == []


def test_targeted_2_rejects_field_percentage_as_overall_or_valid_rows_pct() -> None:
    """Targeted Check 2: Reject CO(GT) missing percentage mislabeled as overall or % of total valid rows."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    breakdown = {
        c["column_name"]: c for c in metrics["missing_value_analysis"]["column_breakdown"]
    }
    co_pct = breakdown["co_gt"]["missing_percentage"]

    bad_claims = [
        f"There are rows marked as -200, representing {co_pct:.2f}% of the total valid rows.",
        f"The overall missing percentage is {co_pct:.2f}% across the database.",
        f"Summary: {co_pct:.2f}% overall missing in the dataset.",
    ]
    for claim in bad_claims:
        violations = find_factual_violations(claim, metrics)
        assert violations, f"Expected violation for: {claim!r}"


def test_targeted_3_correct_co_gt_missing_value_description() -> None:
    """Targeted Check 3: Agent 2 & Agent 3 describe CO(GT) -200 count as CO(GT) measurements of total records."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    sel_missing = metrics["missing_value_analysis"]
    total_rows = sel_missing["total_rows"]
    co_item = next(c for c in sel_missing["column_breakdown"] if c["column_name"] == "co_gt")
    co_count = co_item["sentinel_200_count"]
    co_pct = co_item["missing_percentage"]

    dq_out = _format_data_quality_output(metrics, "")
    rep_out = _format_grounded_report_fallback(metrics, "")

    assert f"CO(GT) (`co_gt`):** contains `{co_count:,}` measurements marked `-200`" in dq_out
    assert f"`{co_pct:.2f}%` of the `{total_rows:,}` records" in dq_out
    assert f"CO(GT) contains `{co_count:,}` measurements marked `-200` (`{co_pct:.2f}%` of `{total_rows:,}` records)" in rep_out
    assert find_factual_violations(dq_out, metrics) == []
    assert find_factual_violations(rep_out, metrics) == []


def test_targeted_4_missing_cells_vs_rows_distinction() -> None:
    """Targeted Check 4: Reject confusing missing cells with missing rows (and vice versa)."""
    _, metrics = _fetch_dual_scope_mcp_bundle()
    full_m = metrics["full_dataset_missing_value_analysis"]
    sel_m = metrics["missing_value_analysis"]

    full_cells_200 = full_m["total_sentinel_200_cells"]
    sel_cells_200 = sel_m["total_sentinel_200_cells"]
    rows_with_200 = full_m["rows_with_sentinel_200"]

    assert find_factual_violations(
        f"There are {full_cells_200:,} missing rows in the dataset.", metrics
    )
    assert find_factual_violations(
        f"There are {sel_cells_200:,} rows marked -200 in the selected scope.", metrics
    )
    assert find_factual_violations(
        f"The database has {rows_with_200:,} cells marked -200.", metrics
    )

    # Accurate cell-vs-row phrasing must pass validation with zero violations.
    good_statement = (
        f"Across all 13 fields, {full_cells_200:,} measurement cells are marked -200, "
        f"affecting {rows_with_200:,} rows containing at least one -200."
    )
    assert find_factual_violations(good_statement, metrics) == []


def test_targeted_5_rejects_incorrect_user_request_exclusion_interpretation() -> None:
    """Targeted Check 5: Reject claims that user requested excluding -200 rows or that preview rows were excluded from DB."""
    _, metrics = _fetch_dual_scope_mcp_bundle()

    bad_claims = [
        "The total number of matching rows is 9,357, and the user requested to exclude rows containing the -200 sentinel value.",
        "Preview rows were excluded from the database during exploration.",
        "Missing rows were excluded from the dataset before storage.",
    ]
    for claim in bad_claims:
        violations = find_factual_violations(claim, metrics)
        assert violations, f"Expected violation for: {claim!r}"

    exp_out = _format_exploration_output(metrics, bad_claims[0])
    assert "requested to exclude rows" not in exp_out.lower()
    assert "preserved unmodified" in exp_out.lower()
    assert "excluded only when computing valid statistical summaries" in exp_out.lower()
    assert find_factual_violations(exp_out, metrics) == []

