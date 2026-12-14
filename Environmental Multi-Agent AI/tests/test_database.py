"""Tests for environmental dataset setup, SQLite connectivity, schema, and -200 analytics."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from config import DEFAULT_DB_PATH, MEASUREMENT_COLUMNS, MISSING_VALUE_SENTINEL
from database import DatabaseError, EnvironmentalDatabase, ValidationError
from setup_air_quality_db import build_sqlite_database, parse_air_quality_csv


SAMPLE_UCI_CSV = (
    "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);NOx(GT);"
    "PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;\n"
    "10/03/2004;18.00.00;2,6;1360;150;11,9;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;\n"
    "10/03/2004;19.00.00;-200;1292;-200;9,4;955;103;1174;-200;1559;972;13,3;47,7;0,7255;;\n"
    "10/03/2004;20.00.00;2,2;-200;-200;9,0;939;-200;1140;114;1555;1074;-200;-200;-200;;\n"
    ";;;;;;;;;;;;;;;;\n"
)


def test_csv_parser_preserves_raw_sentinel_and_skips_blank_rows(tmp_path: Path) -> None:
    """Dataset loader parses European decimals, preserves -200, and builds SQLite cleanly."""
    records = parse_air_quality_csv(SAMPLE_UCI_CSV)
    assert len(records) == 3

    temp_db = tmp_path / "sample_air_quality.db"
    summary = build_sqlite_database(records, db_path=temp_db, source_url="test://uci")
    assert summary["total_records"] == 3
    # Row 2 has 3 sentinels (co_gt, nmhc_gt, no2_gt); Row 3 has 6 sentinels -> 9 total.
    assert summary["total_sentinel_200_cells"] == 9

    db = EnvironmentalDatabase(db_path=temp_db)
    missing = db.get_missing_value_analysis()
    assert missing["total_rows"] == 3
    assert missing["total_sentinel_200_cells"] == 9
    assert missing["total_null_cells"] == 0
    assert missing["rows_with_sentinel_200"] == 2
    assert missing["complete_rows"] == 1
    assert missing["overall_missing_cell_percentage"] == round((9 / 39) * 100.0, 2)

    stats = db.get_measurement_summary(columns=["co_gt"])
    co = stats["summaries"][0]
    assert co["valid_count"] == 2
    assert co["sentinel_200_count"] == 1
    assert co["min_valid"] == pytest.approx(2.2)
    assert co["max_valid"] == pytest.approx(2.6)
    assert co["mean_valid"] == pytest.approx(2.4)


def test_real_database_connectivity_and_schema() -> None:
    """Test 1 & 2: Verify real shared_data/air_quality.db connectivity and schema."""
    assert DEFAULT_DB_PATH.exists(), f"Missing database at {DEFAULT_DB_PATH}"
    db = EnvironmentalDatabase()
    schema = db.inspect_schema()

    assert schema["status"] == "ok"
    assert schema["read_only"] is True
    assert schema["total_records"] == 9357
    assert schema["missing_value_sentinel"] == MISSING_VALUE_SENTINEL
    assert schema["dataset_metadata"]["uci_repository_id"] == "360"
    assert schema["dataset_metadata"]["missing_value_sentinel"] == "-200"

    field_names = [f["column_name"] for f in schema["measurement_fields"]]
    assert field_names == list(MEASUREMENT_COLUMNS)
    assert "air_quality_measurements" in schema["tables"]


def test_real_record_retrieval_preserves_sentinel_and_readonly() -> None:
    """Test 3 & 7: Verify real record retrieval preserves -200 and DB is read-only."""
    db = EnvironmentalDatabase()
    result = db.get_air_quality_records(
        columns=["co_gt", "nmhc_gt", "no2_gt"],
        limit=10,
        only_with_missing_sentinel=True,
    )
    assert result["status"] == "ok"
    assert result["returned_count"] == 10
    assert result["total_matching_rows"] > 8000
    for row in result["records"]:
        assert any(
            row[col] == MISSING_VALUE_SENTINEL for col in ("co_gt", "nmhc_gt", "no2_gt")
        )

    # Confirm strict read-only SQLite URI blocks writes.
    with db._connect_readonly() as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("UPDATE air_quality_measurements SET co_gt = 0 WHERE id = 1")


def test_real_missing_value_counts_and_percentages_match_sql() -> None:
    """Test 4 & 5: Verify -200 detection and exact missing counts/percentages against raw SQL."""
    db = EnvironmentalDatabase()
    missing = db.get_missing_value_analysis()
    summary = db.get_measurement_summary()

    assert missing["status"] == "ok"
    assert missing["total_rows"] == 9357
    assert missing["total_measurement_cells"] == 9357 * len(MEASUREMENT_COLUMNS)
    assert missing["total_sentinel_200_cells"] == 16701
    assert missing["total_null_cells"] == 0
    assert missing["overall_missing_cell_percentage"] == round((16701 / (9357 * 13)) * 100, 2)

    # Independently cross-check nmhc_gt and co_gt against direct read-only SQL.
    with db._connect_readonly() as conn:
        nmhc_200 = conn.execute(
            "SELECT COUNT(*) FROM air_quality_measurements WHERE nmhc_gt = -200"
        ).fetchone()[0]
        co_200 = conn.execute(
            "SELECT COUNT(*) FROM air_quality_measurements WHERE co_gt = -200"
        ).fetchone()[0]
        co_min_valid = conn.execute(
            "SELECT MIN(co_gt) FROM air_quality_measurements WHERE co_gt != -200"
        ).fetchone()[0]

    by_col = {item["column_name"]: item for item in missing["column_breakdown"]}
    assert by_col["nmhc_gt"]["sentinel_200_count"] == nmhc_200
    assert by_col["co_gt"]["sentinel_200_count"] == co_200
    assert by_col["nmhc_gt"]["missing_percentage"] == round((nmhc_200 / 9357) * 100, 2)

    summary_by_col = {item["column_name"]: item for item in summary["summaries"]}
    assert summary_by_col["co_gt"]["min_valid"] == round(co_min_valid, 4)
    assert summary_by_col["co_gt"]["min_valid"] > 0  # -200 is strictly excluded from min!


def test_database_validation_and_missing_file_errors(tmp_path: Path) -> None:
    """Invalid arguments and missing database paths raise explicit typed errors."""
    db = EnvironmentalDatabase()
    with pytest.raises(ValidationError):
        db.get_measurement_summary(columns=["invalid_col"])
    with pytest.raises(ValidationError):
        db.get_air_quality_records(start_date="2005-01-01", end_date="2004-01-01")
    with pytest.raises(ValidationError):
        db.get_air_quality_records(limit=999)

    missing_db = EnvironmentalDatabase(db_path=tmp_path / "does_not_exist.db")
    with pytest.raises(DatabaseError):
        missing_db.inspect_schema()
