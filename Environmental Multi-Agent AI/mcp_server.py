"""FastMCP server exposing read-only environmental air-quality SQLite tools.

Runs over stdio transport so LangChain ``MultiServerMCPClient`` can launch,
discover, and invoke every tool dynamically without bypassing MCP.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from config import DEFAULT_RECORD_LIMIT, get_config
from database import DatabaseError, EnvironmentalDatabase, ValidationError

mcp = FastMCP(
    name="Environmental Air Quality MCP Server",
    instructions=(
        "Read-only environmental database server backed by the UCI Air Quality "
        "SQLite database. Raw -200 values represent documented missing measurements "
        "and are preserved unmodified."
    ),
)


def _get_db() -> EnvironmentalDatabase:
    """Resolve the read-only SQLite database instance for the current server."""
    cfg = get_config()
    return EnvironmentalDatabase(db_path=cfg.db_path)


def _parse_columns_arg(columns: str | list[str] | None) -> list[str] | None:
    """Parse either a comma-separated string, JSON list string, or list of column names."""
    if columns is None:
        return None
    if isinstance(columns, list):
        cleaned = [str(c).strip() for c in columns if str(c).strip()]
        return cleaned or None
    text = str(columns).strip()
    if not text:
        return None
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                cleaned = [str(c).strip() for c in parsed if str(c).strip()]
                return cleaned or None
        except json.JSONDecodeError:
            pass
    parts = [part.strip() for part in text.split(",") if part.strip()]
    return parts or None


def _json_response(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _error_response(error_type: str, message: str, tool_name: str) -> str:
    return _json_response(
        {
            "status": "error",
            "tool": tool_name,
            "error_type": error_type,
            "message": message,
        }
    )


@mcp.tool()
def inspect_environmental_database_schema() -> str:
    """Inspect the SQLite schema, dataset metadata, date range, record counts, and available air-quality measurement fields (including units and the -200 missing-value sentinel)."""
    try:
        result = _get_db().inspect_schema()
        return _json_response(result)
    except (ValidationError, DatabaseError) as exc:
        return _error_response(type(exc).__name__, str(exc), "inspect_environmental_database_schema")
    except Exception as exc:  # pragma: no cover - defensive guard
        return _error_response("UnexpectedError", str(exc), "inspect_environmental_database_schema")


@mcp.tool()
def get_air_quality_records(
    start_date: str = "",
    end_date: str = "",
    columns: str = "",
    limit: int = DEFAULT_RECORD_LIMIT,
    offset: int = 0,
    only_with_missing_sentinel: bool = False,
    order_by: str = "recorded_at",
    order_dir: str = "ASC",
) -> str:
    """Retrieve actual hourly air-quality measurement rows from SQLite, preserving original raw values including -200 missing markers.

    Args:
        start_date: Optional inclusive start date in YYYY-MM-DD format (e.g., 2004-03-10).
        end_date: Optional inclusive end date in YYYY-MM-DD format (e.g., 2004-03-31).
        columns: Optional comma-separated measurement column names (empty for all 13 measurement fields).
        limit: Number of rows to return (1 to 200, default 20).
        offset: Row offset for pagination (default 0).
        only_with_missing_sentinel: If true, return only rows containing at least one -200 sentinel value.
        order_by: Sort column (recorded_at, measurement_date, id, or any measurement column).
        order_dir: Sort direction (ASC or DESC).
    """
    try:
        parsed_cols = _parse_columns_arg(columns)
        result = _get_db().get_air_quality_records(
            start_date=start_date or None,
            end_date=end_date or None,
            columns=parsed_cols,
            limit=limit,
            offset=offset,
            only_with_missing_sentinel=bool(only_with_missing_sentinel),
            order_by=order_by or "recorded_at",
            order_dir=order_dir or "ASC",
        )
        return _json_response(result)
    except (ValidationError, DatabaseError) as exc:
        return _error_response(type(exc).__name__, str(exc), "get_air_quality_records")
    except Exception as exc:  # pragma: no cover - defensive guard
        return _error_response("UnexpectedError", str(exc), "get_air_quality_records")


@mcp.tool()
def get_measurement_summary(
    columns: str = "",
    start_date: str = "",
    end_date: str = "",
) -> str:
    """Compute per-field statistical summaries (min, max, mean, valid count, -200 sentinel count, missing percentage) while strictly excluding -200 sentinel values from statistics.

    Args:
        columns: Optional comma-separated measurement column names (empty for all 13 fields).
        start_date: Optional inclusive start date in YYYY-MM-DD format.
        end_date: Optional inclusive end date in YYYY-MM-DD format.
    """
    try:
        parsed_cols = _parse_columns_arg(columns)
        result = _get_db().get_measurement_summary(
            columns=parsed_cols,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return _json_response(result)
    except (ValidationError, DatabaseError) as exc:
        return _error_response(type(exc).__name__, str(exc), "get_measurement_summary")
    except Exception as exc:  # pragma: no cover - defensive guard
        return _error_response("UnexpectedError", str(exc), "get_measurement_summary")


@mcp.tool()
def get_missing_value_analysis(
    columns: str = "",
    start_date: str = "",
    end_date: str = "",
) -> str:
    """Analyze missing measurements across the database, quantifying -200 sentinel counts, SQL NULL counts, overall/per-column missing percentages, complete vs incomplete rows, and monthly missing trends.

    Args:
        columns: Optional comma-separated measurement column names (empty for all 13 fields).
        start_date: Optional inclusive start date in YYYY-MM-DD format.
        end_date: Optional inclusive end date in YYYY-MM-DD format.
    """
    try:
        parsed_cols = _parse_columns_arg(columns)
        result = _get_db().get_missing_value_analysis(
            columns=parsed_cols,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return _json_response(result)
    except (ValidationError, DatabaseError) as exc:
        return _error_response(type(exc).__name__, str(exc), "get_missing_value_analysis")
    except Exception as exc:  # pragma: no cover - defensive guard
        return _error_response("UnexpectedError", str(exc), "get_missing_value_analysis")


@mcp.tool()
def get_data_quality_sample_records(
    column_name: str = "",
    start_date: str = "",
    end_date: str = "",
    limit: int = 10,
) -> str:
    """Retrieve actual records containing -200 missing markers (annotated with which fields equal -200) alongside complete valid records for data-quality inspection.

    Args:
        column_name: Optional single measurement column name to filter for -200 values (empty for any column).
        start_date: Optional inclusive start date in YYYY-MM-DD format.
        end_date: Optional inclusive end date in YYYY-MM-DD format.
        limit: Number of -200 records to return (1 to 50, default 10).
    """
    try:
        result = _get_db().get_data_quality_sample_records(
            column_name=column_name or None,
            start_date=start_date or None,
            end_date=end_date or None,
            limit=limit,
        )
        return _json_response(result)
    except (ValidationError, DatabaseError) as exc:
        return _error_response(type(exc).__name__, str(exc), "get_data_quality_sample_records")
    except Exception as exc:  # pragma: no cover - defensive guard
        return _error_response("UnexpectedError", str(exc), "get_data_quality_sample_records")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Environmental Air Quality FastMCP server.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional override path to air_quality.db",
    )
    args = parser.parse_args(argv)
    if args.db_path is not None:
        os.environ["AIR_QUALITY_DB_PATH"] = str(args.db_path.resolve())
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main(sys.argv[1:])
