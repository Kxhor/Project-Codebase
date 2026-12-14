"""Read-only SQLite query layer for the UCI Air Quality environmental database.

All queries open ``air_quality.db`` in strict SQLite read-only URI mode
(``?mode=ro``) with ``PRAGMA query_only = ON``. Original records — including
``-200`` missing-value sentinels — are never modified or deleted.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config import (
    DEFAULT_RECORD_LIMIT,
    MAX_RECORD_LIMIT,
    MEASUREMENT_COLUMNS,
    MISSING_VALUE_SENTINEL,
    get_config,
)

VALID_SORT_COLUMNS: frozenset[str] = frozenset(
    {"id", "recorded_at", "measurement_date", *MEASUREMENT_COLUMNS}
)
VALID_SORT_DIRECTIONS: frozenset[str] = frozenset({"ASC", "DESC"})


class DatabaseError(RuntimeError):
    """Raised when the environmental SQLite database cannot be queried safely."""


class ValidationError(ValueError):
    """Raised when query arguments are invalid."""


class EnvironmentalDatabase:
    """Read-only interface to ``shared_data/air_quality.db``."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        cfg = get_config(db_path=db_path)
        self.db_path: Path = cfg.db_path

    @contextmanager
    def _connect_readonly(self) -> Iterator[sqlite3.Connection]:
        if not self.db_path.exists():
            raise DatabaseError(
                f"Environmental database not found at '{self.db_path}'. "
                "Run `python setup_air_quality_db.py` first."
            )
        if not self.db_path.is_file():
            raise DatabaseError(f"Database path is not a file: '{self.db_path}'.")

        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            yield conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite read-only error on '{self.db_path}': {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def validate_date(value: str | None, field_name: str) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            parsed = datetime.strptime(cleaned, "%Y-%m-%d")
        except ValueError as exc:
            raise ValidationError(
                f"Invalid {field_name} '{value}'. Expected YYYY-MM-DD (e.g., 2004-03-10)."
            ) from exc
        return parsed.strftime("%Y-%m-%d")

    @staticmethod
    def validate_date_range(
        start_date: str | None,
        end_date: str | None,
    ) -> tuple[str | None, str | None]:
        start = EnvironmentalDatabase.validate_date(start_date, "start_date")
        end = EnvironmentalDatabase.validate_date(end_date, "end_date")
        if start and end and start > end:
            raise ValidationError(
                f"start_date ({start}) cannot be later than end_date ({end})."
            )
        return start, end

    @staticmethod
    def validate_columns(columns: list[str] | tuple[str, ...] | None) -> list[str]:
        if not columns:
            return list(MEASUREMENT_COLUMNS)
        normalized: list[str] = []
        invalid: list[str] = []
        for col in columns:
            name = str(col).strip().lower()
            if name in MEASUREMENT_COLUMNS:
                if name not in normalized:
                    normalized.append(name)
            else:
                invalid.append(str(col))
        if invalid:
            raise ValidationError(
                f"Invalid measurement column(s): {invalid}. "
                f"Allowed columns: {list(MEASUREMENT_COLUMNS)}."
            )
        return normalized

    @staticmethod
    def validate_limit(limit: int, *, max_limit: int = MAX_RECORD_LIMIT) -> int:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise ValidationError(f"limit must be an integer, got {type(limit).__name__}.")
        if limit < 1 or limit > max_limit:
            raise ValidationError(f"limit must be between 1 and {max_limit}, got {limit}.")
        return limit

    @staticmethod
    def validate_offset(offset: int) -> int:
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValidationError(f"offset must be a non-negative integer, got {offset!r}.")
        return offset

    @staticmethod
    def _build_date_where(
        start_date: str | None,
        end_date: str | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if start_date:
            clauses.append("measurement_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("measurement_date <= ?")
            params.append(end_date)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def _load_field_metadata_map(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT column_name, source_header, description, unit, category, missing_sentinel
            FROM measurement_field_metadata
            ORDER BY rowid
            """
        ).fetchall()
        return {row["column_name"]: dict(row) for row in rows}

    def inspect_schema(self) -> dict[str, Any]:
        """Inspect database tables, columns, dataset metadata, and measurement fields."""
        with self._connect_readonly() as conn:
            table_rows = conn.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()
            table_names = [row["name"] for row in table_rows]

            tables: dict[str, Any] = {}
            for table in table_names:
                cols = [
                    {
                        "name": col["name"],
                        "type": col["type"],
                        "notnull": bool(col["notnull"]),
                        "primary_key": bool(col["pk"]),
                    }
                    for col in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
                ]
                row_count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                tables[table] = {"row_count": int(row_count), "columns": cols}

            metadata = {
                row["key"]: row["value"]
                for row in conn.execute("SELECT key, value FROM dataset_metadata").fetchall()
            }
            fields = [
                dict(row)
                for row in conn.execute(
                    """
                    SELECT column_name, source_header, description, unit, category, missing_sentinel
                    FROM measurement_field_metadata
                    ORDER BY rowid
                    """
                ).fetchall()
            ]
            date_start, date_end, total_rows = conn.execute(
                """
                SELECT MIN(recorded_at), MAX(recorded_at), COUNT(*)
                FROM air_quality_measurements
                """
            ).fetchone()

        return {
            "status": "ok",
            "read_only": True,
            "database_path": str(self.db_path),
            "total_records": int(total_rows),
            "date_range": {"start": date_start, "end": date_end},
            "missing_value_sentinel": MISSING_VALUE_SENTINEL,
            "dataset_metadata": metadata,
            "measurement_fields": fields,
            "tables": tables,
        }

    def get_air_quality_records(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        columns: list[str] | None = None,
        limit: int = DEFAULT_RECORD_LIMIT,
        offset: int = 0,
        only_with_missing_sentinel: bool = False,
        order_by: str = "recorded_at",
        order_dir: str = "ASC",
    ) -> dict[str, Any]:
        """Retrieve actual air-quality measurement rows preserving raw -200 values."""
        start, end = self.validate_date_range(start_date, end_date)
        selected_cols = self.validate_columns(columns)
        valid_limit = self.validate_limit(limit)
        valid_offset = self.validate_offset(offset)

        sort_col = order_by.strip().lower()
        if sort_col not in VALID_SORT_COLUMNS:
            raise ValidationError(
                f"Invalid order_by '{order_by}'. Allowed: {sorted(VALID_SORT_COLUMNS)}."
            )
        sort_dir = order_dir.strip().upper()
        if sort_dir not in VALID_SORT_DIRECTIONS:
            raise ValidationError(
                f"Invalid order_dir '{order_dir}'. Allowed: ASC or DESC."
            )

        clauses: list[str] = []
        params: list[Any] = []
        if start:
            clauses.append("measurement_date >= ?")
            params.append(start)
        if end:
            clauses.append("measurement_date <= ?")
            params.append(end)
        if only_with_missing_sentinel:
            sentinel_checks = " OR ".join(f"{col} = ?" for col in selected_cols)
            clauses.append(f"({sentinel_checks})")
            params.extend([MISSING_VALUE_SENTINEL] * len(selected_cols))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        base_cols = ["id", "measurement_date", "measurement_time", "recorded_at"]
        select_expr = ", ".join([*base_cols, *selected_cols])

        with self._connect_readonly() as conn:
            total_matching = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM air_quality_measurements {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT {select_expr}
                FROM air_quality_measurements
                {where_sql}
                ORDER BY {sort_col} {sort_dir}, id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, valid_limit, valid_offset],
            ).fetchall()
            field_meta = self._load_field_metadata_map(conn)

        records = [dict(row) for row in rows]
        return {
            "status": "ok",
            "filters": {
                "start_date": start,
                "end_date": end,
                "columns": selected_cols,
                "only_with_missing_sentinel": bool(only_with_missing_sentinel),
                "order_by": sort_col,
                "order_dir": sort_dir,
                "limit": valid_limit,
                "offset": valid_offset,
            },
            "missing_value_sentinel": MISSING_VALUE_SENTINEL,
            "total_matching_rows": total_matching,
            "returned_count": len(records),
            "units": {col: field_meta[col]["unit"] for col in selected_cols if col in field_meta},
            "records": records,
        }

    def get_measurement_summary(
        self,
        *,
        columns: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Compute valid-measurement statistics while explicitly excluding -200 sentinels."""
        start, end = self.validate_date_range(start_date, end_date)
        selected_cols = self.validate_columns(columns)
        where_sql, params = self._build_date_where(start, end)

        with self._connect_readonly() as conn:
            field_meta = self._load_field_metadata_map(conn)
            date_start, date_end, total_rows = conn.execute(
                f"""
                SELECT MIN(recorded_at), MAX(recorded_at), COUNT(*)
                FROM air_quality_measurements
                {where_sql}
                """,
                params,
            ).fetchone()
            total_rows = int(total_rows)

            summaries: list[dict[str, Any]] = []
            for col in selected_cols:
                row = conn.execute(
                    f"""
                    SELECT
                        SUM(CASE WHEN {col} IS NOT NULL AND {col} != ? THEN 1 ELSE 0 END) AS valid_count,
                        SUM(CASE WHEN {col} = ? THEN 1 ELSE 0 END) AS sentinel_200_count,
                        SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) AS null_count,
                        MIN(CASE WHEN {col} IS NOT NULL AND {col} != ? THEN {col} END) AS min_valid,
                        MAX(CASE WHEN {col} IS NOT NULL AND {col} != ? THEN {col} END) AS max_valid,
                        AVG(CASE WHEN {col} IS NOT NULL AND {col} != ? THEN {col} END) AS mean_valid
                    FROM air_quality_measurements
                    {where_sql}
                    """,
                    [
                        MISSING_VALUE_SENTINEL,
                        MISSING_VALUE_SENTINEL,
                        MISSING_VALUE_SENTINEL,
                        MISSING_VALUE_SENTINEL,
                        MISSING_VALUE_SENTINEL,
                        *params,
                    ],
                ).fetchone()

                valid_count = int(row["valid_count"] or 0)
                sentinel_count = int(row["sentinel_200_count"] or 0)
                null_count = int(row["null_count"] or 0)
                total_missing = sentinel_count + null_count
                missing_pct = round((total_missing / total_rows) * 100.0, 2) if total_rows else 0.0
                valid_pct = round((valid_count / total_rows) * 100.0, 2) if total_rows else 0.0
                meta = field_meta.get(col, {})

                summaries.append(
                    {
                        "column_name": col,
                        "source_header": meta.get("source_header", col),
                        "unit": meta.get("unit", ""),
                        "category": meta.get("category", ""),
                        "description": meta.get("description", ""),
                        "total_rows": total_rows,
                        "valid_count": valid_count,
                        "valid_percentage": valid_pct,
                        "sentinel_200_count": sentinel_count,
                        "null_count": null_count,
                        "total_missing_count": total_missing,
                        "missing_percentage": missing_pct,
                        "min_valid": round(float(row["min_valid"]), 4)
                        if row["min_valid"] is not None
                        else None,
                        "max_valid": round(float(row["max_valid"]), 4)
                        if row["max_valid"] is not None
                        else None,
                        "mean_valid": round(float(row["mean_valid"]), 4)
                        if row["mean_valid"] is not None
                        else None,
                    }
                )

        return {
            "status": "ok",
            "filters": {"start_date": start, "end_date": end, "columns": selected_cols},
            "date_range": {"start": date_start, "end": date_end},
            "total_rows": total_rows,
            "missing_value_sentinel_excluded_from_stats": MISSING_VALUE_SENTINEL,
            "summaries": summaries,
        }

    def get_missing_value_analysis(
        self,
        *,
        columns: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Quantify -200 sentinel values and SQL NULLs across columns and months."""
        start, end = self.validate_date_range(start_date, end_date)
        selected_cols = self.validate_columns(columns)
        where_sql, params = self._build_date_where(start, end)

        with self._connect_readonly() as conn:
            field_meta = self._load_field_metadata_map(conn)
            total_rows = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM air_quality_measurements {where_sql}",
                    params,
                ).fetchone()[0]
            )

            any_sentinel_expr = " OR ".join(f"{col} = ?" for col in selected_cols)
            any_missing_expr = " OR ".join(f"{col} IS NULL OR {col} = ?" for col in selected_cols)

            rows_with_sentinel = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) FROM air_quality_measurements
                    {where_sql} {"AND" if where_sql else "WHERE"} ({any_sentinel_expr})
                    """,
                    [*params, *([MISSING_VALUE_SENTINEL] * len(selected_cols))],
                ).fetchone()[0]
            ) if total_rows else 0

            rows_with_any_missing = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) FROM air_quality_measurements
                    {where_sql} {"AND" if where_sql else "WHERE"} ({any_missing_expr})
                    """,
                    [*params, *([MISSING_VALUE_SENTINEL] * len(selected_cols))],
                ).fetchone()[0]
            ) if total_rows else 0

            complete_rows = total_rows - rows_with_any_missing
            column_breakdown: list[dict[str, Any]] = []
            total_sentinel_cells = 0
            total_null_cells = 0

            for col in selected_cols:
                row = conn.execute(
                    f"""
                    SELECT
                        SUM(CASE WHEN {col} = ? THEN 1 ELSE 0 END) AS sentinel_200_count,
                        SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) AS null_count,
                        SUM(CASE WHEN {col} IS NOT NULL AND {col} != ? THEN 1 ELSE 0 END) AS valid_count
                    FROM air_quality_measurements
                    {where_sql}
                    """,
                    [MISSING_VALUE_SENTINEL, MISSING_VALUE_SENTINEL, *params],
                ).fetchone()
                sentinel_count = int(row["sentinel_200_count"] or 0)
                null_count = int(row["null_count"] or 0)
                valid_count = int(row["valid_count"] or 0)
                missing_count = sentinel_count + null_count
                missing_pct = round((missing_count / total_rows) * 100.0, 2) if total_rows else 0.0
                completeness_pct = round((valid_count / total_rows) * 100.0, 2) if total_rows else 0.0

                total_sentinel_cells += sentinel_count
                total_null_cells += null_count
                meta = field_meta.get(col, {})
                column_breakdown.append(
                    {
                        "column_name": col,
                        "source_header": meta.get("source_header", col),
                        "unit": meta.get("unit", ""),
                        "total_rows": total_rows,
                        "valid_count": valid_count,
                        "sentinel_200_count": sentinel_count,
                        "null_count": null_count,
                        "total_missing_count": missing_count,
                        "missing_percentage": missing_pct,
                        "completeness_percentage": completeness_pct,
                    }
                )

            column_breakdown.sort(
                key=lambda item: (-item["missing_percentage"], item["column_name"])
            )

            sentinel_sum_sql = " + ".join(
                f"CASE WHEN {col} = ? THEN 1 ELSE 0 END" for col in selected_cols
            )
            monthly_rows = conn.execute(
                f"""
                SELECT
                    substr(measurement_date, 1, 7) AS year_month,
                    COUNT(*) AS row_count,
                    SUM(CASE WHEN ({any_sentinel_expr}) THEN 1 ELSE 0 END) AS rows_with_sentinel_200,
                    SUM({sentinel_sum_sql}) AS sentinel_200_cells
                FROM air_quality_measurements
                {where_sql}
                GROUP BY substr(measurement_date, 1, 7)
                ORDER BY year_month ASC
                """,
                [
                    *([MISSING_VALUE_SENTINEL] * len(selected_cols)),
                    *([MISSING_VALUE_SENTINEL] * len(selected_cols)),
                    *params,
                ],
            ).fetchall()

            monthly_breakdown = []
            col_count = len(selected_cols)
            for mrow in monthly_rows:
                m_rows = int(mrow["row_count"])
                m_cells = m_rows * col_count
                m_sentinels = int(mrow["sentinel_200_cells"] or 0)
                monthly_breakdown.append(
                    {
                        "year_month": mrow["year_month"],
                        "total_rows": m_rows,
                        "rows_with_sentinel_200": int(mrow["rows_with_sentinel_200"] or 0),
                        "sentinel_200_cells": m_sentinels,
                        "sentinel_cell_percentage": round((m_sentinels / m_cells) * 100.0, 2)
                        if m_cells
                        else 0.0,
                    }
                )

        total_cells = total_rows * len(selected_cols)
        total_missing_cells = total_sentinel_cells + total_null_cells
        return {
            "status": "ok",
            "filters": {"start_date": start, "end_date": end, "columns": selected_cols},
            "missing_value_sentinel": MISSING_VALUE_SENTINEL,
            "total_rows": total_rows,
            "columns_analyzed": len(selected_cols),
            "total_measurement_cells": total_cells,
            "total_sentinel_200_cells": total_sentinel_cells,
            "total_null_cells": total_null_cells,
            "total_missing_cells": total_missing_cells,
            "overall_missing_cell_percentage": round(
                (total_missing_cells / total_cells) * 100.0, 2
            )
            if total_cells
            else 0.0,
            "rows_with_sentinel_200": rows_with_sentinel,
            "rows_with_sentinel_200_percentage": round(
                (rows_with_sentinel / total_rows) * 100.0, 2
            )
            if total_rows
            else 0.0,
            "complete_rows": complete_rows,
            "complete_rows_percentage": round((complete_rows / total_rows) * 100.0, 2)
            if total_rows
            else 0.0,
            "column_breakdown": column_breakdown,
            "monthly_breakdown": monthly_breakdown,
        }

    def get_data_quality_sample_records(
        self,
        *,
        column_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Return actual records with -200 sentinel markers alongside complete valid examples."""
        start, end = self.validate_date_range(start_date, end_date)
        valid_limit = self.validate_limit(limit, max_limit=50)

        target_col: str | None = None
        if column_name is not None and column_name.strip():
            target_col = self.validate_columns([column_name])[0]

        base_cols = ["id", "measurement_date", "measurement_time", "recorded_at"]
        select_expr = ", ".join([*base_cols, *MEASUREMENT_COLUMNS])

        clauses: list[str] = []
        params: list[Any] = []
        if start:
            clauses.append("measurement_date >= ?")
            params.append(start)
        if end:
            clauses.append("measurement_date <= ?")
            params.append(end)

        if target_col:
            sentinel_clause = f"{target_col} = ?"
            sentinel_params = [MISSING_VALUE_SENTINEL]
        else:
            sentinel_clause = "(" + " OR ".join(f"{c} = ?" for c in MEASUREMENT_COLUMNS) + ")"
            sentinel_params = [MISSING_VALUE_SENTINEL] * len(MEASUREMENT_COLUMNS)

        missing_where = "WHERE " + " AND ".join([*clauses, sentinel_clause])
        complete_clause = " AND ".join(
            f"({c} IS NOT NULL AND {c} != ?)" for c in MEASUREMENT_COLUMNS
        )
        complete_where = "WHERE " + " AND ".join([*clauses, complete_clause])
        complete_params = [*params, *([MISSING_VALUE_SENTINEL] * len(MEASUREMENT_COLUMNS))]

        with self._connect_readonly() as conn:
            missing_rows = conn.execute(
                f"""
                SELECT {select_expr}
                FROM air_quality_measurements
                {missing_where}
                ORDER BY recorded_at ASC
                LIMIT ?
                """,
                [*params, *sentinel_params, valid_limit],
            ).fetchall()

            valid_sample_limit = min(5, valid_limit)
            valid_rows = conn.execute(
                f"""
                SELECT {select_expr}
                FROM air_quality_measurements
                {complete_where}
                ORDER BY recorded_at ASC
                LIMIT ?
                """,
                [*complete_params, valid_sample_limit],
            ).fetchall()

        missing_records = []
        for row in missing_rows:
            row_dict = dict(row)
            sentinel_cols = [
                col for col in MEASUREMENT_COLUMNS if row_dict.get(col) == MISSING_VALUE_SENTINEL
            ]
            row_dict["sentinel_200_columns"] = sentinel_cols
            missing_records.append(row_dict)

        return {
            "status": "ok",
            "filters": {
                "column_name": target_col,
                "start_date": start,
                "end_date": end,
                "limit": valid_limit,
            },
            "missing_value_sentinel": MISSING_VALUE_SENTINEL,
            "records_with_sentinel_200_count": len(missing_records),
            "records_with_sentinel_200": missing_records,
            "complete_valid_sample_count": len(valid_rows),
            "complete_valid_sample_records": [dict(r) for r in valid_rows],
        }
