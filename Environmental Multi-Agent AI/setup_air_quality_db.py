"""Download and import the official UCI Air Quality dataset into SQLite.

Dataset:
    UCI Machine Learning Repository — Air Quality (ID 360)
    Authors: Saverio De Vito, Ettore Massera, Marco Piga, Luca Martinotto,
             Girolamo Di Francia (ENEA, 2008)
    DOI: 10.24432/C59K5F
    License: Creative Commons Attribution 4.0 International (CC BY 4.0)
    Official URL: https://archive.ics.uci.edu/static/public/360/air+quality.zip

Missing-Value Sentinel:
    Per official UCI documentation, missing sensor/analyzer measurements are
    tagged with ``-200``. This script preserves every raw value verbatim,
    including ``-200``, without deletion or imputation.

Default Output:
    ../shared_data/air_quality.db (relative to this project directory)
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sqlite3
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_DIR.parent / "shared_data" / "air_quality.db"
DEFAULT_ARCHIVE_DIR = PROJECT_DIR.parent / "shared_data"
ARCHIVE_FILENAME = "AirQualityUCI.zip"
CSV_FILENAME = "AirQualityUCI.csv"

MISSING_VALUE_SENTINEL = -200.0

DATASET_URLS = (
    "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip",
)

FIELD_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "column_name": "co_gt",
        "source_header": "CO(GT)",
        "description": "True hourly averaged concentration CO (reference analyzer)",
        "unit": "mg/m^3",
        "category": "reference_analyzer",
    },
    {
        "column_name": "pt08_s1_co",
        "source_header": "PT08.S1(CO)",
        "description": "PT08.S1 tin oxide hourly averaged sensor response (nominally CO targeted)",
        "unit": "sensor_response",
        "category": "sensor_response",
    },
    {
        "column_name": "nmhc_gt",
        "source_header": "NMHC(GT)",
        "description": "True hourly averaged Non-Methanic HydroCarbons concentration (reference analyzer)",
        "unit": "microg/m^3",
        "category": "reference_analyzer",
    },
    {
        "column_name": "c6h6_gt",
        "source_header": "C6H6(GT)",
        "description": "True hourly averaged Benzene concentration (reference analyzer)",
        "unit": "microg/m^3",
        "category": "reference_analyzer",
    },
    {
        "column_name": "pt08_s2_nmhc",
        "source_header": "PT08.S2(NMHC)",
        "description": "PT08.S2 titania hourly averaged sensor response (nominally NMHC targeted)",
        "unit": "sensor_response",
        "category": "sensor_response",
    },
    {
        "column_name": "nox_gt",
        "source_header": "NOx(GT)",
        "description": "True hourly averaged NOx concentration (reference analyzer)",
        "unit": "ppb",
        "category": "reference_analyzer",
    },
    {
        "column_name": "pt08_s3_nox",
        "source_header": "PT08.S3(NOx)",
        "description": "PT08.S3 tungsten oxide hourly averaged sensor response (nominally NOx targeted)",
        "unit": "sensor_response",
        "category": "sensor_response",
    },
    {
        "column_name": "no2_gt",
        "source_header": "NO2(GT)",
        "description": "True hourly averaged NO2 concentration (reference analyzer)",
        "unit": "microg/m^3",
        "category": "reference_analyzer",
    },
    {
        "column_name": "pt08_s4_no2",
        "source_header": "PT08.S4(NO2)",
        "description": "PT08.S4 tungsten oxide hourly averaged sensor response (nominally NO2 targeted)",
        "unit": "sensor_response",
        "category": "sensor_response",
    },
    {
        "column_name": "pt08_s5_o3",
        "source_header": "PT08.S5(O3)",
        "description": "PT08.S5 indium oxide hourly averaged sensor response (nominally O3 targeted)",
        "unit": "sensor_response",
        "category": "sensor_response",
    },
    {
        "column_name": "temperature_c",
        "source_header": "T",
        "description": "Ambient temperature",
        "unit": "degC",
        "category": "meteorological",
    },
    {
        "column_name": "relative_humidity_pct",
        "source_header": "RH",
        "description": "Relative humidity",
        "unit": "%",
        "category": "meteorological",
    },
    {
        "column_name": "absolute_humidity",
        "source_header": "AH",
        "description": "Absolute humidity",
        "unit": "AH_index",
        "category": "meteorological",
    },
)


def parse_european_float(raw_value: str) -> float | None:
    """Parse a European-decimal numeric string, preserving -200 verbatim."""
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    normalized = cleaned.replace(",", ".")
    return float(normalized)


def parse_uci_datetime(raw_date: str, raw_time: str) -> tuple[str, str, str]:
    """Convert UCI DD/MM/YYYY and HH.MM.SS strings to ISO-8601 strings."""
    dt = datetime.strptime(f"{raw_date.strip()} {raw_time.strip()}", "%d/%m/%Y %H.%M.%S")
    iso_date = dt.strftime("%Y-%m-%d")
    iso_time = dt.strftime("%H:%M:%S")
    return iso_date, iso_time, f"{iso_date} {iso_time}"


def download_archive(archive_path: Path) -> str:
    """Download the official UCI Air Quality ZIP archive and return the URL used."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for url in DATASET_URLS:
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Environmental-Multi-Agent-AI/1.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not data:
                raise ValueError(f"Empty response received from {url}")
            archive_path.write_bytes(data)
            with zipfile.ZipFile(archive_path, "r") as zf:
                names = zf.namelist()
                if not any(name.endswith(CSV_FILENAME) for name in names):
                    raise ValueError(f"Archive from {url} does not contain {CSV_FILENAME}: {names}")
            return url
        except (urllib.error.URLError, TimeoutError, ValueError, zipfile.BadZipFile) as exc:
            last_error = exc
            if archive_path.exists():
                archive_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download UCI Air Quality dataset from all mirrors: {last_error}")


def extract_csv_text(archive_path: Path) -> str:
    """Read AirQualityUCI.csv from the downloaded ZIP archive."""
    with zipfile.ZipFile(archive_path, "r") as zf:
        csv_member = next(
            (name for name in zf.namelist() if name.endswith(CSV_FILENAME)),
            None,
        )
        if csv_member is None:
            raise FileNotFoundError(f"{CSV_FILENAME} not found inside {archive_path}")
        raw_bytes = zf.read(csv_member)
    return raw_bytes.decode("utf-8-sig")


def parse_air_quality_csv(csv_text: str) -> list[tuple[Any, ...]]:
    """Parse AirQualityUCI.csv rows while preserving raw values including -200.

    Trailing completely empty rows in the official UCI CSV (caused by empty
    spreadsheet rows exported as ``;;;;;;;;;;;;;;;;``) are skipped because they
    have neither Date nor Time nor measurements.
    """
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")

    required_headers = {"Date", "Time", *(f["source_header"] for f in FIELD_DEFINITIONS)}
    present_headers = {h.strip() for h in reader.fieldnames if h}
    missing_headers = required_headers - present_headers
    if missing_headers:
        raise ValueError(f"CSV missing expected UCI columns: {sorted(missing_headers)}")

    records: list[tuple[Any, ...]] = []
    for row in reader:
        raw_date = (row.get("Date") or "").strip()
        raw_time = (row.get("Time") or "").strip()
        if not raw_date and not raw_time:
            # Official UCI CSV ends with blank semicolon-only rows.
            continue
        if not raw_date or not raw_time:
            raise ValueError(f"Incomplete timestamp row encountered: Date={raw_date!r}, Time={raw_time!r}")

        iso_date, iso_time, recorded_at = parse_uci_datetime(raw_date, raw_time)
        numeric_values = [
            parse_european_float(row.get(field["source_header"]) or "")
            for field in FIELD_DEFINITIONS
        ]
        records.append((iso_date, iso_time, recorded_at, raw_date, raw_time, *numeric_values))

    if not records:
        raise ValueError("No valid air-quality measurement rows were parsed from the CSV.")
    return records


def is_valid_database(db_path: Path) -> bool:
    """Return True if air_quality.db already exists and has populated records."""
    if not db_path.exists() or db_path.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = {
                row[0]
                for row in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            required = {"air_quality_measurements", "dataset_metadata", "measurement_field_metadata"}
            if not required.issubset(tables):
                return False
            count = cur.execute("SELECT COUNT(*) FROM air_quality_measurements").fetchone()[0]
            return isinstance(count, int) and count > 0
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def build_sqlite_database(
    records: list[tuple[Any, ...]],
    db_path: Path,
    source_url: str,
) -> dict[str, Any]:
    """Create air_quality.db atomically via a temporary file."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = db_path.with_suffix(".db.tmp")
    if temp_path.exists():
        temp_path.unlink()

    conn = sqlite3.connect(temp_path)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode = DELETE;")
        cur.execute("PRAGMA synchronous = FULL;")

        cur.execute(
            """
            CREATE TABLE air_quality_measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                measurement_date TEXT NOT NULL,
                measurement_time TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                raw_date TEXT NOT NULL,
                raw_time TEXT NOT NULL,
                co_gt REAL,
                pt08_s1_co REAL,
                nmhc_gt REAL,
                c6h6_gt REAL,
                pt08_s2_nmhc REAL,
                nox_gt REAL,
                pt08_s3_nox REAL,
                no2_gt REAL,
                pt08_s4_no2 REAL,
                pt08_s5_o3 REAL,
                temperature_c REAL,
                relative_humidity_pct REAL,
                absolute_humidity REAL
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE measurement_field_metadata (
                column_name TEXT PRIMARY KEY,
                source_header TEXT NOT NULL,
                description TEXT NOT NULL,
                unit TEXT NOT NULL,
                category TEXT NOT NULL,
                missing_sentinel REAL NOT NULL
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE dataset_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        cur.executemany(
            """
            INSERT INTO air_quality_measurements (
                measurement_date,
                measurement_time,
                recorded_at,
                raw_date,
                raw_time,
                co_gt,
                pt08_s1_co,
                nmhc_gt,
                c6h6_gt,
                pt08_s2_nmhc,
                nox_gt,
                pt08_s3_nox,
                no2_gt,
                pt08_s4_no2,
                pt08_s5_o3,
                temperature_c,
                relative_humidity_pct,
                absolute_humidity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            records,
        )

        cur.executemany(
            """
            INSERT INTO measurement_field_metadata (
                column_name, source_header, description, unit, category, missing_sentinel
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            [
                (
                    field["column_name"],
                    field["source_header"],
                    field["description"],
                    field["unit"],
                    field["category"],
                    MISSING_VALUE_SENTINEL,
                )
                for field in FIELD_DEFINITIONS
            ],
        )

        min_recorded, max_recorded = cur.execute(
            "SELECT MIN(recorded_at), MAX(recorded_at) FROM air_quality_measurements"
        ).fetchone()

        total_sentinel_cells = 0
        for field in FIELD_DEFINITIONS:
            col = field["column_name"]
            count_val = cur.execute(
                f"SELECT COUNT(*) FROM air_quality_measurements WHERE {col} = ?",
                (MISSING_VALUE_SENTINEL,),
            ).fetchone()[0]
            total_sentinel_cells += int(count_val)

        metadata_rows = [
            ("dataset_name", "UCI Air Quality Dataset"),
            ("uci_repository_id", "360"),
            ("doi", "10.24432/C59K5F"),
            ("source_url", source_url),
            ("source_file", CSV_FILENAME),
            ("license", "Creative Commons Attribution 4.0 International (CC BY 4.0)"),
            (
                "citation",
                "De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). "
                "On field calibration of an electronic nose for benzene estimation in an urban "
                "pollution monitoring scenario. Sensors and Actuators B: Chemical, 129(2), 750-757.",
            ),
            ("missing_value_sentinel", "-200"),
            (
                "missing_value_documentation",
                "Official UCI Air Quality documentation specifies that missing measurements "
                "are tagged with -200. Raw -200 values are preserved verbatim in SQLite.",
            ),
            ("total_records", str(len(records))),
            ("total_sentinel_200_cells", str(total_sentinel_cells)),
            ("date_range_start", str(min_recorded)),
            ("date_range_end", str(max_recorded)),
            ("imported_at_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
        ]
        cur.executemany(
            "INSERT INTO dataset_metadata (key, value) VALUES (?, ?);",
            metadata_rows,
        )

        cur.execute("CREATE INDEX idx_aq_recorded_at ON air_quality_measurements(recorded_at);")
        cur.execute("CREATE INDEX idx_aq_date ON air_quality_measurements(measurement_date);")
        cur.execute("CREATE INDEX idx_aq_co_gt ON air_quality_measurements(co_gt);")
        cur.execute("CREATE INDEX idx_aq_no2_gt ON air_quality_measurements(no2_gt);")
        cur.execute("CREATE INDEX idx_aq_c6h6_gt ON air_quality_measurements(c6h6_gt);")
        cur.execute("ANALYZE;")
        conn.commit()
    finally:
        conn.close()

    os.replace(temp_path, db_path)
    return {
        "db_path": str(db_path),
        "total_records": len(records),
        "total_sentinel_200_cells": total_sentinel_cells,
        "date_range_start": min_recorded,
        "date_range_end": max_recorded,
        "source_url": source_url,
    }


def setup_database(
    db_path: Path = DEFAULT_DB_PATH,
    *,
    force: bool = False,
    keep_zip: bool = False,
    local_csv: Path | None = None,
) -> dict[str, Any]:
    """Ensure air_quality.db exists and is populated with authentic UCI Air Quality records."""
    db_path = Path(db_path).resolve()
    if not force and is_valid_database(db_path):
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            total = conn.execute("SELECT COUNT(*) FROM air_quality_measurements").fetchone()[0]
            date_start, date_end = conn.execute(
                "SELECT MIN(recorded_at), MAX(recorded_at) FROM air_quality_measurements"
            ).fetchone()
        finally:
            conn.close()
        return {
            "status": "already_exists",
            "db_path": str(db_path),
            "total_records": total,
            "date_range_start": date_start,
            "date_range_end": date_end,
        }

    if local_csv is not None:
        csv_text = Path(local_csv).read_text(encoding="utf-8-sig")
        source_url = f"local:{Path(local_csv).resolve()}"
    else:
        archive_path = db_path.parent / ARCHIVE_FILENAME
        source_url = download_archive(archive_path)
        try:
            csv_text = extract_csv_text(archive_path)
        finally:
            if not keep_zip and archive_path.exists():
                archive_path.unlink(missing_ok=True)

    records = parse_air_quality_csv(csv_text)
    result = build_sqlite_database(records, db_path=db_path, source_url=source_url)
    result["status"] = "created"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and import the official UCI Air Quality dataset into SQLite."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.environ.get("AIR_QUALITY_DB_PATH", str(DEFAULT_DB_PATH))),
        help=f"Target SQLite database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the SQLite database even if a valid one already exists.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded AirQualityUCI.zip archive after importing.",
    )
    parser.add_argument(
        "--local-csv",
        type=Path,
        default=None,
        help="Optional local path to AirQualityUCI.csv instead of downloading from UCI.",
    )
    args = parser.parse_args(argv)

    summary = setup_database(
        db_path=args.db_path,
        force=args.force,
        keep_zip=args.keep_zip,
        local_csv=args.local_csv,
    )
    print(f"Status: {summary['status']}")
    print(f"Database: {summary['db_path']}")
    print(f"Total records: {summary['total_records']}")
    print(f"Date range: {summary['date_range_start']} to {summary['date_range_end']}")
    if "total_sentinel_200_cells" in summary:
        print(f"Total -200 sentinel cells preserved: {summary['total_sentinel_200_cells']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
