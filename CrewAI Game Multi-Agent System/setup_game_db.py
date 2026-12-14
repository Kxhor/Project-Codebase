"""Setup script to build the SQLite game database from the public RAWG Video Games Dataset.

Dataset Source:
    Name: RAWG Video Games Dataset (atalaydenknalbant/video-games-dataset)
    URL:  https://huggingface.co/datasets/atalaydenknalbant/video-games-dataset
    File: videogames_data.parquet
    License / Usage Terms:
        CC0-1.0 (Public Domain Dedication) on Hugging Face; underlying game metadata
        was collected from the RAWG Video Games Database API (https://rawg.io/apidocs).

How it works:
    Reads ONLY the required metadata columns directly from the remote Parquet file
    using HTTP Range requests (Parquet column projection), avoiding downloading
    multi-hundred-megabyte HTML descriptions and screenshot blobs. Preserves original
    RAWG game IDs, slugs, and official titles verbatim.
"""

from __future__ import annotations

import argparse
import io
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests

from config import (
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_PARQUET_URL,
    DATASET_SOURCE_URL,
    DEFAULT_DB_PATH,
)
from database import format_pipe_list, normalize_text

SELECTED_COLUMNS: list[str] = [
    "id",
    "slug",
    "name",
    "released",
    "rating",
    "ratings_count",
    "metacritic",
    "playtime",
    "added",
    "platforms",
    "genres",
    "developers",
    "publishers",
    "esrb_rating",
]


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, timeout: int = 60) -> None:
        self.url = url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "CrewAI-Game-MultiAgent-Setup/1.0"})
        self._pos = 0
        self._size = self._fetch_content_length()

    def _fetch_content_length(self) -> int:
        response = self.session.head(
            self.url, allow_redirects=True, timeout=self.timeout
        )
        response.raise_for_status()
        # Follow redirect to final CDN URL for faster range requests
        self.url = response.url
        content_length = response.headers.get("Content-Length")
        if content_length is not None:
            return int(content_length)
        # Fallback: probe first byte and inspect Content-Range header
        probe = self.session.get(
            self.url, headers={"Range": "bytes=0-0"}, timeout=self.timeout
        )
        probe.raise_for_status()
        content_range = probe.headers.get("Content-Range", "")
        if "/" in content_range:
            return int(content_range.split("/")[-1])
        raise RuntimeError(f"Could not determine remote file size for {self.url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Seek position cannot be negative")
        self._pos = new_pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            if size == 0:
                return b""
            end = min(self._pos + size - 1, self._size - 1)
        headers = {"Range": f"bytes={self._pos}-{end}"}
        response = self.session.get(self.url, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        chunk = response.content
        self._pos += len(chunk)
        return chunk

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        count = len(data)
        b[:count] = data
        return count

    def close(self) -> None:
        self.session.close()
        super().close()


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def _clean_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        num = float(value)
        if num != num:  # NaN check
            return None
        return int(round(num))
    except (TypeError, ValueError):
        return None


def _clean_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
        if num != num:  # NaN check
            return None
        return round(num, 2)
    except (TypeError, ValueError):
        return None


def _parse_esrb_rating(value: Any) -> str | None:
    text = _clean_str(value)
    if not text:
        return None
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("name"):
                return str(parsed["name"]).strip()
        except json.JSONDecodeError:
            pass
    return text


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS games;
        DROP TABLE IF EXISTS dataset_metadata;

        CREATE TABLE games (
            game_id INTEGER PRIMARY KEY,
            slug TEXT NOT NULL,
            title TEXT NOT NULL,
            title_normalized TEXT NOT NULL,
            released TEXT,
            rating REAL,
            ratings_count INTEGER,
            metacritic INTEGER,
            playtime INTEGER,
            added INTEGER,
            platforms TEXT,
            genres TEXT,
            developers TEXT,
            publishers TEXT,
            esrb_rating TEXT
        );

        CREATE TABLE dataset_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE INDEX idx_games_title_lower ON games(LOWER(title));
        CREATE INDEX idx_games_title_normalized ON games(title_normalized);
        CREATE INDEX idx_games_added ON games(added DESC);
        """
    )


def build_game_database(
    db_path: Path = DEFAULT_DB_PATH,
    parquet_source: str | Path = DATASET_PARQUET_URL,
    min_ratings_count: int = 1,
    force: bool = False,
) -> dict[str, Any]:
    """Create and populate the SQLite game database from genuine RAWG Parquet data."""
    db_path = Path(db_path)
    if db_path.exists() and not force:
        print(f"Database already exists at: {db_path}")
        print("Use --force to rebuild the database from the source dataset.")
        with sqlite3.connect(str(db_path)) as conn:
            count = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        return {"db_path": str(db_path), "total_records": int(count), "rebuilt": False}

    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_db_path = db_path.with_suffix(".db.tmp")
    if temp_db_path.exists():
        temp_db_path.unlink()

    print(f"Dataset source : {DATASET_NAME}")
    print(f"Parquet URL    : {parquet_source}")
    print(f"Filter criteria: ratings_count >= {min_ratings_count} (verified rated RAWG games)")
    print("Opening Parquet metadata via column projection...")

    is_remote = str(parquet_source).startswith(("http://", "https://"))
    source_handle: Any = (
        HttpRangeFile(str(parquet_source)) if is_remote else str(parquet_source)
    )

    inserted = 0
    scanned = 0
    try:
        parquet_file = pq.ParquetFile(source_handle)
        num_row_groups = parquet_file.num_row_groups
        print(
            f"Parquet opened: {parquet_file.metadata.num_rows:,} total source rows "
            f"across {num_row_groups} row group(s)."
        )

        conn = sqlite3.connect(str(temp_db_path))
        try:
            conn.execute("PRAGMA journal_mode = OFF;")
            conn.execute("PRAGMA synchronous = OFF;")
            _create_schema(conn)

            insert_sql = """
                INSERT OR REPLACE INTO games (
                    game_id, slug, title, title_normalized, released,
                    rating, ratings_count, metacritic, playtime, added,
                    platforms, genres, developers, publishers, esrb_rating
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """

            for rg_idx in range(num_row_groups):
                table = parquet_file.read_row_group(rg_idx, columns=SELECTED_COLUMNS)
                cols = {col: table[col].to_pylist() for col in SELECTED_COLUMNS}
                group_len = len(cols["id"])
                scanned += group_len

                batch: list[tuple[Any, ...]] = []
                for i in range(group_len):
                    ratings_count = _clean_int(cols["ratings_count"][i]) or 0
                    if ratings_count < min_ratings_count:
                        continue

                    game_id = _clean_int(cols["id"][i])
                    title = _clean_str(cols["name"][i])
                    slug = _clean_str(cols["slug"][i])
                    if game_id is None or not title or not slug:
                        continue

                    batch.append(
                        (
                            game_id,
                            slug,
                            title,
                            normalize_text(title),
                            _clean_str(cols["released"][i]),
                            _clean_float(cols["rating"][i]),
                            ratings_count,
                            _clean_int(cols["metacritic"][i]),
                            _clean_int(cols["playtime"][i]),
                            _clean_int(cols["added"][i]),
                            format_pipe_list(cols["platforms"][i]),
                            format_pipe_list(cols["genres"][i]),
                            format_pipe_list(cols["developers"][i]),
                            format_pipe_list(cols["publishers"][i]),
                            _parse_esrb_rating(cols["esrb_rating"][i]),
                        )
                    )

                if batch:
                    conn.executemany(insert_sql, batch)
                    inserted += len(batch)

                if (rg_idx + 1) % 2 == 0 or (rg_idx + 1) == num_row_groups:
                    print(
                        f"  Processed row group {rg_idx + 1}/{num_row_groups} "
                        f"(scanned={scanned:,}, inserted={inserted:,})"
                    )

            metadata_rows = [
                ("dataset_name", DATASET_NAME),
                ("source_url", DATASET_SOURCE_URL),
                ("parquet_url", str(parquet_source)),
                ("license", DATASET_LICENSE),
                ("filter_criteria", f"ratings_count >= {min_ratings_count}"),
                ("source_rows_scanned", str(scanned)),
                ("total_records", str(inserted)),
                ("created_at_utc", datetime.now(timezone.utc).isoformat()),
            ]
            conn.executemany(
                "INSERT INTO dataset_metadata (key, value) VALUES (?, ?)", metadata_rows
            )
            conn.commit()
            conn.execute("ANALYZE;")
            conn.commit()
        finally:
            conn.close()
    finally:
        if isinstance(source_handle, HttpRangeFile):
            source_handle.close()

    if db_path.exists():
        db_path.unlink()
    temp_db_path.rename(db_path)

    print(f"\nSQLite game database successfully created at: {db_path}")
    print(f"Total genuine game records stored: {inserted:,}")
    return {
        "db_path": str(db_path),
        "total_records": inserted,
        "source_rows_scanned": scanned,
        "rebuilt": True,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the SQLite game database from the public RAWG Video Games Dataset."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Output SQLite database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--parquet-source",
        type=str,
        default=DATASET_PARQUET_URL,
        help="Remote Hugging Face Parquet URL or local Parquet file path.",
    )
    parser.add_argument(
        "--min-ratings-count",
        type=int,
        default=1,
        help="Minimum RAWG ratings_count filter (default: 1).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the SQLite database even if it already exists.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build_game_database(
            db_path=args.db_path,
            parquet_source=args.parquet_source,
            min_ratings_count=args.min_ratings_count,
            force=args.force,
        )
        return 0
    except Exception as exc:
        print(f"ERROR: Failed to build game database: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
