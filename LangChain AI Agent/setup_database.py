"""Prepare the shared MovieLens 25M SQLite database.

Downloads the official MovieLens 25M dataset from GroupLens if needed,
extracts movies.csv and ratings.csv, imports all records into SQLite using
streaming batch insertion, and creates indexes for efficient analytical queries.

Default shared database path:
    <Project Codebase>/shared_data/movielens.db
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterator

import requests

MOVIELENS_25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
REQUIRED_CSV_MEMBERS = ("ml-25m/movies.csv", "ml-25m/ratings.csv")
DEFAULT_MOVIE_BATCH_SIZE = 10_000
DEFAULT_RATING_BATCH_SIZE = 100_000
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def get_default_db_path() -> Path:
    """Return the default shared MovieLens SQLite database path."""
    env_override = os.environ.get("MOVIELENS_DB_PATH")
    if env_override:
        return Path(env_override).expanduser().resolve()
    project_root = Path(__file__).resolve().parent
    return project_root.parent / "shared_data" / "movielens.db"


def get_database_counts(db_path: Path) -> tuple[int, int]:
    """Return (movie_count, rating_count) by querying an existing SQLite DB."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        tables = {
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "movies" not in tables or "ratings" not in tables:
            raise ValueError(
                f"Database at {db_path} is missing required tables ('movies', 'ratings')."
            )
        movie_count = cur.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
        rating_count = cur.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
        return int(movie_count), int(rating_count)
    finally:
        conn.close()


def is_valid_database(db_path: Path) -> bool:
    """Check whether db_path exists and contains populated movies & ratings tables."""
    if not db_path.is_file() or db_path.stat().st_size == 0:
        return False
    try:
        movie_count, rating_count = get_database_counts(db_path)
        return movie_count > 0 and rating_count > 0
    except (sqlite3.Error, ValueError):
        return False


def download_dataset(zip_path: Path, url: str = MOVIELENS_25M_URL) -> Path:
    """Stream-download the official MovieLens 25M zip archive."""
    if zip_path.is_file() and zipfile.is_zipfile(zip_path):
        print(f"Reusing existing archive: {zip_path}")
        return zip_path

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = zip_path.with_suffix(".zip.part")

    print(f"Downloading official MovieLens 25M dataset from:\n  {url}")
    start_time = time.perf_counter()

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))
        downloaded = 0
        last_report_pct = -1

        with part_path.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = int(downloaded * 100 / total_bytes)
                    if pct >= last_report_pct + 5 or pct == 100:
                        last_report_pct = pct
                        mb_done = downloaded / (1024 * 1024)
                        mb_total = total_bytes / (1024 * 1024)
                        print(
                            f"  Download progress: {pct:3d}% ({mb_done:.1f} / {mb_total:.1f} MB)",
                            flush=True,
                        )

    if not zipfile.is_zipfile(part_path):
        part_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is not a valid ZIP archive.")

    part_path.replace(zip_path)
    elapsed = time.perf_counter() - start_time
    print(f"Download completed in {elapsed:.1f}s -> {zip_path}")
    return zip_path


def extract_required_csvs(zip_path: Path, extract_dir: Path) -> tuple[Path, Path]:
    """Extract movies.csv and ratings.csv from the MovieLens 25M archive."""
    movies_csv = extract_dir / "ml-25m" / "movies.csv"
    ratings_csv = extract_dir / "ml-25m" / "ratings.csv"

    if (
        movies_csv.is_file()
        and movies_csv.stat().st_size > 0
        and ratings_csv.is_file()
        and ratings_csv.stat().st_size > 0
    ):
        print(f"Reusing extracted CSV files in: {extract_dir / 'ml-25m'}")
        return movies_csv, ratings_csv

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting required CSV files from {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        available = set(zf.namelist())
        for member in REQUIRED_CSV_MEMBERS:
            if member not in available:
                raise FileNotFoundError(
                    f"Expected archive member '{member}' not found in {zip_path}."
                )
            print(f"  Extracting {member}...", flush=True)
            zf.extract(member, path=extract_dir)

    return movies_csv, ratings_csv


def _iter_movie_batches(
    movies_csv: Path, batch_size: int = DEFAULT_MOVIE_BATCH_SIZE
) -> Iterator[list[tuple[int, str, str]]]:
    """Yield batches of (movie_id, title, genres) without loading all rows into RAM."""
    batch: list[tuple[int, str, str]] = []
    with movies_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or [h.strip() for h in header[:3]] != [
            "movieId",
            "title",
            "genres",
        ]:
            raise ValueError(f"Unexpected movies.csv header: {header}")

        for row in reader:
            if len(row) < 3:
                continue
            batch.append((int(row[0]), row[1], row[2]))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def _iter_rating_batches(
    ratings_csv: Path, batch_size: int = DEFAULT_RATING_BATCH_SIZE
) -> Iterator[list[tuple[int, int, float, int]]]:
    """Yield batches of (user_id, movie_id, rating, timestamp) lazily."""
    batch: list[tuple[int, int, float, int]] = []
    with ratings_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or [h.strip() for h in header[:4]] != [
            "userId",
            "movieId",
            "rating",
            "timestamp",
        ]:
            raise ValueError(f"Unexpected ratings.csv header: {header}")

        for row in reader:
            if len(row) < 4:
                continue
            batch.append((int(row[0]), int(row[1]), float(row[2]), int(row[3])))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def build_sqlite_database(
    movies_csv: Path,
    ratings_csv: Path,
    db_path: Path,
    movie_batch_size: int = DEFAULT_MOVIE_BATCH_SIZE,
    rating_batch_size: int = DEFAULT_RATING_BATCH_SIZE,
) -> tuple[int, int]:
    """Build SQLite database from MovieLens CSV files using batch insertion."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_db_path = db_path.with_suffix(".db.tmp")
    if temp_db_path.exists():
        temp_db_path.unlink()

    build_start = time.perf_counter()
    conn = sqlite3.connect(temp_db_path)
    try:
        # Tune SQLite for safe, fast one-time bulk load into a temporary file.
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -131072;")  # 128 MiB cache

        conn.executescript(
            """
            CREATE TABLE movies (
                movie_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                genres TEXT NOT NULL
            );

            CREATE TABLE ratings (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                rating REAL NOT NULL,
                timestamp INTEGER NOT NULL,
                FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
            );
            """
        )

        print("Importing movies into SQLite...", flush=True)
        movies_inserted = 0
        t0 = time.perf_counter()
        with conn:
            for batch in _iter_movie_batches(movies_csv, movie_batch_size):
                conn.executemany(
                    "INSERT INTO movies (movie_id, title, genres) VALUES (?, ?, ?)",
                    batch,
                )
                movies_inserted += len(batch)
        print(
            f"  Imported {movies_inserted:,} movies in {time.perf_counter() - t0:.1f}s.",
            flush=True,
        )

        print(
            f"Importing ratings into SQLite (batch size: {rating_batch_size:,})...",
            flush=True,
        )
        ratings_inserted = 0
        next_log = 2_000_000
        t0 = time.perf_counter()
        with conn:
            for batch in _iter_rating_batches(ratings_csv, rating_batch_size):
                conn.executemany(
                    "INSERT INTO ratings (user_id, movie_id, rating, timestamp) "
                    "VALUES (?, ?, ?, ?)",
                    batch,
                )
                ratings_inserted += len(batch)
                if ratings_inserted >= next_log:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  Imported {ratings_inserted:,} ratings ({elapsed:.1f}s)...",
                        flush=True,
                    )
                    next_log += 2_000_000
        print(
            f"  Imported {ratings_inserted:,} ratings in {time.perf_counter() - t0:.1f}s.",
            flush=True,
        )

        # Create indexes after bulk insert for faster load times and query performance.
        print("Creating indexes for efficient queries...", flush=True)
        index_statements = [
            (
                "idx_movies_title",
                "CREATE INDEX idx_movies_title ON movies(title COLLATE NOCASE);",
            ),
            (
                "idx_movies_genres",
                "CREATE INDEX idx_movies_genres ON movies(genres COLLATE NOCASE);",
            ),
            (
                "idx_ratings_movie_id_rating",
                "CREATE INDEX idx_ratings_movie_id_rating ON ratings(movie_id, rating);",
            ),
            (
                "idx_ratings_rating",
                "CREATE INDEX idx_ratings_rating ON ratings(rating);",
            ),
            (
                "idx_ratings_user_id",
                "CREATE INDEX idx_ratings_user_id ON ratings(user_id);",
            ),
        ]
        for idx_name, sql in index_statements:
            t_idx = time.perf_counter()
            conn.execute(sql)
            print(
                f"  Created {idx_name} in {time.perf_counter() - t_idx:.1f}s.",
                flush=True,
            )

        print("Running ANALYZE to update query planner statistics...", flush=True)
        conn.execute("ANALYZE;")

        # Reset journal mode to DELETE so strict read-only URI connections
        # (file:...?mode=ro) work reliably without needing WAL sidecar files.
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.commit()
    except Exception:
        conn.close()
        temp_db_path.unlink(missing_ok=True)
        raise
    else:
        conn.close()

    temp_db_path.replace(db_path)
    total_elapsed = time.perf_counter() - build_start

    movie_count, rating_count = get_database_counts(db_path)
    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    print(
        f"\nDatabase ready at: {db_path}\n"
        f"  File size : {db_size_mb:.1f} MB\n"
        f"  Movies    : {movie_count:,}\n"
        f"  Ratings   : {rating_count:,}\n"
        f"  Build time: {total_elapsed:.1f}s"
    )
    return movie_count, rating_count


def ensure_database(
    db_path: Path | None = None,
    force: bool = False,
    cleanup_raw: bool = False,
) -> Path:
    """Reuse an existing valid MovieLens DB or download and build it."""
    target_db = (db_path or get_default_db_path()).resolve()

    if not force and is_valid_database(target_db):
        movie_count, rating_count = get_database_counts(target_db)
        print(
            f"Reusing existing shared MovieLens database: {target_db}\n"
            f"  Verified movies : {movie_count:,}\n"
            f"  Verified ratings: {rating_count:,}"
        )
        return target_db

    data_dir = target_db.parent
    zip_path = data_dir / "ml-25m.zip"
    download_dataset(zip_path)
    movies_csv, ratings_csv = extract_required_csvs(zip_path, data_dir)
    build_sqlite_database(movies_csv, ratings_csv, target_db)

    if cleanup_raw:
        print("Cleaning up downloaded archive and extracted CSV files...")
        zip_path.unlink(missing_ok=True)
        movies_csv.unlink(missing_ok=True)
        ratings_csv.unlink(missing_ok=True)
        ml_dir = data_dir / "ml-25m"
        if ml_dir.is_dir() and not any(ml_dir.iterdir()):
            ml_dir.rmdir()

    return target_db


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MovieLens 25M and build the shared SQLite database."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Target SQLite database path (default: <Project Codebase>/shared_data/movielens.db).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the SQLite database even if a valid database already exists.",
    )
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Remove ml-25m.zip and extracted CSV files after building the database.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        ensure_database(
            db_path=args.db_path,
            force=args.force,
            cleanup_raw=args.cleanup_raw,
        )
        return 0
    except KeyboardInterrupt:
        print("\nDatabase setup cancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error preparing MovieLens database: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
