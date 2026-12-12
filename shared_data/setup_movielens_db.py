"""Download the official MovieLens 25M dataset and build shared_data/movielens.db.

Creates a SQLite database containing the MovieLens 25M `movies` table (62,423 rows)
and `ratings` table (25,000,095 rows) with analytical indexes so Projects 6-9 share
a single local read-only database without duplicating downloads.

Usage:
    python setup_movielens_db.py
    python setup_movielens_db.py --force
    python setup_movielens_db.py --keep-zip
"""

from __future__ import annotations

import argparse
import csv
import io
import sqlite3
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

MOVIELENS_25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
SHARED_DATA_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = SHARED_DATA_DIR / "movielens.db"
DEFAULT_ZIP_PATH = SHARED_DATA_DIR / "ml-25m.zip"
MOVIE_BATCH_SIZE = 10_000
RATING_BATCH_SIZE = 100_000


def get_database_counts(db_path: Path) -> tuple[int, int]:
    """Return (movie_count, rating_count) for an existing MovieLens SQLite DB."""
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if not {"movies", "ratings"}.issubset(tables):
            raise ValueError(
                f"Database at {db_path} is missing required tables ('movies', 'ratings')."
            )
        movie_count = int(conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0])
        rating_count = int(conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0])
        return movie_count, rating_count
    finally:
        conn.close()


def is_valid_database(db_path: Path) -> bool:
    """Return True if db_path exists with populated movies and ratings tables."""
    if not db_path.is_file() or db_path.stat().st_size == 0:
        return False
    try:
        movies, ratings = get_database_counts(db_path)
        return movies > 0 and ratings > 0
    except (sqlite3.Error, ValueError):
        return False


def download_dataset(url: str, destination: Path) -> None:
    """Download the MovieLens 25M archive with progress reporting."""
    print(f"Downloading MovieLens 25M dataset from {url} ...")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".zip.part")

    def _report(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(
            f"\r  Progress: {mb_done:6.1f} / {mb_total:6.1f} MB ({pct:5.1f}%)"
        )
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, temp_path, reporthook=_report)
        print()
        if not zipfile.is_zipfile(temp_path):
            raise RuntimeError("Downloaded file is not a valid ZIP archive.")
        temp_path.replace(destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _iter_movie_batches(
    text_stream: io.TextIOBase, batch_size: int = MOVIE_BATCH_SIZE
) -> Iterator[list[tuple[int, str, str]]]:
    reader = csv.reader(text_stream)
    header = next(reader, None)
    if header is None or [h.strip() for h in header[:3]] != [
        "movieId",
        "title",
        "genres",
    ]:
        raise ValueError(f"Unexpected movies.csv header: {header}")

    batch: list[tuple[int, str, str]] = []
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
    text_stream: io.TextIOBase, batch_size: int = RATING_BATCH_SIZE
) -> Iterator[list[tuple[int, int, float, int]]]:
    reader = csv.reader(text_stream)
    header = next(reader, None)
    if header is None or [h.strip() for h in header[:4]] != [
        "userId",
        "movieId",
        "rating",
        "timestamp",
    ]:
        raise ValueError(f"Unexpected ratings.csv header: {header}")

    batch: list[tuple[int, int, float, int]] = []
    for row in reader:
        if len(row) < 4:
            continue
        batch.append((int(row[0]), int(row[1]), float(row[2]), int(row[3])))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_sqlite_database(zip_path: Path, db_path: Path) -> tuple[int, int]:
    """Stream movies.csv and ratings.csv from ml-25m.zip into an indexed SQLite DB."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_db = db_path.with_suffix(".db.tmp")
    temp_db.unlink(missing_ok=True)

    build_start = time.perf_counter()
    conn = sqlite3.connect(temp_db)
    try:
        # Tune SQLite for a one-time bulk load into a temporary file.
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -131072;")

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

        with zipfile.ZipFile(zip_path, "r") as zf:
            print("Importing ml-25m/movies.csv ...", flush=True)
            movies_inserted = 0
            with zf.open("ml-25m/movies.csv", "r") as raw_movies:
                stream = io.TextIOWrapper(raw_movies, encoding="utf-8", newline="")
                with conn:
                    for batch in _iter_movie_batches(stream):
                        conn.executemany(
                            "INSERT INTO movies (movie_id, title, genres) VALUES (?, ?, ?)",
                            batch,
                        )
                        movies_inserted += len(batch)
            print(f"  Imported {movies_inserted:,} movies.", flush=True)

            print("Importing ml-25m/ratings.csv (~25M rows) ...", flush=True)
            ratings_inserted = 0
            next_log = 2_000_000
            t0 = time.perf_counter()
            with zf.open("ml-25m/ratings.csv", "r") as raw_ratings:
                stream = io.TextIOWrapper(raw_ratings, encoding="utf-8", newline="")
                with conn:
                    for batch in _iter_rating_batches(stream):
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

        print("Creating indexes ...", flush=True)
        index_statements = [
            "CREATE INDEX idx_movies_title ON movies(title COLLATE NOCASE);",
            "CREATE INDEX idx_movies_genres ON movies(genres COLLATE NOCASE);",
            "CREATE INDEX idx_ratings_movie_id_rating ON ratings(movie_id, rating);",
            "CREATE INDEX idx_ratings_rating ON ratings(rating);",
            "CREATE INDEX idx_ratings_user_id ON ratings(user_id);",
        ]
        for sql in index_statements:
            conn.execute(sql)

        print("Running ANALYZE ...", flush=True)
        conn.execute("ANALYZE;")

        # Use DELETE journal mode so strict read-only URI connections (?mode=ro)
        # work without requiring WAL sidecar files.
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.commit()
    except Exception:
        conn.close()
        temp_db.unlink(missing_ok=True)
        raise
    else:
        conn.close()

    temp_db.replace(db_path)
    movie_count, rating_count = get_database_counts(db_path)
    elapsed = time.perf_counter() - build_start
    print(f"Database build completed in {elapsed:.1f}s.")
    return movie_count, rating_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build shared_data/movielens.db from the official MovieLens 25M dataset."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Target SQLite database path (default: shared_data/movielens.db).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild movielens.db even if a valid database already exists.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded ml-25m.zip archive after building the database.",
    )
    args = parser.parse_args()
    db_path = args.db_path.expanduser().resolve()

    if not args.force and is_valid_database(db_path):
        movie_count, rating_count = get_database_counts(db_path)
        print(
            f"Shared database already exists at {db_path} "
            f"({movie_count:,} movies, {rating_count:,} ratings)."
        )
        print("Use --force to rebuild it.")
        return 0

    zip_path = db_path.parent / "ml-25m.zip"
    if not zip_path.is_file() or not zipfile.is_zipfile(zip_path):
        download_dataset(MOVIELENS_25M_URL, zip_path)
    else:
        print(f"Using cached archive at {zip_path}")

    movie_count, rating_count = build_sqlite_database(zip_path, db_path)
    print(f"Created {db_path}")
    print(f"  movies table rows : {movie_count:,}")
    print(f"  ratings table rows: {rating_count:,}")

    if not args.keep_zip and zip_path.exists():
        zip_path.unlink()
        print("Cleaned up temporary ml-25m.zip archive.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
