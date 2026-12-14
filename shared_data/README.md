# Shared Local Databases

This directory stores generated local SQLite databases and dataset setup scripts shared across the repository's database-backed agent projects. Database files, downloaded archives, and extracted CSV files are excluded from Git via `.gitignore`.

## 1. MovieLens 25M Database (`movielens.db`)

`shared_data/movielens.db` is used in read-only mode by five projects:

- [LangChain AI Agent](../LangChain%20AI%20Agent/)
- [MCP Database Integration](../MCP%20Database%20Integration/)
- [MCP Streamlit AI Agent](../MCP%20Streamlit%20AI%20Agent/)
- [CrewAI Multi-Agent Orchestration](../CrewAI%20Multi-Agent%20Orchestration/)
- [CrewAI MCP Server Integration](../CrewAI%20MCP%20Server%20Integration/)

### Build `movielens.db`

Run the setup script once using Python 3.10+ (standard library only, no extra packages required):

```bash
python shared_data/setup_movielens_db.py
```

If `shared_data/movielens.db` already exists and contains populated `movies` and `ratings` tables, the script exits without downloading or modifying anything.

#### Options

- `--force`: Rebuild `movielens.db` even if a valid database already exists.
- `--keep-zip`: Keep `ml-25m.zip` after building the database instead of deleting it.
- `--db-path <path>`: Write the SQLite database to a custom path.

### Schema

The script downloads `ml-25m.zip` from GroupLens and imports two tables into `shared_data/movielens.db`:

- `movies(movie_id INTEGER PRIMARY KEY, title TEXT NOT NULL, genres TEXT NOT NULL)` — 62,423 rows
- `ratings(user_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, rating REAL NOT NULL, timestamp INTEGER NOT NULL)` — 25,000,095 rows

It creates analytical indexes on `movies(title)`, `movies(genres)`, `ratings(movie_id, rating)`, `ratings(rating)`, and `ratings(user_id)`, runs `ANALYZE`, and sets `PRAGMA journal_mode = DELETE` so all five projects can open the file in strict read-only URI mode (`?mode=ro`). Each project resolves `../shared_data/movielens.db` by default and supports overriding it via `MOVIELENS_DB_PATH`.

## 2. UCI Air Quality Database (`air_quality.db`)

`shared_data/air_quality.db` is used in read-only mode by [Environmental Multi-Agent AI](../Environmental%20Multi-Agent%20AI/).

Build it from inside `Environmental Multi-Agent AI/` (or from the repository root):

```bash
python "Environmental Multi-Agent AI/setup_air_quality_db.py"
```

This downloads the official UCI Air Quality dataset (ID 360, CC BY 4.0) and creates:

- `air_quality_measurements` — 9,357 hourly records (`2004-03-10 18:00:00` to `2005-04-04 14:00:00`) across 13 sensor, reference-analyzer, and meteorological fields, preserving raw `-200` missing-value sentinels verbatim
- `measurement_field_metadata` — 13 rows describing column mappings, units, categories, and the `-200` sentinel
- `dataset_metadata` — 14 rows storing dataset provenance, DOI, license, and summary metadata

The path can be overridden with `AIR_QUALITY_DB_PATH`.
