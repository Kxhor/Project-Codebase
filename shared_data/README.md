# Shared MovieLens 25M Database Setup

This directory holds the setup script for the shared local MovieLens 25M SQLite database (`movielens.db`) used by the four database-backed agent projects:

- [LangChain AI Agent](../LangChain%20AI%20Agent/)
- [MCP Database Integration](../MCP%20Database%20Integration/)
- [MCP Streamlit AI Agent](../MCP%20Streamlit%20AI%20Agent/)
- [CrewAI Multi-Agent Orchestration](../CrewAI%20Multi-Agent%20Orchestration/)

The SQLite database file (`movielens.db`), downloaded archive (`ml-25m.zip`), and extracted CSV files (`ml-25m/`) are excluded from Git via `.gitignore` because they are large binary/data files generated locally from the official GroupLens MovieLens 25M release.

## Build the Database

Run the setup script once using Python 3.10+ (standard library only, no extra packages required):

```bash
python shared_data/setup_movielens_db.py
```

If `shared_data/movielens.db` already exists and contains populated `movies` and `ratings` tables, the script exits without downloading or modifying anything.

### Options

- `--force`: Rebuild `movielens.db` even if a valid database already exists.
- `--keep-zip`: Keep `ml-25m.zip` after building the database instead of deleting it.
- `--db-path <path>`: Write the SQLite database to a custom path.

## Resulting Schema

The script downloads `ml-25m.zip` from GroupLens and imports two tables into `shared_data/movielens.db`:

- `movies(movie_id INTEGER PRIMARY KEY, title TEXT NOT NULL, genres TEXT NOT NULL)` — 62,423 rows
- `ratings(user_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, rating REAL NOT NULL, timestamp INTEGER NOT NULL)` — 25,000,095 rows

It also creates analytical indexes on `movies(title)`, `movies(genres)`, `ratings(movie_id, rating)`, `ratings(rating)`, and `ratings(user_id)`, runs `ANALYZE`, and sets `PRAGMA journal_mode = DELETE` so all four projects can open the file in strict read-only URI mode (`?mode=ro`).

All four projects resolve `../shared_data/movielens.db` relative to their own directory and also support overriding the path via the `MOVIELENS_DB_PATH` environment variable.
