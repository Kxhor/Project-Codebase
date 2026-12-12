# LangChain AI Agent

A terminal-based LangChain tool-calling AI agent that answers natural-language questions over the shared MovieLens 25M SQLite database using local Ollama (`qwen2.5:1.5b`). All database queries run in strict read-only mode through seven structured and validated SQL tools with no external API keys.

## Technologies Used

- Python 3.10+
- LangChain (`langchain`, `langchain-core`, `langchain-ollama`, `langchain-classic`)
- Ollama (`qwen2.5:1.5b`)
- SQLite (read-only URI mode + `PRAGMA query_only = ON`)
- Pydantic, Requests, Pytest

## Project Structure

```text
LangChain AI Agent/
├── main.py             # Interactive CLI and single-question (-q) mode
├── agent.py            # Ollama preflight checks and LangChain tool-calling agent
├── db_tools.py         # ReadOnlyMovieLensDB wrapper, SQL validator, and 7 LangChain tools
├── setup_database.py   # MovieLens 25M downloader and SQLite database builder
├── test_agent.py       # Pytest verification suite for DB, SQL safety, tools, and agent
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Tools

`db_tools.py` exposes seven read-only LangChain tools:

- `get_database_overview` — Total movies, total ratings, unique users, and overall average/min/max rating.
- `search_movies` — Parameterized title and optional genre search.
- `get_movie_rating_analysis` — Rating count, average, min, max, standard deviation, and score distribution for a movie (`movie_title` or `movie_identifier`).
- `get_rating_distribution` — Rating distribution (`0.5` to `5.0`) overall, by genre, or by movie.
- `get_top_rated_movies` — Highest-rated or most-rated movies with minimum rating count and optional genre filters.
- `get_database_schema` — Inspects tables, columns, indexes, and sample rows.
- `run_readonly_sql_query` — Executes validated single `SELECT`/`WITH`/`EXPLAIN` statements with row limits and query timeouts.

## Prerequisites

- Python 3.10 or higher
- [Ollama](https://ollama.com/download) installed and running locally with `qwen2.5:1.5b`:

```bash
ollama serve
ollama pull qwen2.5:1.5b
ollama list
```

- Shared MovieLens 25M database at `../shared_data/movielens.db` (created once via `python ../shared_data/setup_movielens_db.py` or `python setup_database.py`).

## Installation

From the repository root:

```powershell
cd "LangChain AI Agent"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

If `../shared_data/movielens.db` has not been created yet, build it once:

```powershell
python setup_database.py
```

Run the interactive terminal session:

```powershell
python main.py
```

Run a single question and exit:

```powershell
python main.py -q "What is the average rating of Toy Story (1995)?"
python main.py --verbose -q "How many movies and ratings are in the database?"
```

Optional CLI flags: `--db-path`, `--model` (or `OLLAMA_MODEL`), `--base-url` (or `OLLAMA_BASE_URL`), `-q`/`--question`, and `--verbose`. Inside interactive mode, type `help`, `clear`, or `exit`.

## Expected Output

The agent invokes one or more SQL tools against `../shared_data/movielens.db` and returns grounded results (for example, `62,423` movies, `25,000,095` ratings, and `Toy Story (1995)` average rating `3.8937` across `57,309` ratings). Requests to delete or modify database records are refused immediately without touching SQLite.

## Testing

Run the pytest suite:

```powershell
python -m pytest test_agent.py -v
```

## Troubleshooting

- **Database not found:** Run `python ../shared_data/setup_movielens_db.py` or `python setup_database.py`, or set `MOVIELENS_DB_PATH` to an existing MovieLens 25M SQLite file.
- **Ollama unreachable or model missing:** Start Ollama (`ollama serve`) and run `ollama pull qwen2.5:1.5b`.
- **Slow ad-hoc SQL queries:** `ReadOnlyMovieLensDB` aborts queries exceeding 20 seconds via SQLite's progress handler; add `WHERE` filters or `LIMIT`.
