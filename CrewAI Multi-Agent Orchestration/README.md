# CrewAI Multi-Agent Orchestration

A sequential multi-agent system built with CrewAI and local Ollama (`qwen2.5:1.5b`) that answers MovieLens 25M SQLite database queries using two specialized agents: a **MovieLens Data Lens Agent** that executes read-only SQLite queries and a **Result Verification Agent** that independently re-queries the database to verify the final answer.

## Technologies Used

- Python 3.10–3.13 (verified with Python 3.12)
- CrewAI (`crewai>=1.0.0,<2.0.0`, `Process.sequential`)
- LiteLLM (`litellm`) and local Ollama (`qwen2.5:1.5b`)
- SQLite (read-only URI mode + `PRAGMA query_only = ON`)
- Pydantic, Requests, Pytest

## Project Structure

```text
CrewAI Multi-Agent Orchestration/
├── main.py              # CLI supporting interactive mode and single-query (--query) mode
├── crew_workflow.py     # CrewAI LLM, agents, tasks, and Process.sequential workflow
├── tools.py             # Five read-only CrewAI BaseTool classes over MovieLensDatabase
├── database.py          # Strict read-only SQLite wrapper and SELECT/WITH SQL validator
├── config.py            # Shared DB path, Ollama settings, and preflight status checks
├── test_database.py     # Pytest suite for DB connectivity, read-only guards, and tools
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## Agents and Workflow

1. **MovieLens Data Lens Agent** — Selects and executes one of five read-only SQLite tools (`count_movies`, `count_movies_by_genre`, `search_movies`, `get_database_schema`, `execute_readonly_sql`) against `../shared_data/movielens.db` and reports the exact query and result.
2. **Result Verification Agent** — Receives the Data Lens Agent's output through CrewAI sequential task context, independently runs the matching read-only SQLite tool to confirm the number, and produces the verified final answer.

External telemetry and tracing are disabled (`CREWAI_TRACING_ENABLED=false`, `OTEL_SDK_DISABLED=true`).

## Prerequisites

- **Python 3.10–3.13** (CrewAI requires `<3.14`; use a dedicated Python 3.12 virtual environment if your default system Python is 3.14)
- [Ollama](https://ollama.com/download) running locally with `qwen2.5:1.5b`:

```bash
ollama serve
ollama pull qwen2.5:1.5b
```

- Shared MovieLens 25M SQLite database at `../shared_data/movielens.db` (build once with `python ../shared_data/setup_movielens_db.py`)

## Installation

From the repository root (Windows with Python 3.12):

```powershell
cd "CrewAI Multi-Agent Orchestration"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
cd "CrewAI Multi-Agent Orchestration"
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Execution

Run interactively:

```powershell
.\.venv\Scripts\python.exe main.py
```

Run a single query and exit:

```powershell
.\.venv\Scripts\python.exe main.py --query "How many movies are in the database?"
```

### Command-Line Options

| Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--query` / `-q` | — | *(interactive)* | Execute one query and exit |
| `--db` | `MOVIELENS_DB_PATH` | `../shared_data/movielens.db` | Path to SQLite database |
| `--model` | `OLLAMA_MODEL` | `qwen2.5:1.5b` | Local Ollama model name |
| `--ollama-url` | `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `--verbose` / `-v` | — | `False` | Display CrewAI agent reasoning and tool logs |

## Expected Output

At startup, the CLI verifies read-only database access and Ollama readiness. For each query, it prints:

- `AGENT 1 — MovieLens Data Lens Agent (Task Output)`: tool executed and raw database value.
- `AGENT 2 — Result Verification Agent (Verified Final Answer)`: independently verified answer (for example, `62,423` total movies in the MovieLens database).

## Testing

Run the pytest suite covering database connectivity, read-only SQLite enforcement, SQL injection/write validation, all five CrewAI tools, and Ollama error reporting:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run a live two-agent end-to-end check with local Ollama:

```powershell
.\.venv\Scripts\python.exe main.py --query "How many movies are in the database?" --verbose
```

## Troubleshooting

- **Python 3.14 install failure:** CrewAI does not support Python 3.14 yet. Create the virtual environment with Python 3.12 (`py -3.12 -m venv .venv`).
- **Database not found:** Run `python ../shared_data/setup_movielens_db.py` or pass `--db <path>`.
- **Ollama unreachable or model missing:** Start `ollama serve` and run `ollama pull qwen2.5:1.5b`.
