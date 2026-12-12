# MCP Streamlit AI Agent

A multi-session Streamlit web application backed by a LangChain AI agent, `MultiServerMCPClient`, a standalone FastMCP server (`mcp.server.fastmcp`), and local Ollama (`qwen2.5:1.5b`) querying the shared MovieLens 25M SQLite database. Each browser session maintains an isolated chat history and session-scoped conversation clearing without requiring user authentication.

## Technologies Used

- Python 3.10+
- Model Context Protocol (`mcp` / `mcp.server.fastmcp.FastMCP`)
- LangChain (`langchain`, `langchain-ollama`, `langchain-mcp-adapters`, `langgraph`)
- Ollama (`qwen2.5:1.5b`)
- Streamlit
- SQLite (read-only URI mode + `PRAGMA query_only = ON`)
- Requests, Pytest

## Project Structure

```text
MCP Streamlit AI Agent/
├── app.py                        # Multi-session Streamlit chatbot GUI
├── agent.py                      # LangChain + MultiServerMCPClient + strict grounding checks
├── mcp_server.py                 # FastMCP stdio server exposing 7 MovieLens SQLite tools
├── database.py                   # Read-only SQLite queries and title normalization
├── session_store.py              # Per-session ID, message history, and isolated clear helpers
├── ollama_utils.py               # Startup diagnostics for Ollama and target model
├── config.py                     # Shared database path and Ollama configuration
├── pytest.ini                    # Pytest configuration
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── tests/
    ├── test_database.py          # Read-only DB enforcement and exact MovieLens counts
    ├── test_mcp_server.py        # FastMCP tool discovery and invocation via MultiServerMCPClient
    ├── test_agent_grounding.py   # Schema sanitization, error rejection, and grounding tests
    ├── test_session_isolation.py # Multi-user session isolation and 4-turn Streamlit AppTest
    └── test_agent_e2e.py         # Single-turn and 6-turn sequential live Ollama agent tests
```

## Exposed MCP Tools

`mcp_server.py` exposes seven read-only tools:

| Tool | Description |
| :--- | :--- |
| `search_movies_by_title` | Case-insensitive title search returning deduplicated matches. |
| `get_total_movie_count` | Total number of movies in `movies`. |
| `get_total_rating_count` | Total number of ratings across `ratings`. |
| `get_movie_count_by_genre` | Exact pipe-delimited genre movie count (or all genres when empty). |
| `get_movie_rating_count` | Rating count for a movie title without mixing in sequels. |
| `get_average_movie_rating` | Average, min, max, and rating count for a movie title. |
| `get_rating_distribution` | Rating breakdown (`0.5` to `5.0`) for one movie or the whole database. |

## Prerequisites

- Python 3.10 or higher
- Shared MovieLens 25M SQLite database at `../shared_data/movielens.db` (build once with `python ../shared_data/setup_movielens_db.py`, or set `MOVIELENS_DB_PATH`)
- [Ollama](https://ollama.com/download) running locally with `qwen2.5:1.5b`:

```bash
ollama serve
ollama pull qwen2.5:1.5b
ollama list
```

## Installation

From the repository root:

```powershell
cd "MCP Streamlit AI Agent"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

Launch the Streamlit application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in one or more browser windows/tabs. Each session displays its own **Session ID** and **Clear Conversation** button in the sidebar; clearing one session does not affect other active browser sessions.

To run the FastMCP stdio server directly for inspection:

```powershell
.\.venv\Scripts\python.exe mcp_server.py
```

## Expected Output

The sidebar confirms SQLite and Ollama readiness and lists sample questions. Verified query results retrieved dynamically from `../shared_data/movielens.db`:

- Total movies: `62,423`
- Total ratings: `25,000,095`
- Comedy movies: `16,870`
- Forrest Gump ratings: `81,491` (average rating approximately `4.048`)
- Toy Story ratings: `57,309`

Multi-turn follow-up queries run fresh MCP tool calls each turn and reject ungrounded or cross-turn contaminated numbers.

## Testing

Run the full test suite (requires `../shared_data/movielens.db` and running Ollama with `qwen2.5:1.5b` for the live end-to-end tests):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Troubleshooting

- **Database verification error at startup:** Confirm `../shared_data/movielens.db` exists and contains both `movies` and `ratings` tables (run `python ../shared_data/setup_movielens_db.py`).
- **Ollama model unavailable:** Start `ollama serve` and run `ollama pull qwen2.5:1.5b`. The UI surfaces exact commands in the main panel if Ollama is unreachable.
- **Slow response on first turn:** Local `qwen2.5:1.5b` may take a few seconds to load into memory on the first request; increase `OLLAMA_TIMEOUT_SECONDS` (default `120`) if needed.
