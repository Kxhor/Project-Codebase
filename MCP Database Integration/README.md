# MCP Database Integration

A Model Context Protocol (MCP) database integration that exposes the shared MovieLens 25M SQLite database through a FastMCP server over stdio, discovers its tools dynamically via LangChain's `MultiServerMCPClient`, runs inference locally with Ollama (`qwen2.5:1.5b`), and provides a Streamlit chat interface with tool-call inspection.

## Technologies Used

- Python 3.10+
- FastMCP (`fastmcp`) and Model Context Protocol (`mcp`)
- LangChain (`langchain`, `langchain-ollama`, `langchain-mcp-adapters`, `langgraph`)
- Ollama (`qwen2.5:1.5b`)
- Streamlit
- SQLite (read-only URI mode + `PRAGMA query_only = ON`)
- Pytest and `pytest-asyncio`

## Project Structure

```text
MCP Database Integration/
├── app.py                        # Streamlit chat UI with collapsible MCP tool-call trace
├── agent.py                      # LangChain agent, MultiServerMCPClient, retries, and grounding
├── mcp_server.py                 # FastMCP stdio server exposing 6 read-only SQLite tools
├── db.py                         # Read-only SQLite queries and dynamic schema inspection
├── config.py                     # Paths, defaults, example queries, and missing-DB instructions
├── pytest.ini                    # Pytest and pytest-asyncio configuration
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── tests/
    ├── conftest.py                 # Temporary MovieLens-schema fixture and shared DB fixture
    ├── test_mcp_tools.py           # Unit tests for all 6 MCP tools, read-only & error paths
    ├── test_mcp_integration.py     # MultiServerMCPClient discovery and live SQLite tool tests
    └── test_agent_and_streamlit.py # Compound queries, retry, grounding, and Streamlit AppTest
```

## Exposed MCP Tools

`mcp_server.py` exposes six read-only SQLite tools over stdio:

| Tool | Parameters | Description |
| :--- | :--- | :--- |
| `search_movies` | `query: str`, `limit: int = 10` | Case-insensitive title search returning total matches and movie records. |
| `get_movie_count` | *(none)* | Total number of movies in the database. |
| `get_rating_count` | *(none)* | Total number of ratings in the database. |
| `get_average_rating` | `movie_title: str` | Average, min, max, and count of ratings for a movie title. |
| `get_rating_distribution` | `movie_title: str \| None = None` | Rating counts and percentages for a movie or the whole database. |
| `get_genre_count` | `genre: str` | Exact count of movies belonging to a pipe-delimited genre. |

`agent.py` reads the discovered MCP JSON schemas dynamically, retries failed calls with schema-sanitized arguments over the active MCP session, handles compound multi-tool prompts, and checks responses against cross-tool number contamination.

## Prerequisites

- Python 3.10 or higher
- Shared MovieLens 25M SQLite database at `../shared_data/movielens.db` (build once with `python ../shared_data/setup_movielens_db.py`, or override via `MOVIELENS_DB_PATH`)
- [Ollama](https://ollama.com/download) running locally with `qwen2.5:1.5b`:

```bash
ollama serve
ollama pull qwen2.5:1.5b
```

## Installation

From the repository root:

```powershell
cd "MCP Database Integration"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

Start the Streamlit interface:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in a browser. The sidebar lets you verify database connectivity, configure the Ollama model or URL, run example queries, or clear the chat history.

## Expected Output

Each question invokes one or more FastMCP tools and renders a grounded response alongside an expandable **MCP Tool Calls** panel showing tool names, arguments, and raw JSON results. Verified counts against the MovieLens 25M database include `62,423` movies, `25,000,095` ratings, `16,870` Comedy movies, Forrest Gump average rating `4.048`, and Toy Story (`57,309` ratings) distribution.

## Testing

Run the full unit, MCP integration, grounding, and Streamlit test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

When `../shared_data/movielens.db` and Ollama are available, the suite also runs live MCP and multi-turn Streamlit `AppTest` checks against the shared MovieLens 25M database.

## Troubleshooting

- **Shared database missing:** Run `python ../shared_data/setup_movielens_db.py` from the project directory or set `MOVIELENS_DB_PATH`.
- **Ollama connection error:** Verify `ollama serve` is running and `ollama list` includes `qwen2.5:1.5b`.
- **MCP stdout corruption:** `mcp_server.py` routes Python logging strictly to `stderr` so `stdout` remains dedicated to MCP JSON-RPC frames.
