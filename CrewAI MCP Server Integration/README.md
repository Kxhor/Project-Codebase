# CrewAI Multi-Agent Orchestration with MCP Server Integration

A sequential multi-agent CrewAI application integrated with the existing Project 7 **FastMCP MovieLens 25M stdio server** and local **Ollama (`qwen2.5:1.5b`)**, without external API keys or direct SQLite queries inside CrewAI agents.

## Overview

This project combines:
- **Project 7 (`MCP Database Integration`)**: Reuses `../MCP Database Integration/mcp_server.py` over **stdio** transport without modifying or duplicating it.
- **Shared MovieLens 25M Database**: Reuses `../shared_data/movielens.db` in read-only SQLite mode without modifying or duplicating the database.
- **CrewAI 1.15.x + Native MCP Integration**: Connects to the FastMCP stdio server using CrewAI's `MCPServerStdio`, `StdioTransport`, and `MCPClient`, dynamically discovers all 6 MCP tools and their schemas, normalizes nullable `anyOf` JSON schemas into flat primitive Pydantic models for reliable compact local-LLM tool calling, and exposes them as CrewAI `BaseTool` wrappers (`MovieLensMCPTool`).
- **Sequential Multi-Agent Workflow (`Process.sequential`)**:
  1. **Agent 1 — MovieLens Data Lens Agent**: Interprets the natural-language movie query, selects and invokes the matching MCP database tool over stdio, and returns the retrieved database result.
  2. **Agent 2 — Result Verification Agent**: Receives Agent 1's output through CrewAI sequential task context, verifies that the retrieved MCP value directly answers the original question with zero invented database values, and produces a concise verified final answer.

## Technologies Used

- Python 3.12 (CrewAI requires Python 3.10–3.13)
- CrewAI (`crewai>=1.0.0,<2.0.0`, `Process.sequential`, `MCPServerStdio`, `StdioTransport`, `MCPClient`, `BaseTool`)
- Model Context Protocol (`mcp>=1.24.0,<2.0.0`) and FastMCP (`fastmcp>=2.0.0,<4.0.0`)
- LiteLLM (`litellm>=1.70.0`) and local Ollama (`qwen2.5:1.5b`)
- SQLite (shared read-only MovieLens 25M database accessed exclusively through MCP during agent execution)
- Pytest (`pytest>=8.0.0`)

## Project Structure

```text
CrewAI MCP Server Integration/
├── main.py                  # Terminal interface (interactive loop + --query mode)
├── crew_workflow.py         # CrewAI LLM, Agent 1, Agent 2, Tasks, and Process.sequential crew
├── mcp_client.py            # CrewAI MCPServerStdio/StdioTransport/MCPClient + dynamic BaseTool wrappers
├── config.py                # Shared DB/MCP path resolution, local env setup, and preflight checks
├── requirements.txt         # Python dependencies
├── pytest.ini               # Pytest configuration
├── README.md                # Project documentation
└── tests/
    └── test_crewai_mcp.py   # Automated unit, MCP integration, failure-handling, and live E2E tests
```

## Discovered MCP Tools (from Project 7 FastMCP Server)

All tools are discovered dynamically over stdio at runtime via `MCPClient.list_tools()`:

| MCP Tool | Arguments | Purpose |
| :--- | :--- | :--- |
| `get_movie_count` | *(none)* | Total number of movies in the MovieLens database |
| `get_rating_count` | *(none)* | Total number of user ratings in the database |
| `search_movies` | `query: str`, `limit: int = 10` | Search movies by title substring |
| `get_average_rating` | `movie_title: str` | Average rating and summary stats for a movie |
| `get_rating_distribution` | `movie_title: str \| None = None` | Rating value distribution for a movie or full database |
| `get_genre_count` | `genre: str` | Number of movies belonging to a genre |

## Prerequisites

1. **Python 3.12** (CrewAI requires Python `<3.14`).
2. **Shared MovieLens 25M SQLite database** at `../shared_data/movielens.db` (already built; if missing, run `python ../shared_data/setup_movielens_db.py`).
3. **Project 7 FastMCP server** at `../MCP Database Integration/mcp_server.py`.
4. **Local Ollama** running with `qwen2.5:1.5b`:

```powershell
ollama serve
ollama pull qwen2.5:1.5b
```

## Installation

From the repository root (Windows with Python 3.12):

```powershell
cd "CrewAI MCP Server Integration"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
cd "CrewAI MCP Server Integration"
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Execution

### Interactive Terminal Mode

```powershell
.\.venv\Scripts\python.exe main.py
```

Enter any natural-language MovieLens query at `Query>` and type `exit`, `quit`, or `q` (or press `Ctrl+C`) to terminate cleanly.

### Single-Query Mode

```powershell
.\.venv\Scripts\python.exe main.py --query "How many movies are in the database?"
```

### Command-Line Options

| Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--query` / `-q` | — | *(interactive)* | Execute a single query and exit |
| `--db` | `MOVIELENS_DB_PATH` | `../shared_data/movielens.db` | Path to shared MovieLens SQLite DB |
| `--mcp-server` | `MOVIELENS_MCP_SERVER_SCRIPT` | `../MCP Database Integration/mcp_server.py` | Path to FastMCP stdio server script |
| `--model` | `OLLAMA_MODEL` | `qwen2.5:1.5b` | Local Ollama model |
| `--ollama-url` | `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server base URL |
| `--verbose` / `-v` | — | `False` | Show detailed CrewAI agent reasoning logs |

## Expected Output for Primary Query

Running:

```powershell
.\.venv\Scripts\python.exe main.py --query "How many movies are in the database?"
```

Executes `get_movie_count({})` over stdio through the FastMCP server, retrieves `{"status":"ok","total_movies":62423}` from the live SQLite database, and prints:

- **MCP TOOL EXECUTION TRACE (FastMCP stdio)**: `get_movie_count({})` -> `{"status":"ok","total_movies":62423}`
- **AGENT 1 — MovieLens Data Lens Agent (Task Output)**: factual movie count retrieved via MCP
- **AGENT 2 — Result Verification Agent (Verified Final Answer)**: `The MovieLens database contains 62,423 movies.`

## Testing

Run the complete automated pytest suite (covering database availability, FastMCP stdio connectivity, MCP tool discovery, live `get_movie_count` execution, CrewAI agent/task creation, sequential execution, MCP/Ollama/DB failure handling, and live Ollama `qwen2.5:1.5b` end-to-end execution):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
