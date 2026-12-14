# CrewAI Multi-Agent Orchestration with MCP Server Integration Using 3 Agents

A local, end-to-end Python multi-agent system built with **CrewAI**, **FastMCP (Model Context Protocol)**, **SQLite**, and **Ollama (`qwen2.5:1.5b`)** — with zero external paid API keys.

## Overview & Sequential Architecture

Three specialized CrewAI agents execute sequentially (`Process.sequential`) to query a genuine SQLite game database through a FastMCP server, synthesize a grounded response, and audit the final output against the raw database records:

```text
User Query
    ↓
Agent 1: Game Data Agent
    ↓
MCP Tool: search_games (FastMCP stdio server)
    ↓
SQLite Game Database (data/games.db)
    ↓
Agent 2: Game Answer Agent
    ↓
Agent 3: Game Reviewer Agent
    ↓
Final Verified Answer
```

### Three Specialized Agents

1. **Game Data Agent** (`Game database retrieval specialist`)
   - Understands the user's game-related query.
   - Invokes the MCP `search_games` tool over stdio to query SQLite.
   - Returns the matching records, `match_count`, and raw MCP JSON output.
2. **Game Answer Agent** (`Game information analyst`)
   - Receives the retrieved records from the Game Data Agent.
   - Synthesizes a clear answer strictly grounded in the retrieved database fields.
   - Never fabricates game details.
3. **Game Reviewer Agent** (`Game result reviewer`)
   - Audits the Game Answer Agent's response against the original MCP records.
   - Verifies record counts, titles, IDs, dates, ratings, platforms, and developers.
   - Corrects any unsupported claims and produces the **Final Verified Answer**.

## Dataset Provenance & Usage Terms

- **Dataset Name:** RAWG Video Games Dataset (`atalaydenknalbant/video-games-dataset`)
- **Source URL:** https://huggingface.co/datasets/atalaydenknalbant/video-games-dataset
- **Upstream API Attribution:** Video game metadata gathered from the RAWG Video Games Database API (https://rawg.io/apidocs).
- **License / Usage Terms:** Published under **CC0-1.0 (Public Domain Dedication)** on Hugging Face.
- **Data Integrity:** `setup_game_db.py` reads the official Parquet dataset via column projection (`ratings_count >= 1`, yielding 66,403 genuine rated RAWG game records out of 899,585 source rows) and preserves all original RAWG `game_id`, `slug`, and official `title` values verbatim. No records are fabricated or hardcoded.

For the primary demonstration query `"Minecraft Story Mode"`, the database genuinely returns **6 matching records**:
1. `[15916]` `Minecraft: Story Mode` (2015-10-13)
2. `[742]` `Minecraft: Story Mode - Episode 1: The Order of the Stone` (2015-10-13)
3. `[28039]` `Minecraft: Story Mode — Season Two` (2017-07-10)
4. `[44531]` `Minecraft: Story Mode - Season Two - Episode 1` (2017-07-11)
5. `[43540]` `Minecraft: Story Mode - Episode 4: A Block and a Hard Place` (2015-12-22)
6. `[43728]` `Minecraft: Story Mode - Episode 6: A Portal to Mystery` (2016-06-06)

## Project Structure

```text
CrewAI Game Multi-Agent System/
├── config.py              # Centralized paths, Ollama settings, and dataset metadata
├── database.py            # SQLite connectivity and search_games query implementation
├── setup_game_db.py       # Reproducible database builder from the public RAWG dataset
├── mcp_server.py          # FastMCP stdio server exposing the search_games MCP tool
├── tools.py               # Official MCP stdio client + CrewAI BaseTool wrapper
├── crew_workflow.py       # Ollama checks + 3 CrewAI agents + Process.sequential workflow
├── main.py                # Interactive & single-query terminal interface
├── pytest.ini             # Pytest configuration
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── data/                  # Created locally by setup_game_db.py (excluded from Git)
│   └── games.db           # Generated SQLite game database (66,403 rated RAWG records)
└── tests/
    └── test_system.py     # Pytest suite covering DB, MCP, workflow, accuracy, and error handling
```

## Setup & Installation

### 1. Prerequisites
- Python 3.10–3.13 (CrewAI requires `<3.14`; verified with Python 3.12)
- Local [Ollama](https://ollama.com/download) installed and running

### 2. Install & Verify Local Ollama Model

```powershell
# Start Ollama (if not already running as a background service)
ollama serve

# Pull the required local model
ollama pull qwen2.5:1.5b

# Confirm qwen2.5:1.5b is available
ollama list
```

### 3. Create Virtual Environment & Install Python Dependencies

From the repository root (Windows with Python 3.12):

```powershell
cd "CrewAI Game Multi-Agent System"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
cd "CrewAI Game Multi-Agent System"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 4. Build (or Recreate) the SQLite Game Database

```powershell
# Build data/games.db from the public RAWG Parquet dataset
python setup_game_db.py

# Force a clean rebuild from scratch at any time
python setup_game_db.py --force
```

## Running the Application

### Interactive Terminal Mode

```powershell
python main.py
```

Enter any game query (for example, `Minecraft Story Mode`) to run the three-agent workflow and inspect:
- Original query
- MCP `search_games` tool call and matching SQLite records
- Agent 1 (`Game Data Agent`) output
- Agent 2 (`Game Answer Agent`) output
- Agent 3 (`Game Reviewer Agent`) output
- Final verified answer

Type `exit` or `quit` (or press `Ctrl+C`) to exit cleanly.

### Single-Query / Primary Demonstration Mode

```powershell
python main.py --query "Minecraft Story Mode"
# or
python main.py --demo
```

Add `--verbose` to display detailed CrewAI step-by-step agent logs.

### Running the FastMCP Server Directly (Optional)

`tools.py` automatically launches `mcp_server.py` over MCP stdio transport on each tool call, or you can inspect/run it standalone:

```powershell
python mcp_server.py
```

## Running Tests

Run the full test suite (covering database connectivity, record retrieval, FastMCP connectivity, `search_games` execution, 6 records for `"Minecraft Story Mode"`, 3-agent configuration, live sequential CrewAI execution with local Ollama, response grounding, and missing-DB/MCP failure handling):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
