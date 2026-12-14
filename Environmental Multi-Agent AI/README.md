# Multi-Agent AI System Using MCP, CrewAI, Ollama, and Streamlit

An Environmental Multi-Agent AI System that retrieves and analyzes real hourly air-quality measurements from a read-only SQLite database through a FastMCP server, LangChain `MultiServerMCPClient` tool adapters, three sequential CrewAI agents running locally on Ollama (`qwen2.5:1.5b`), and a Streamlit web interface.

No external paid LLM API keys are required.

---

## Architecture

```text
User Request (Streamlit UI — app.py)
    │
    ▼
CrewAI Sequential Pipeline (crew_workflow.py / agents.py — Local Ollama qwen2.5:1.5b)
    │
    ├──► Agent 1: Database Exploration Agent (Environmental Database Analyst)
    │        └──► LangChain MultiServerMCPClient + CrewAI BaseTool Adapters (mcp_client.py)
    │                 └──► FastMCP stdio Server (mcp_server.py)
    │                          └──► Read-Only SQLite (../shared_data/air_quality.db)
    │
    ├──► Agent 2: Data Quality Analysis Agent (Environmental Data Quality Analyst)
    │        ├──► Receives Agent 1 exploration output (CrewAI Task context)
    │        └──► Invokes FastMCP data-quality tools via LangChain MCP adapters
    │                 └──► Quantifies -200 missing-value sentinels vs valid readings
    │
    └──► Agent 3: Report Generation Agent (Environmental Analysis Report Writer)
             ├──► Receives Agent 1 + Agent 2 outputs (CrewAI Task context)
             └──► Produces Final Environmental Analysis Report grounded strictly in retrieved data
```

### Technology Roles

| Technology | Role in This Project |
| :--- | :--- |
| **SQLite** | Independent read-only environmental database (`../shared_data/air_quality.db`) opened with `?mode=ro` and `PRAGMA query_only = ON`. |
| **FastMCP (`mcp.server.fastmcp`)** | Stdio MCP server (`mcp_server.py`) exposing five validated, read-only environmental database tools. |
| **LangChain (`langchain`, `langchain-mcp-adapters`)** | Connects to `mcp_server.py` over stdio via `MultiServerMCPClient`, discovers MCP tools dynamically, invokes real MCP calls, and adapts them to CrewAI `BaseTool` instances (`mcp_client.py`). |
| **CrewAI (`crewai`)** | Coordinates three specialized sequential agents (`Process.sequential`) with native task guardrails enforcing real MCP tool execution and numeric grounding (`agents.py`, `crew_workflow.py`). |
| **Ollama (`qwen2.5:1.5b`)** | Runs local LLM inference over `http://localhost:11434/v1` without external API keys. |
| **Streamlit (`streamlit`)** | Interactive web interface (`app.py`) displaying database status, all three agent outputs, structured tables, and expandable raw MCP tool responses separately from AI prose. |

---

## Environmental Dataset Source & Usage Terms

- **Dataset:** UCI Machine Learning Repository — **Air Quality** (Dataset ID `360`)
- **Authors:** Saverio De Vito, Ettore Massera, Marco Piga, Luca Martinotto, and Girolamo Di Francia (ENEA — National Agency for New Technologies, Energy and Sustainable Economic Development, Italy, 2008)
- **Citation:** De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). *On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario*. Sensors and Actuators B: Chemical, 129(2), 750–757.
- **DOI:** `10.24432/C59K5F`
- **Official Source URL:** `https://archive.ics.uci.edu/static/public/360/air+quality.zip`
- **License / Usage Terms:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — free to download, adapt, and share with attribution to the original authors and UCI ML Repository.
- **Missing-Value Sentinel (`-200`):** Official UCI dataset documentation explicitly specifies that **missing measurements are tagged with `-200`**. All raw `-200` values are preserved verbatim in `../shared_data/air_quality.db` and are strictly excluded from valid statistical summaries (`min`, `max`, `mean`).

### Database Schema (`../shared_data/air_quality.db`)

- `air_quality_measurements` (**9,357** hourly records from `2004-03-10 18:00:00` to `2005-04-04 14:00:00`):
  - Timestamps: `id`, `measurement_date`, `measurement_time`, `recorded_at`, `raw_date`, `raw_time`
  - Reference analyzers: `co_gt` (mg/m^3), `nmhc_gt` (microg/m^3), `c6h6_gt` (microg/m^3), `nox_gt` (ppb), `no2_gt` (microg/m^3)
  - Metal-oxide sensors: `pt08_s1_co`, `pt08_s2_nmhc`, `pt08_s3_nox`, `pt08_s4_no2`, `pt08_s5_o3`
  - Meteorological: `temperature_c` (degC), `relative_humidity_pct` (%), `absolute_humidity`
- `measurement_field_metadata` (**13** rows): Maps each column to its original UCI CSV header, unit, category, description, and `-200.0` sentinel.
- `dataset_metadata` (**14** rows): Authoritative dataset provenance, DOI, license, record counts, and `-200` documentation.

---

## Project Structure

```text
Environmental Multi-Agent AI/
├── app.py                     # Streamlit web interface
├── agents.py                  # Three specialized CrewAI agent definitions & local Ollama LLM builder
├── crew_workflow.py           # Sequential CrewAI workflow, guardrails, and health checks
├── mcp_server.py              # FastMCP stdio server exposing 5 read-only SQLite tools
├── mcp_client.py              # LangChain MultiServerMCPClient + CrewAI BaseTool adapters + call recorder
├── database.py                # Strict read-only SQLite query & -200 analytics layer
├── config.py                  # Configuration, constants, and Ollama health check
├── setup_air_quality_db.py    # Downloads UCI Air Quality dataset and builds ../shared_data/air_quality.db
├── requirements.txt           # Pinned compatible Python dependencies
├── pytest.ini                 # Pytest configuration
├── README.md                  # Project documentation
└── tests/
    ├── test_database.py              # DB connectivity, CSV setup, schema, -200 math, read-only guard
    ├── test_mcp_integration.py       # FastMCP server, LangChain discovery, live tool execution & error paths
    ├── test_agents_and_workflow.py   # 3-agent structure + live local Ollama sequential E2E consistency
    ├── test_factual_regressions.py   # Factual accuracy, scope-separation, and UI presentation regressions
    └── test_streamlit_and_errors.py  # Streamlit AppTest UI + Ollama/MCP/SQLite unavailability handling
```

---

## Prerequisites & Setup

### 1. Python 3.12 Virtual Environment

CrewAI requires Python 3.10–3.13 (`<3.14`). Create an isolated virtual environment inside this project folder:

From the repository root (Windows with Python 3.12):

```powershell
cd "Environmental Multi-Agent AI"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
cd "Environmental Multi-Agent AI"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Local Ollama & Qwen2.5 1.5B Model

Install [Ollama](https://ollama.com/download), verify the local service is running, and pull `qwen2.5:1.5b`:

```powershell
ollama serve
ollama pull qwen2.5:1.5b
ollama list
```

### 3. Build the Independent Environmental Database

Download the official UCI Air Quality dataset and populate `../shared_data/air_quality.db` (preserving all raw `-200` values):

```powershell
python setup_air_quality_db.py
```

Optional flags:
- `--force`: Rebuild `air_quality.db` even if it already exists.
- `--keep-zip`: Retain `AirQualityUCI.zip` after importing.
- `--db-path <path>`: Write the SQLite database to a custom path.

---

## Running the Application

### Streamlit Web Interface

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (default `http://localhost:8501`). The UI presents:

1. **Environmental Database Information** (connection status, available measurement fields, dataset provenance, discovered FastMCP tools)
2. **Database Exploration Agent Output** (AI exploration summary, retrieved records, valid summaries, invoked MCP tools)
3. **Data Quality Analysis Agent Output** (AI audit, exact `-200` counts & percentages, complete vs incomplete rows, `-200` vs valid samples)
4. **Report Generation Agent Output** (Final environmental analysis report grounded in upstream outputs)
5. **Raw MCP Responses** (Expandable unmodified JSON responses separated clearly from AI explanations)

### CLI Workflow Execution

```powershell
.\.venv\Scripts\python.exe crew_workflow.py
```

### Running the FastMCP Server Directly (for MCP Inspector / Clients)

```powershell
.\.venv\Scripts\python.exe mcp_server.py
```

---

## Running Automated Tests

Run the full automated verification suite (including live FastMCP stdio communication, real SQLite verification, Streamlit `AppTest` rendering, error handling, and a live end-to-end 3-agent CrewAI run against local Ollama `qwen2.5:1.5b`):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Configuration Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AIR_QUALITY_DB_PATH` | `../shared_data/air_quality.db` | Path to the read-only environmental SQLite database. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server base URL. |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Local Ollama model name. |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | HTTP timeout for local Ollama inference requests. |
| `MCP_CALL_TIMEOUT_SECONDS` | `30` | Timeout per FastMCP stdio tool call. |
