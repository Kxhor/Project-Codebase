# AI & Machine Learning Projects

This repository contains twelve independent Python AI and Machine Learning projects covering computer vision, semantic search, local Retrieval-Augmented Generation (RAG), LangChain SQL agents, Model Context Protocol (MCP) integrations, and CrewAI multi-agent systems.

Each project lives in its own directory with dedicated source code, `requirements.txt`, tests, and project-specific documentation. All local LLM projects run through Ollama with no external API keys required.

## Projects

| # | Project | Purpose | Main Technologies | Directory |
| :-: | :--- | :--- | :--- | :--- |
| 1 | YOLO Object Detection | Real-time detection of five COCO object classes (Person, Laptop, Bottle, Keyboard, Remote) from webcam or mobile streams | Python, YOLOv8 (`ultralytics`), OpenCV | [YOLO Object Detection](./YOLO%20Object%20Detection/) |
| 2 | Hand Tracking | Real-time 21-point hand landmark tracking, finger counting, and stabilized 5-gesture recognition from cameras or screen capture | Python, MediaPipe (`HandLandmarker`), OpenCV, NumPy, Pillow | [Hand Tracking](./Hand%20Tracking/) |
| 3 | Sentence Transformers Chatbot | Terminal semantic Q&A chatbot matching paraphrased questions to an editable JSON dataset via cosine similarity | Python, Sentence Transformers (`all-MiniLM-L6-v2`) | [Sentence Transformers Chatbot](./Sentence%20Transformers%20Chatbot/) |
| 4 | Gradio Chatbot | Browser Q&A chatbot with calibrated question and Q&A alignment thresholds to reject unrelated queries | Python, Gradio, Sentence Transformers (`all-MiniLM-L6-v2`) | [Gradio Chatbot](./Gradio%20Chatbot/) |
| 5 | RAG Chatbot | Local RAG chatbot indexing a text knowledge base in FAISS and answering questions with Gemma 3 via Ollama | Python, Ollama (`gemma3`), FAISS, Sentence Transformers, Gradio | [RAG Chatbot](./RAG%20Chatbot/) |
| 6 | LangChain AI Agent | Terminal LangChain SQL agent querying MovieLens 25M through seven read-only SQLite tools | Python, LangChain, Ollama (`qwen2.5:1.5b`), SQLite | [LangChain AI Agent](./LangChain%20AI%20Agent/) |
| 7 | MCP Database Integration | FastMCP server connected to a LangChain agent via `MultiServerMCPClient` with schema-aware retries and Streamlit tool trace | Python, FastMCP, LangChain, `MultiServerMCPClient`, Ollama (`qwen2.5:1.5b`), Streamlit | [MCP Database Integration](./MCP%20Database%20Integration/) |
| 8 | MCP Streamlit AI Agent | Multi-session Streamlit chatbot over FastMCP and LangChain with per-session chat isolation and strict output grounding | Python, FastMCP, LangChain, `MultiServerMCPClient`, Streamlit, Ollama (`qwen2.5:1.5b`) | [MCP Streamlit AI Agent](./MCP%20Streamlit%20AI%20Agent/) |
| 9 | CrewAI Multi-Agent Orchestration | Two-agent sequential CrewAI pipeline pairing a MovieLens Data Lens Agent with a Result Verification Agent | Python 3.12, CrewAI, LiteLLM, Ollama (`qwen2.5:1.5b`), SQLite | [CrewAI Multi-Agent Orchestration](./CrewAI%20Multi-Agent%20Orchestration/) |
| 10 | CrewAI MCP Server Integration | Two-agent sequential CrewAI workflow connecting to Project 7's FastMCP MovieLens stdio server via native CrewAI MCP client wrappers | Python 3.12, CrewAI, FastMCP, MCP, LiteLLM, Ollama (`qwen2.5:1.5b`) | [CrewAI MCP Server Integration](./CrewAI%20MCP%20Server%20Integration/) |
| 11 | CrewAI Game Multi-Agent System | Three-agent sequential CrewAI pipeline querying a RAWG Video Games SQLite database through a FastMCP stdio server with independent fact auditing | Python 3.12, CrewAI, FastMCP, MCP, LiteLLM, Ollama (`qwen2.5:1.5b`), SQLite, PyArrow | [CrewAI Game Multi-Agent System](./CrewAI%20Game%20Multi-Agent%20System/) |
| 12 | Environmental Multi-Agent AI | Three-agent sequential CrewAI + Streamlit system analyzing UCI Air Quality hourly measurements and `-200` missing-value sentinels via FastMCP and LangChain MCP adapters | Python 3.12, CrewAI, LangChain (`MultiServerMCPClient`), FastMCP, Streamlit, Pandas, Ollama (`qwen2.5:1.5b`), SQLite | [Environmental Multi-Agent AI](./Environmental%20Multi-Agent%20AI/) |

### How the Database-Backed Agent Projects (6–12) Differ

Projects 6 through 10 query the shared read-only MovieLens 25M SQLite database (`shared_data/movielens.db`) using local Ollama (`qwen2.5:1.5b`), while Projects 11 and 12 introduce separate domain databases and three-agent workflows:

- **Project 6 ([LangChain AI Agent](./LangChain%20AI%20Agent/))**: Direct LangChain SQL agent in the terminal with seven local SQLite tools and SQL safety validation.
- **Project 7 ([MCP Database Integration](./MCP%20Database%20Integration/))**: Decouples database access behind a FastMCP stdio server discovered dynamically by LangChain via `MultiServerMCPClient`, with schema-guided retry for failed tool calls, compound-query handling, and cross-tool contamination checks.
- **Project 8 ([MCP Streamlit AI Agent](./MCP%20Streamlit%20AI%20Agent/))**: Multi-user Streamlit chat application built on FastMCP and `MultiServerMCPClient` with independent per-browser-tab session state (`session_store.py`), session-scoped conversation clearing, and strict multi-turn output grounding.
- **Project 9 ([CrewAI Multi-Agent Orchestration](./CrewAI%20Multi-Agent%20Orchestration/))**: CrewAI `Process.sequential` two-agent workflow where the MovieLens Data Lens Agent runs the initial query and the Result Verification Agent independently re-queries SQLite to confirm the final answer.
- **Project 10 ([CrewAI MCP Server Integration](./CrewAI%20MCP%20Server%20Integration/))**: Reuses Project 7's FastMCP stdio server from CrewAI via `MCPServerStdio` / `MCPClient` with dynamic tool discovery and flat Pydantic schema normalization so CrewAI agents query MovieLens exclusively through MCP.
- **Project 11 ([CrewAI Game Multi-Agent System](./CrewAI%20Game%20Multi-Agent%20System/))**: Three-agent sequential CrewAI CLI (`Game Data Agent` → `Game Answer Agent` → `Game Reviewer Agent`) backed by a dedicated RAWG Video Games SQLite database (`data/games.db`) exposed through FastMCP `search_games`, with independent MCP fact verification.
- **Project 12 ([Environmental Multi-Agent AI](./Environmental%20Multi-Agent%20AI/))**: Three-agent sequential CrewAI + Streamlit app (`Database Exploration Agent` → `Data Quality Analysis Agent` → `Report Generation Agent`) querying the UCI Air Quality SQLite database (`shared_data/air_quality.db`) through FastMCP and LangChain `MultiServerMCPClient` adapters, with dual-scope metrics, `-200` sentinel handling, and raw MCP JSON inspection.

## Repository Structure

```text
Project-Codebase/
├── README.md
├── .gitignore
├── shared_data/
│   ├── README.md
│   └── setup_movielens_db.py
├── YOLO Object Detection/
│   ├── detect.py
│   ├── requirements.txt
│   └── README.md
├── Hand Tracking/
│   ├── main.py
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── README.md
│   ├── hand_tracking/
│   │   ├── __init__.py
│   │   ├── gesture_recognizer.py
│   │   ├── overlay.py
│   │   ├── tracker.py
│   │   └── video_source.py
│   └── tests/
│       ├── test_gesture_recognizer.py
│       └── test_pipeline.py
├── Sentence Transformers Chatbot/
│   ├── chatbot.py
│   ├── qa_data.json
│   ├── test_chatbot.py
│   ├── requirements.txt
│   └── README.md
├── Gradio Chatbot/
│   ├── app.py
│   ├── chatbot.py
│   ├── requirements.txt
│   ├── README.md
│   ├── data/
│   │   └── qa_dataset.json
│   └── tests/
│       └── test_chatbot.py
├── RAG Chatbot/
│   ├── app.py
│   ├── rag_pipeline.py
│   ├── knowledge.txt
│   ├── test_rag.py
│   ├── requirements.txt
│   └── README.md
├── LangChain AI Agent/
│   ├── main.py
│   ├── agent.py
│   ├── db_tools.py
│   ├── setup_database.py
│   ├── test_agent.py
│   ├── requirements.txt
│   └── README.md
├── MCP Database Integration/
│   ├── app.py
│   ├── agent.py
│   ├── mcp_server.py
│   ├── db.py
│   ├── config.py
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── README.md
│   └── tests/
│       ├── conftest.py
│       ├── test_mcp_tools.py
│       ├── test_mcp_integration.py
│       └── test_agent_and_streamlit.py
├── MCP Streamlit AI Agent/
│   ├── app.py
│   ├── agent.py
│   ├── mcp_server.py
│   ├── database.py
│   ├── session_store.py
│   ├── ollama_utils.py
│   ├── config.py
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── README.md
│   └── tests/
│       ├── test_database.py
│       ├── test_mcp_server.py
│       ├── test_agent_grounding.py
│       ├── test_session_isolation.py
│       └── test_agent_e2e.py
├── CrewAI Multi-Agent Orchestration/
│   ├── main.py
│   ├── crew_workflow.py
│   ├── tools.py
│   ├── database.py
│   ├── config.py
│   ├── test_database.py
│   ├── requirements.txt
│   └── README.md
├── CrewAI MCP Server Integration/
│   ├── main.py
│   ├── crew_workflow.py
│   ├── mcp_client.py
│   ├── config.py
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── README.md
│   └── tests/
│       └── test_crewai_mcp.py
├── CrewAI Game Multi-Agent System/
│   ├── main.py
│   ├── crew_workflow.py
│   ├── mcp_server.py
│   ├── tools.py
│   ├── database.py
│   ├── setup_game_db.py
│   ├── config.py
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── README.md
│   └── tests/
│       └── test_system.py
└── Environmental Multi-Agent AI/
    ├── app.py
    ├── agents.py
    ├── crew_workflow.py
    ├── mcp_server.py
    ├── mcp_client.py
    ├── database.py
    ├── setup_air_quality_db.py
    ├── config.py
    ├── pytest.ini
    ├── requirements.txt
    ├── README.md
    └── tests/
        ├── test_database.py
        ├── test_mcp_integration.py
        ├── test_agents_and_workflow.py
        ├── test_factual_regressions.py
        └── test_streamlit_and_errors.py
```

Virtual environments (`.venv/`), caches (`.pytest_cache/`, `.pytest_tmp/`, `.crewai_local/`), downloaded model weights (`yolov8n.pt`, `hand_landmarker.task`, Hugging Face caches), and generated local SQLite databases and dataset archives (`shared_data/movielens.db`, `shared_data/air_quality.db`, `CrewAI Game Multi-Agent System/data/games.db`, `shared_data/ml-25m.zip`, `shared_data/ml-25m/`) are excluded from Git via `.gitignore`.

## Local Databases

The database-backed agent projects generate their SQLite databases locally from public datasets:

- **MovieLens 25M (`shared_data/movielens.db`)** — Shared read-only SQLite database used by Projects 6, 7, 8, 9, and 10 (`?mode=ro` and `PRAGMA query_only = ON`). Build it once from the repository root using standard-library Python:

```bash
python shared_data/setup_movielens_db.py
```

  This downloads the GroupLens MovieLens 25M archive, imports `movies` (`62,423` rows) and `ratings` (`25,000,095` rows), creates analytical indexes, and removes the temporary archive unless `--keep-zip` is passed.

- **RAWG Video Games (`CrewAI Game Multi-Agent System/data/games.db`)** — Used by Project 11. Build it from inside `CrewAI Game Multi-Agent System/` (with its `.venv` activated):

```bash
python setup_game_db.py
```

  This projects metadata columns from the public CC0-1.0 RAWG Parquet dataset on Hugging Face into `66,403` rated game records.

- **UCI Air Quality (`shared_data/air_quality.db`)** — Read-only environmental database used by Project 12. Build it from inside `Environmental Multi-Agent AI/`:

```bash
python setup_air_quality_db.py
```

  This downloads the UCI Air Quality dataset (ID 360, CC BY 4.0) and imports `9,357` hourly records while preserving raw `-200` missing-value sentinels verbatim.

See [shared_data/README.md](./shared_data/README.md) for schema details and options.

## Platform Prerequisites

- **Isolated Virtual Environments**: Keep a separate `.venv` inside each project directory so dependency pins do not conflict.
- **Ollama Models**: Projects 5–12 require [Ollama](https://ollama.com/download) running locally (`ollama serve`):
  - Project 5 (RAG Chatbot): `ollama pull gemma3`
  - Projects 6–12 (LangChain, MCP, and CrewAI Agents): `ollama pull qwen2.5:1.5b`
- **Python 3.12 for CrewAI (Projects 9–12)**: CrewAI requires Python 3.10–3.13 (`<3.14`). Create environments for Projects 9, 10, 11, and 12 with Python 3.12 (for example, `py -3.12 -m venv .venv` on Windows or `python3.12 -m venv .venv` on macOS/Linux).
- **WSL2 for RAG Chatbot (Project 5 on Windows)**: On Windows machines with Windows Application Control (Smart App Control) enabled, unsigned native Python extensions such as `faiss-cpu` or `regex` may be blocked. Project 5 is verified in WSL2 (Ubuntu/Linux) using a Linux virtual environment connected to Ollama.

## Installation and Execution

Clone the repository first:

```bash
git clone https://github.com/Kxhor/Project-Codebase.git
cd Project-Codebase
```

Each project follows the same isolated setup pattern (adjusting Python version or WSL2 where noted above):

```powershell
cd "<Project Directory>"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Quick Run Reference

| # | Project | Execution Command (inside project directory) | Documentation |
| :-: | :--- | :--- | :--- |
| 1 | YOLO Object Detection | `python detect.py --source 0` | [README](./YOLO%20Object%20Detection/README.md) |
| 2 | Hand Tracking | `python main.py --source 0` | [README](./Hand%20Tracking/README.md) |
| 3 | Sentence Transformers Chatbot | `python chatbot.py` | [README](./Sentence%20Transformers%20Chatbot/README.md) |
| 4 | Gradio Chatbot | `python app.py` | [README](./Gradio%20Chatbot/README.md) |
| 5 | RAG Chatbot | `python app.py` *(WSL2 on Windows with Application Control)* | [README](./RAG%20Chatbot/README.md) |
| 6 | LangChain AI Agent | `python main.py` | [README](./LangChain%20AI%20Agent/README.md) |
| 7 | MCP Database Integration | `python -m streamlit run app.py` | [README](./MCP%20Database%20Integration/README.md) |
| 8 | MCP Streamlit AI Agent | `python -m streamlit run app.py` | [README](./MCP%20Streamlit%20AI%20Agent/README.md) |
| 9 | CrewAI Multi-Agent Orchestration | `python main.py` *(Python 3.12 `.venv`)* | [README](./CrewAI%20Multi-Agent%20Orchestration/README.md) |
| 10 | CrewAI MCP Server Integration | `python main.py` *(Python 3.12 `.venv`)* | [README](./CrewAI%20MCP%20Server%20Integration/README.md) |
| 11 | CrewAI Game Multi-Agent System | `python main.py` *(or `python main.py --demo`, Python 3.12 `.venv`)* | [README](./CrewAI%20Game%20Multi-Agent%20System/README.md) |
| 12 | Environmental Multi-Agent AI | `python -m streamlit run app.py` *(Python 3.12 `.venv`)* | [README](./Environmental%20Multi-Agent%20AI/README.md) |

## Testing

Run each project's test suite inside its own virtual environment:

| # | Project | Test Command (inside project directory) |
| :-: | :--- | :--- |
| 1 | YOLO Object Detection | `python -m py_compile detect.py` and `python detect.py --help` (plus live camera run) |
| 2 | Hand Tracking | `python -m pytest -v` |
| 3 | Sentence Transformers Chatbot | `python -m unittest test_chatbot.py -v` |
| 4 | Gradio Chatbot | `python -m unittest discover -s tests -v` |
| 5 | RAG Chatbot | `python test_rag.py` *(in WSL2 Linux environment on Windows with Application Control)* |
| 6 | LangChain AI Agent | `python -m pytest test_agent.py -v` |
| 7 | MCP Database Integration | `python -m pytest -v` |
| 8 | MCP Streamlit AI Agent | `python -m pytest -v` |
| 9 | CrewAI Multi-Agent Orchestration | `python -m pytest -v` |
| 10 | CrewAI MCP Server Integration | `python -m pytest -v` |
| 11 | CrewAI Game Multi-Agent System | `python -m pytest -v` |
| 12 | Environmental Multi-Agent AI | `python -m pytest -v` |
