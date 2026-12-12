# AI & Machine Learning Projects

This repository contains nine independent Python AI and Machine Learning projects covering computer vision, semantic search, local Retrieval-Augmented Generation (RAG), LangChain SQL agents, Model Context Protocol (MCP) integrations, and CrewAI multi-agent orchestration.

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

### How Projects 6–9 Differ

Projects 6 through 9 all query the same shared read-only MovieLens 25M SQLite database using local Ollama (`qwen2.5:1.5b`), but each uses a distinct agent architecture:

- **Project 6 ([LangChain AI Agent](./LangChain%20AI%20Agent/))**: Direct LangChain SQL agent in the terminal with seven local SQLite tools and SQL safety validation.
- **Project 7 ([MCP Database Integration](./MCP%20Database%20Integration/))**: Decouples database access behind a FastMCP stdio server discovered dynamically by LangChain via `MultiServerMCPClient`, with schema-guided retry for failed tool calls, compound-query handling, and cross-tool contamination checks.
- **Project 8 ([MCP Streamlit AI Agent](./MCP%20Streamlit%20AI%20Agent/))**: Multi-user Streamlit chat application built on FastMCP and `MultiServerMCPClient` with independent per-browser-tab session state (`session_store.py`), session-scoped conversation clearing, and strict multi-turn output grounding.
- **Project 9 ([CrewAI Multi-Agent Orchestration](./CrewAI%20Multi-Agent%20Orchestration/))**: CrewAI `Process.sequential` multi-agent workflow where the MovieLens Data Lens Agent runs the initial query and the Result Verification Agent independently re-queries SQLite to confirm the final answer.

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
└── CrewAI Multi-Agent Orchestration/
    ├── main.py
    ├── crew_workflow.py
    ├── tools.py
    ├── database.py
    ├── config.py
    ├── test_database.py
    ├── requirements.txt
    └── README.md
```

Virtual environments (`.venv/`), caches, downloaded model weights (`yolov8n.pt`, `hand_landmarker.task`, Hugging Face caches), and generated MovieLens data files (`shared_data/movielens.db`, `shared_data/ml-25m.zip`, `shared_data/ml-25m/`) are excluded from Git via `.gitignore`.

## Shared MovieLens 25M Database

Projects 6, 7, 8, and 9 share one local SQLite database at `shared_data/movielens.db` (read-only access via `?mode=ro` and `PRAGMA query_only = ON`). Build it once from the repository root using standard-library Python:

```bash
python shared_data/setup_movielens_db.py
```

This downloads the official GroupLens MovieLens 25M archive, imports `movies` (`62,423` rows) and `ratings` (`25,000,095` rows), creates analytical indexes, and removes the temporary archive unless `--keep-zip` is passed. See [shared_data/README.md](./shared_data/README.md) for schema details and options.

## Platform Prerequisites

- **Isolated Virtual Environments**: Keep a separate `.venv` inside each project directory so dependency pins do not conflict.
- **Ollama Models**: Projects 5–9 require [Ollama](https://ollama.com/download) running locally (`ollama serve`):
  - Project 5 (RAG Chatbot): `ollama pull gemma3`
  - Projects 6–9 (MovieLens Agents): `ollama pull qwen2.5:1.5b`
- **Python 3.12 for CrewAI (Project 9)**: CrewAI requires Python 3.10–3.13 (`<3.14`). Create its environment with Python 3.12 (for example, `py -3.12 -m venv .venv` on Windows or `python3.12 -m venv .venv` on macOS/Linux).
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
