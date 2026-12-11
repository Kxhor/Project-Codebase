# Local RAG Chatbot Using Ollama, Gemma 3 and FAISS

A fully local Retrieval-Augmented Generation (RAG) chatbot that answers questions from a local text knowledge file using semantic similarity search and the open-source **Gemma 3** model running locally through **Ollama**—with zero external API keys required.

## Workflow

```text
Knowledge File (knowledge.txt)
  -> Text Chunking
  -> all-MiniLM Embeddings (sentence-transformers/all-MiniLM-L6-v2)
  -> FAISS Vector Storage (cosine similarity via IndexFlatIP)
  -> Similarity Search & Relevant Context Retrieval
  -> Gemma 3 through Ollama (local HTTP API)
  -> Generated Context-Based Answer in Gradio Chatbot UI
```

## Project Files

- `knowledge.txt` — Editable local knowledge file with sample content so the chatbot works immediately.
- `rag_pipeline.py` — Document loading, text chunking, `all-MiniLM` embedding generation, FAISS indexing/retrieval, Ollama/Gemma 3 health checks, and grounded answer generation.
- `app.py` — Interactive Gradio chatbot interface.
- `test_rag.py` — End-to-end verification tests for document loading, chunking, embeddings, FAISS search, model inference, and Gradio integration.
- `requirements.txt` — Python dependencies.

---

## Prerequisites

- **Python 3.10+** (recommended: Python 3.10–3.12 or any Python version supported by `faiss-cpu` and PyTorch wheels)
- **Ollama** installed locally to serve **Gemma 3**

---

## Step 1: Install Ollama and Download Gemma 3

### 1.1 Install Ollama

- **Windows (PowerShell):**
  ```powershell
  winget install Ollama.Ollama
  ```
  Or download the installer from https://ollama.com/download.

- **macOS:**
  ```bash
  brew install ollama
  ```

- **Linux:**
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```

### 1.2 Start Ollama

On Windows/macOS, launching the Ollama application starts the local server automatically on `http://localhost:11434`. You can also start it explicitly in a terminal:

```bash
ollama serve
```

### 1.3 Download the Gemma 3 Model

Pull the default Gemma 3 model (4B parameter variant, recommended for most laptops/desktops):

```bash
ollama pull gemma3
```

*(Optional smaller/larger variants if you prefer: `ollama pull gemma3:1b` for low-RAM machines, or `ollama pull gemma3:12b` for higher-VRAM machines.)*

### 1.4 Verify Ollama and Gemma 3

```bash
ollama list
```

Confirm that `gemma3:latest` (or your chosen `gemma3:*` tag) appears in the output. You can also test it directly:

```bash
ollama run gemma3 "Hello"
```

---

## Step 2: Set Up the Python Environment

Open a terminal inside the project directory and create a virtual environment:

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note:** On the very first run, `sentence-transformers` downloads the `sentence-transformers/all-MiniLM-L6-v2` weights (~90 MB) into your local Hugging Face cache. After that, embeddings run completely offline.

---

## Step 3: Run the Chatbot

Make sure Ollama is running, then launch the Gradio interface:

```bash
python app.py
```

Open the local URL printed in the terminal (default: `http://127.0.0.1:7860`) in your browser and ask questions about the contents of `knowledge.txt`.

### Optional Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_MODEL` | `gemma3` | Ollama model tag to use (e.g., `gemma3`, `gemma3:1b`, `gemma3:4b`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `KNOWLEDGE_FILE` | `knowledge.txt` | Path to the local knowledge text file |
| `GRADIO_SERVER_PORT` | `7860` | Port for the Gradio web interface |

---

## Customizing the Knowledge Base

1. Open `knowledge.txt` in any text editor.
2. Replace or edit the text with your own plain-text knowledge.
3. Restart `python app.py` so the chunks and FAISS index are rebuilt from the updated file.

---

## Step 4: Run Tests

Run the verification test suite to test document loading, chunking, `all-MiniLM` embeddings, FAISS similarity search, prompt grounding, Gradio interface construction, and live Ollama/Gemma 3 inference (when Ollama is running with `gemma3`):

```bash
python test_rag.py
```

---

## Troubleshooting

- **Cannot reach Ollama at `http://localhost:11434`**: Start the Ollama app or run `ollama serve` in a separate terminal.
- **Model `'gemma3'` is not installed**: Run `ollama pull gemma3` and confirm with `ollama list`.
- **Windows `ImportError: DLL load failed ... An Application Control policy has blocked this file`**: Windows Smart App Control / Application Control can block newly downloaded unsigned Python C-extension wheels (such as `faiss-cpu` or `regex`). Allow the Python environment / wheels under your organization's or Windows security policy, or run inside an approved environment (such as WSL2 / Linux or a machine where those wheels are permitted).
- **Out-of-scope questions**: The model is instructed to answer strictly from the retrieved `knowledge.txt` context and explicitly state when the answer is not available in the knowledge file.
