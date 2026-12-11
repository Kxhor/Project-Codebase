# AI & Machine Learning Project Codebase

A curated collection of five independent, end-to-end AI and Machine Learning applications spanning **Computer Vision**, **Natural Language Processing (NLP)**, **Semantic Search**, and **Local Retrieval-Augmented Generation (RAG)**.

Each project is self-contained inside its own directory with dedicated source code, dependencies (`requirements.txt`), datasets/knowledge files, tests (where applicable), and a detailed project-specific `README.md`.

---

## Projects Overview

| # | Project | Domain | Key Technologies | Documentation |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [YOLO Object Detection](./YOLO%20Object%20Detection/) | Computer Vision | Python, YOLOv8 (`ultralytics`), OpenCV | [README](./YOLO%20Object%20Detection/README.md) |
| 2 | [Hand Tracking](./Hand%20Tracking/) | Computer Vision | Python, MediaPipe (`HandLandmarker`), OpenCV, NumPy, Pillow | [README](./Hand%20Tracking/README.md) |
| 3 | [Sentence Transformers Chatbot](./Sentence%20Transformers%20Chatbot/) | NLP / Semantic Q&A | Python, Sentence Transformers (`all-MiniLM-L6-v2`), Cosine Similarity | [README](./Sentence%20Transformers%20Chatbot/README.md) |
| 4 | [Gradio Chatbot](./Gradio%20Chatbot/) | NLP / Web UI | Python, Gradio, Sentence Transformers (`all-MiniLM-L6-v2`), Cosine Similarity | [README](./Gradio%20Chatbot/README.md) |
| 5 | [RAG Chatbot](./RAG%20Chatbot/) | Generative AI / Local RAG | Python, Ollama, Gemma 3, FAISS, Sentence Transformers, Gradio | [README](./RAG%20Chatbot/README.md) |

---

## Repository Structure

```text
Project-Codebase/
├── README.md
├── .gitignore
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
└── RAG Chatbot/
    ├── app.py
    ├── rag_pipeline.py
    ├── knowledge.txt
    ├── test_rag.py
    ├── requirements.txt
    └── README.md
```

> **Note:** Virtual environments (`.venv/`), caches (`__pycache__/`, `.gradio/`, `.pytest_cache/`), and downloadable model weights (`yolov8n.pt`, `hand_landmarker.task`, Hugging Face embeddings) are excluded from Git via `.gitignore` and automatically downloaded on first run.

---

## Project Descriptions, Setup & Execution

Each project manages its own isolated Python virtual environment and dependencies. Clone this repository first:

```bash
git clone https://github.com/Kxhor/Project-Codebase.git
cd Project-Codebase
```

---

### 1. [YOLO Object Detection](./YOLO%20Object%20Detection/)

Real-time object detection using **YOLOv8** (`yolov8n.pt`) and **OpenCV** connected to a mobile camera stream (HTTP/MJPEG/RTSP) or virtual webcam. Filters detections to five everyday categories (**Person**, **Laptop**, **Bottle**, **Keyboard**, **Remote**) and overlays live bounding boxes, class labels, and confidence scores.

- **Technologies:** Python, Ultralytics YOLOv8, OpenCV
- **Documentation:** [YOLO Object Detection/README.md](./YOLO%20Object%20Detection/README.md)

**Installation & Execution:**

```powershell
cd "YOLO Object Detection"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run with a webcam / virtual camera index (e.g., 0 or 1)
python detect.py --source 0

# Or run with a mobile Wi-Fi IP camera stream
python detect.py --source http://192.168.1.25:8080/video
```

---

### 2. [Hand Tracking](./Hand%20Tracking/)

Real-time 21-point hand landmark tracking, rotation- and handedness-invariant finger counting, and stabilized 5-gesture recognition (**Closed Fist → Stop**, **Thumbs Up → Good**, **Peace → Welcome**, **Three Fingers → Nice**, **Open Palm → Hello**) built with **MediaPipe Tasks API** and **OpenCV**. Supports virtual cameras, Wi-Fi IP/RTSP streams, and screen-cast region capture.

- **Technologies:** Python, MediaPipe (`HandLandmarker`), OpenCV, NumPy, Pillow, Pytest
- **Documentation:** [Hand Tracking/README.md](./Hand%20Tracking/README.md)

**Installation & Execution:**

```powershell
cd "Hand Tracking"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# List available cameras
python main.py --list-cameras

# Run with default camera (index 0) or mobile stream
python main.py --source 0
```

**Tests:**

```powershell
pip install pytest
python -m pytest -v
```

---

### 3. [Sentence Transformers Chatbot](./Sentence%20Transformers%20Chatbot/)

A lightweight terminal-based semantic Question Answering chatbot that encodes stored Q&A pairs from `qa_data.json` with `all-MiniLM-L6-v2` and retrieves the closest answer to paraphrased user queries using **Cosine Similarity**.

- **Technologies:** Python, Sentence Transformers (`all-MiniLM-L6-v2`), PyTorch/Cosine Similarity
- **Documentation:** [Sentence Transformers Chatbot/README.md](./Sentence%20Transformers%20Chatbot/README.md)

**Installation & Execution:**

```powershell
cd "Sentence Transformers Chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python chatbot.py
```

**Tests:**

```powershell
python -m unittest test_chatbot.py -v
```

---

### 4. [Gradio Chatbot](./Gradio%20Chatbot/)

An interactive browser-based Q&A chatbot combining **Sentence Transformers** (`all-MiniLM-L6-v2`) and cosine similarity retrieval over `data/qa_dataset.json` with a **Gradio** conversational web interface.

- **Technologies:** Python, Gradio, Sentence Transformers (`all-MiniLM-L6-v2`), Cosine Similarity
- **Documentation:** [Gradio Chatbot/README.md](./Gradio%20Chatbot/README.md)

**Installation & Execution:**

```powershell
cd "Gradio Chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python app.py
```

Open the local URL printed by Gradio (default: `http://127.0.0.1:7860`).

**Tests:**

```powershell
python -m unittest discover -s tests -v
```

---

### 5. [RAG Chatbot](./RAG%20Chatbot/)

A fully local **Retrieval-Augmented Generation (RAG)** chatbot with zero external API keys. It chunks `knowledge.txt`, embeds chunks using `sentence-transformers/all-MiniLM-L6-v2`, indexes them in a **FAISS** (`IndexFlatIP`) vector store for semantic retrieval, and generates grounded answers using **Gemma 3** served locally via **Ollama** inside a **Gradio** web UI.

- **Technologies:** Python, Ollama, Gemma 3, FAISS (`faiss-cpu`), Sentence Transformers, Gradio, NumPy, Requests
- **Documentation:** [RAG Chatbot/README.md](./RAG%20Chatbot/README.md)

**Prerequisites:**

Install [Ollama](https://ollama.com/download), start the Ollama service (`ollama serve`), and pull Gemma 3:

```bash
ollama pull gemma3
```

**Installation & Execution:**

```powershell
cd "RAG Chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python app.py
```

Open the local URL printed by Gradio (default: `http://127.0.0.1:7860`).

**Tests:**

```powershell
python test_rag.py
```

---

## Testing Summary

| Project | Test Command |
| :--- | :--- |
| **Hand Tracking** | `cd "Hand Tracking" && python -m pytest -v` |
| **Sentence Transformers Chatbot** | `cd "Sentence Transformers Chatbot" && python -m unittest test_chatbot.py -v` |
| **Gradio Chatbot** | `cd "Gradio Chatbot" && python -m unittest discover -s tests -v` |
| **RAG Chatbot** | `cd "RAG Chatbot" && python test_rag.py` |
| **YOLO Object Detection** | Live camera verification via `python detect.py --source <camera_or_url>` |
