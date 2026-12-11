# Interactive Chatbot Using Gradio and Sentence Transformers

An interactive web-based Q&A chatbot built with **Python**, **Sentence Transformers**, **Cosine Similarity**, and **Gradio**. It accepts natural-language user questions, converts them into dense semantic embeddings, computes cosine similarity against precomputed embeddings of stored questions, and returns the most relevant stored answer.

## How It Works

1. Loads stored question-and-answer pairs from the editable JSON file [`data/qa_dataset.json`](data/qa_dataset.json).
2. Loads the pretrained Sentence Transformers model (`sentence-transformers/all-MiniLM-L6-v2`).
3. Precomputes normalized embeddings for all stored questions once at startup.
4. When a user submits a question in the Gradio chat interface:
   - Encodes the user question into an embedding.
   - Computes cosine similarity against all precomputed stored question embeddings.
   - Identifies the most semantically similar stored question and returns its corresponding answer.

For example, even though the dataset stores `"What is the capital of India?"`, asking `"Which city is India's capital?"` matches it semantically and returns `"The capital of India is New Delhi."`.

## Project Structure

```text
.
├── app.py                  # Gradio chatbot web interface
├── chatbot.py              # Sentence Transformers + cosine similarity engine
├── data/
│   └── qa_dataset.json     # Editable JSON question-and-answer dataset
├── tests/
│   └── test_chatbot.py     # End-to-end semantic matching & Gradio workflow tests
├── requirements.txt        # Python dependencies
└── README.md               # Setup and usage instructions
```

## Setup Instructions

1. **Create and activate a virtual environment** (recommended):

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   python -m pip install -r requirements.txt
   ```

   > **Note:** On the first run, Sentence Transformers downloads the `sentence-transformers/all-MiniLM-L6-v2` model weights (~90 MB) and caches them locally.

## Launch the Application

Run the exact command below to start the Gradio chatbot:

```bash
python app.py
```

Gradio will print a local URL (typically `http://127.0.0.1:7860`). Open it in your browser to ask multiple questions and view answers in the chat interface.

## Editing the Q&A Dataset

You can add, modify, or remove questions at any time by editing `data/qa_dataset.json`:

```json
[
  {
    "question": "What is the capital of India?",
    "answer": "The capital of India is New Delhi."
  }
]
```

Save the file and restart `python app.py` so the updated question embeddings are precomputed.

## Running Tests

Verify the complete question-and-answer workflow (dataset loading, embedding precomputation, paraphrased matching, fallback handling, and Gradio interface):

```bash
python -m unittest discover -s tests -v
```
