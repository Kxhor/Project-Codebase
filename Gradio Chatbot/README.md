# Gradio Chatbot

A browser-based semantic Q&A chatbot built with Gradio and Sentence Transformers (`all-MiniLM-L6-v2`). At startup, it precomputes normalized embeddings for stored questions, answers, and combined Q&A pairs from `data/qa_dataset.json`, then verifies both question similarity and Q&A alignment before returning an answer so template-similar unrelated questions are rejected.

## Technologies Used

- Python 3.10+
- Gradio (`gradio>=5.0.0`)
- Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)
- PyTorch
- Python `unittest` and `gradio_client`

## Project Structure

```text
Gradio Chatbot/
├── app.py                  # Gradio ChatInterface web application
├── chatbot.py              # SemanticChatbot engine with calibrated similarity thresholds
├── data/
│   └── qa_dataset.json     # Editable JSON dataset of question-and-answer pairs
├── tests/
│   └── test_chatbot.py     # Unit and live Gradio roundtrip tests
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md               # Project documentation
```

## Prerequisites

- Python 3.10 or higher
- Internet access on the first run to download `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) into the local Hugging Face cache

## Installation

From the repository root:

```powershell
cd "Gradio Chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

Launch the Gradio web interface:

```powershell
python app.py
```

Open the local URL printed by Gradio in a browser (default: `http://127.0.0.1:7860`).

To customize the Q&A pairs, edit `data/qa_dataset.json` and restart `python app.py`.

## Expected Output

- Paraphrased questions matching a stored topic (for example, `"Which city is India's capital?"`) return the stored answer along with the matched stored question and cosine similarity score.
- Both question similarity (`>= 0.58`) and Q&A support similarity (`>= 0.60`) must pass; unrelated questions with similar phrasing (such as `"What is the capital of Japan?"` or `"What is the boiling point of liquid nitrogen?"`) return the fallback message instead of a false match.

## Testing

Run the full test suite (dataset loading, embedding precomputation, paraphrased matches, unrelated-question rejection, multi-turn chat, and live Gradio server roundtrip):

```powershell
python -m unittest discover -s tests -v
```

## Troubleshooting

- **Port 7860 already in use:** Stop any other running Gradio process or set `GRADIO_SERVER_PORT` before running `python app.py`.
- **Offline startup:** `SemanticChatbot` tries `local_files_only=True` first and falls back to downloading from Hugging Face only if the model is not already cached.
