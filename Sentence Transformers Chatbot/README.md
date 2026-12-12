# Sentence Transformers Chatbot

A terminal-based semantic question-answering chatbot that encodes Q&A pairs from an editable JSON file using `all-MiniLM-L6-v2` and matches paraphrased user questions using cosine similarity.

## Technologies Used

- Python 3.9+
- Sentence Transformers (`sentence-transformers`, model `all-MiniLM-L6-v2`)
- PyTorch (via `sentence-transformers`)
- Python `unittest`

## Project Structure

```text
Sentence Transformers Chatbot/
├── chatbot.py         # QAChatbot semantic matcher and interactive CLI
├── qa_data.json       # Editable JSON dataset of question-and-answer pairs
├── test_chatbot.py    # Unit tests covering paraphrased queries and fallback behavior
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

## Prerequisites

- Python 3.9 or higher
- Internet access on the first run to download `all-MiniLM-L6-v2` from Hugging Face (cached locally afterward)

## Installation

From the repository root:

```powershell
cd "Sentence Transformers Chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

Start the interactive terminal chatbot:

```powershell
python chatbot.py
```

Enter questions at the `You:` prompt. Type `exit`, `quit`, or `q` (or press `Ctrl+C`) to stop.

To add or modify answers, edit `qa_data.json` (each entry has `"question"` and `"answer"` string fields) and restart `chatbot.py` so embeddings are recomputed.

## Expected Output

At startup, the program loads `all-MiniLM-L6-v2` and precomputes embeddings for all questions in `qa_data.json`. For each query, it prints the matched answer and cosine similarity score (default threshold: `0.30`):

```text
You: When does the office open?
Bot: Standard working hours are Monday through Friday, from 9:00 AM to 5:00 PM.
     [Matched: "What are the working hours?" | Cosine Similarity: 0.3792]

You: I forgot my login password, how can I recover it?
Bot: Select the 'Forgot Password' link on the sign-in screen and follow the instructions sent to your registered email address.
     [Matched: "How do I reset my password?" | Cosine Similarity: 0.7824]
```

Questions scoring below the similarity threshold receive a fallback message asking the user to rephrase or add an entry to `qa_data.json`.

## Testing

Run the automated test suite:

```powershell
python -m unittest test_chatbot.py -v
```

## Troubleshooting

- **Slow first startup:** The first run downloads `all-MiniLM-L6-v2` (~90 MB) into the local Hugging Face cache. Subsequent runs load from cache.
- **Invalid dataset error:** Verify `qa_data.json` is valid JSON containing a non-empty list of objects with non-empty `"question"` and `"answer"` strings.
