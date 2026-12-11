# Question Answering Chatbot Using Sentence Transformers

A lightweight terminal-based Question Answering (Q&A) chatbot built with **Python**, **Sentence Transformers**, and **Cosine Similarity**. It understands user questions phrased in different ways by comparing semantic embeddings rather than relying on exact keyword matching.

## How It Works

1. Loads stored question-and-answer pairs from an editable JSON file (`qa_data.json`).
2. Loads the lightweight `all-MiniLM-L6-v2` Sentence Transformers model.
3. Precomputes semantic embeddings for all stored questions once at startup.
4. Converts each incoming user question into an embedding.
5. Calculates the cosine similarity between the user's question embedding and all precomputed question embeddings.
6. Selects the stored question with the highest similarity score and displays the corresponding answer.

## Project Structure

```text
.
├── chatbot.py         # Core QAChatbot class and interactive terminal interface
├── qa_data.json       # Editable JSON dataset of questions and answers
├── test_chatbot.py    # Automated test suite with differently worded questions
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

## Prerequisites

- Python 3.9 or higher
- Internet connection on the first run to download the `all-MiniLM-L6-v2` model from Hugging Face (cached locally afterward)

## Installation

1. (Recommended) Create and activate a virtual environment:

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

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the interactive terminal chatbot:

```bash
python chatbot.py
```

Type your questions continuously at the `You:` prompt. Type `exit`, `quit`, or `q` to stop.

### Example Session

```text
You: When does the office open?
Bot: Standard working hours are Monday through Friday, from 9:00 AM to 5:00 PM.
     [Matched: "What are the working hours?" | Cosine Similarity: 0.3792]

You: I forgot my login password, how can I recover it?
Bot: Select the 'Forgot Password' link on the sign-in screen and follow the instructions sent to your registered email address.
     [Matched: "How do I reset my password?" | Cosine Similarity: 0.7824]

You: exit
Bot: Goodbye!
```

## Customizing the Dataset

Open `qa_data.json` and add, edit, or remove objects using the following format:

```json
[
  {
    "question": "Your stored question here?",
    "answer": "The corresponding answer here."
  }
]
```

Restart `chatbot.py` after editing `qa_data.json` so the updated question embeddings are precomputed.

## Running Tests

Verify semantic matching across differently worded questions:

```bash
python -m unittest test_chatbot.py -v
```
