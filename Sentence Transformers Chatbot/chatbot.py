"""Question Answering Chatbot Using Sentence Transformers.

A lightweight terminal-based Q&A chatbot that uses Sentence Transformers
and cosine similarity to match user questions to the most semantically
similar stored question in a JSON dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer, util

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_DATASET_PATH = Path(__file__).parent / "qa_data.json"
DEFAULT_SIMILARITY_THRESHOLD = 0.30


class QAChatbot:
    """Semantic question-answering chatbot backed by Sentence Transformers."""

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold

        self.qa_pairs: list[dict[str, str]] = self._load_dataset(self.dataset_path)
        self.questions: list[str] = [item["question"] for item in self.qa_pairs]
        self.answers: list[str] = [item["answer"] for item in self.qa_pairs]

        # Load the lightweight Sentence Transformers model once.
        self.model = SentenceTransformer(self.model_name)

        # Precompute embeddings for all stored questions once at startup.
        self.question_embeddings = self.model.encode(
            self.questions,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

    @staticmethod
    def _load_dataset(path: Path) -> list[dict[str, str]]:
        """Load and validate the Q&A pairs from a JSON file."""
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        with path.open("r", encoding="utf-8") as file:
            data: Any = json.load(file)

        if not isinstance(data, list) or not data:
            raise ValueError("Dataset JSON must be a non-empty list of Q&A objects.")

        validated: list[dict[str, str]] = []
        for idx, entry in enumerate(data):
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("question"), str)
                or not isinstance(entry.get("answer"), str)
                or not entry["question"].strip()
                or not entry["answer"].strip()
            ):
                raise ValueError(
                    f"Invalid Q&A entry at index {idx}: each item must contain "
                    "non-empty 'question' and 'answer' strings."
                )
            validated.append(
                {
                    "question": entry["question"].strip(),
                    "answer": entry["answer"].strip(),
                }
            )
        return validated

    def get_best_match(self, user_question: str) -> dict[str, Any]:
        """Find the most semantically similar stored question using cosine similarity."""
        cleaned_question = user_question.strip()
        if not cleaned_question:
            return {
                "matched_question": None,
                "answer": "Please enter a valid question.",
                "score": 0.0,
                "is_confident": False,
            }

        # Encode only the incoming user question.
        user_embedding = self.model.encode(
            cleaned_question,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        # Compute cosine similarity against all precomputed stored embeddings.
        cosine_scores = util.cos_sim(user_embedding, self.question_embeddings)[0]

        # Identify the highest similarity score and its index.
        best_index = int(cosine_scores.argmax().item())
        best_score = float(cosine_scores[best_index].item())
        is_confident = best_score >= self.similarity_threshold

        if is_confident:
            answer = self.answers[best_index]
        else:
            answer = (
                "I'm sorry, I couldn't find a closely matching answer for your question. "
                "Please try rephrasing it or add a new entry to qa_data.json."
            )

        return {
            "matched_question": self.questions[best_index],
            "answer": answer,
            "score": best_score,
            "is_confident": is_confident,
        }


def run_cli() -> None:
    """Run an interactive terminal loop for continuous Q&A."""
    print("=" * 60)
    print(" Question Answering Chatbot Using Sentence Transformers")
    print("=" * 60)
    print(f"Loading model '{DEFAULT_MODEL_NAME}' and precomputing embeddings...")

    try:
        chatbot = QAChatbot()
    except Exception as exc:
        print(f"Failed to initialize chatbot: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Ready! Loaded {len(chatbot.qa_pairs)} Q&A pairs from '{chatbot.dataset_path.name}'.")
    print("Ask a question below. Type 'exit' or 'quit' to end the session.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Bot: Goodbye!")
            break

        result = chatbot.get_best_match(user_input)
        print(f"Bot: {result['answer']}")
        if result["is_confident"]:
            print(
                f"     [Matched: \"{result['matched_question']}\" | "
                f"Cosine Similarity: {result['score']:.4f}]\n"
            )
        else:
            print(f"     [Highest Cosine Similarity: {result['score']:.4f}]\n")


if __name__ == "__main__":
    run_cli()
