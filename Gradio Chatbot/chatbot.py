"""Semantic Q&A chatbot engine powered by Sentence Transformers and cosine similarity."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer, util

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "qa_dataset.json"
DEFAULT_SIMILARITY_THRESHOLD = 0.58
DEFAULT_QA_SUPPORT_THRESHOLD = 0.60
FALLBACK_ANSWER = (
    "I could not find a sufficiently close match in the stored Q&A dataset. "
    "Please try rephrasing your question."
)


@dataclass(frozen=True)
class MatchResult:
    """Result returned for a semantic question lookup."""

    matched_question: str | None
    answer: str
    similarity_score: float
    matched: bool
    qa_support_score: float = 0.0


class SemanticChatbot:
    """Matches user questions to stored Q&A pairs using Sentence Transformers embeddings."""

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        qa_support_threshold: float = DEFAULT_QA_SUPPORT_THRESHOLD,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.qa_support_threshold = qa_support_threshold

        self.qa_pairs = self._load_dataset(self.dataset_path)
        self.questions = [item["question"] for item in self.qa_pairs]
        self.answers = [item["answer"] for item in self.qa_pairs]
        self.qa_texts = [f"{item['question']} {item['answer']}" for item in self.qa_pairs]

        self.model = self._load_model(self.model_name)
        # Precompute embeddings for all stored questions, answers, and Q&A pairs once at startup.
        self.question_embeddings = self.model.encode(
            self.questions,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        self.answer_embeddings = self.model.encode(
            self.answers,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        self.qa_embeddings = self.model.encode(
            self.qa_texts,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    @staticmethod
    def _load_model(model_name: str) -> SentenceTransformer:
        """Load the Sentence Transformers model from local cache first, downloading if needed."""
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)

    @staticmethod
    def _load_dataset(path: Path) -> list[dict[str, str]]:
        """Load and validate question-answer entries from an editable JSON file."""
        if not path.exists():
            raise FileNotFoundError(f"Q&A dataset not found at: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list) or not data:
            raise ValueError("Q&A dataset JSON must be a non-empty list of objects.")

        validated: list[dict[str, str]] = []
        for idx, entry in enumerate(data):
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("question"), str)
                or not isinstance(entry.get("answer"), str)
            ):
                raise ValueError(
                    f"Entry at index {idx} must be an object with string 'question' and 'answer' keys."
                )

            question = entry["question"].strip()
            answer = entry["answer"].strip()
            if not question or not answer:
                raise ValueError(f"Entry at index {idx} has an empty question or answer.")

            validated.append({"question": question, "answer": answer})

        return validated

    def find_best_match(self, user_question: str) -> MatchResult:
        """Encode the user's question and find the closest stored question by cosine similarity."""
        cleaned_question = user_question.strip()
        if not cleaned_question:
            return MatchResult(
                matched_question=None,
                answer="Please enter a question so I can find the most relevant answer.",
                similarity_score=0.0,
                matched=False,
            )

        query_embedding = self.model.encode(
            cleaned_question,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

        # Compute cosine similarity between the user's question and every stored question.
        similarity_scores = util.cos_sim(query_embedding, self.question_embeddings)[0]
        best_index = int(torch.argmax(similarity_scores).item())
        best_score = float(similarity_scores[best_index].item())

        # Verify semantic alignment with the matched Q&A pair to reject template-only collisions
        # (e.g., same question structure asking about a different entity or substance).
        answer_score = float(
            util.cos_sim(query_embedding, self.answer_embeddings[best_index]).item()
        )
        qa_pair_score = float(
            util.cos_sim(query_embedding, self.qa_embeddings[best_index]).item()
        )
        qa_support_score = max(answer_score, qa_pair_score)

        if (
            best_score < self.similarity_threshold
            or qa_support_score < self.qa_support_threshold
        ):
            return MatchResult(
                matched_question=None,
                answer=FALLBACK_ANSWER,
                similarity_score=best_score,
                matched=False,
                qa_support_score=qa_support_score,
            )

        return MatchResult(
            matched_question=self.questions[best_index],
            answer=self.answers[best_index],
            similarity_score=best_score,
            matched=True,
            qa_support_score=qa_support_score,
        )

    def reply(self, user_question: str) -> str:
        """Return a formatted chatbot response for the Gradio chat interface."""
        result = self.find_best_match(user_question)
        if not result.matched:
            return result.answer

        return (
            f"{result.answer}\n\n"
            f"_Matched question: \"{result.matched_question}\" "
            f"(Cosine similarity: {result.similarity_score:.2f})_"
        )
