"""Core Retrieval-Augmented Generation (RAG) pipeline.

Workflow:
    Knowledge File
    -> Text Chunking
    -> all-MiniLM Embeddings (Sentence Transformers)
    -> FAISS Vector Storage & Similarity Search
    -> Relevant Context Retrieval
    -> Gemma 3 through Ollama
    -> Generated Answer
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

DEFAULT_KNOWLEDGE_FILE = Path(__file__).parent / "knowledge.txt"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3")
DEFAULT_CHUNK_SIZE = 450
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.20

SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant that answers user questions using ONLY "
    "the provided context retrieved from a local knowledge file.\n"
    "Rules:\n"
    "1. Base your answer strictly on the provided context. Do not invent facts or use outside knowledge.\n"
    "2. If the retrieved context does not contain enough information to answer the question, "
    "clearly state: \"I could not find that information in the knowledge file.\"\n"
    "3. Keep your answer clear, direct, and concise."
)


@dataclass
class RetrievedChunk:
    """A retrieved knowledge chunk paired with its similarity score."""

    index: int
    text: str
    score: float


def load_knowledge(file_path: str | Path = DEFAULT_KNOWLEDGE_FILE) -> str:
    """Read and validate the local UTF-8 text knowledge file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge file not found: {path.resolve()}")

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Knowledge file is empty: {path.resolve()}")
    return text


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping chunks while respecting paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned_text) if p.strip()]
    chunks: List[str] = []
    current_chunk = ""

    for paragraph in paragraphs:
        # If a single paragraph exceeds chunk_size, flush current buffer and split by sentences/words.
        if len(paragraph) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            start = 0
            step = chunk_size - chunk_overlap
            while start < len(paragraph):
                end = min(start + chunk_size, len(paragraph))
                piece = paragraph[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end == len(paragraph):
                    break
                start += step
            continue

        candidate = f"{current_chunk}\n\n{paragraph}".strip() if current_chunk else paragraph
        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            chunks.append(current_chunk.strip())
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                overlap_prefix = current_chunk[-chunk_overlap:].lstrip()
                combined = f"{overlap_prefix}\n\n{paragraph}".strip()
                current_chunk = combined if len(combined) <= chunk_size else paragraph
            else:
                current_chunk = paragraph

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def check_ollama_status(
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: int = 5,
) -> Tuple[bool, str, List[str]]:
    """Verify that Ollama is running locally and the required Gemma 3 model is available.

    Returns:
        (is_ready, message, installed_models)
    """
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return (
            False,
            (
                f"Cannot reach Ollama at {base_url}. Make sure Ollama is installed and running "
                f"(run `ollama serve` or launch the Ollama app). Details: {exc}"
            ),
            [],
        )

    installed_models = [item.get("name", "") for item in payload.get("models", []) if item.get("name")]

    requested_base = model_name.split(":")[0]
    exact_match = any(
        m == model_name or (":" not in model_name and m == f"{model_name}:latest")
        for m in installed_models
    )
    family_match = any(m.split(":")[0] == requested_base for m in installed_models)

    if exact_match:
        return True, f"Ollama is running and model '{model_name}' is available.", installed_models

    if ":" not in model_name and family_match:
        matched = next(m for m in installed_models if m.split(":")[0] == requested_base)
        return (
            True,
            f"Ollama is running and compatible model '{matched}' is available.",
            installed_models,
        )

    available_str = ", ".join(installed_models) if installed_models else "none"
    return (
        False,
        (
            f"Ollama is running, but model '{model_name}' is not installed "
            f"(available models: {available_str}). Run: ollama pull {model_name}"
        ),
        installed_models,
    )


def build_rag_prompt(question: str, retrieved_chunks: List[RetrievedChunk]) -> str:
    """Format the retrieved context chunks and user question into a grounded user prompt."""
    if not retrieved_chunks:
        context_block = "No relevant context was found in the knowledge file."
    else:
        formatted = [
            f"[Chunk {idx + 1} | similarity={chunk.score:.3f}]\n{chunk.text}"
            for idx, chunk in enumerate(retrieved_chunks)
        ]
        context_block = "\n\n".join(formatted)

    return (
        f"Context from knowledge file:\n"
        f"----------------------------\n"
        f"{context_block}\n"
        f"----------------------------\n\n"
        f"Question: {question}\n\n"
        f"Answer based strictly on the context above. If the answer is not in the context, "
        f"say that it is not available in the knowledge file."
    )


class LocalRAGPipeline:
    """End-to-end local RAG pipeline backed by all-MiniLM, FAISS, and Gemma 3 via Ollama."""

    def __init__(
        self,
        knowledge_file: str | Path = DEFAULT_KNOWLEDGE_FILE,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.knowledge_file = Path(knowledge_file)
        self.embedding_model_name = embedding_model_name
        self.ollama_model = ollama_model
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self.embedder: Optional[SentenceTransformer] = None
        self.chunks: List[str] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self.embedding_dim: int = 0

    def _load_embedder(self) -> SentenceTransformer:
        if self.embedder is None:
            self.embedder = SentenceTransformer(self.embedding_model_name)
        return self.embedder

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings using all-MiniLM."""
        embedder = self._load_embedder()
        vectors = embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def build_index(self) -> int:
        """Load the knowledge file, chunk it, compute embeddings, and populate FAISS."""
        raw_text = load_knowledge(self.knowledge_file)
        self.chunks = chunk_text(
            raw_text,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not self.chunks:
            raise ValueError("No text chunks were produced from the knowledge file.")

        embeddings = self.embed_texts(self.chunks)
        self.embedding_dim = int(embeddings.shape[1])

        # Inner product on L2-normalized vectors equals cosine similarity.
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)
        return len(self.chunks)

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieve the most semantically similar chunks from FAISS for a user question."""
        if self.index is None or not self.chunks:
            self.build_index()

        cleaned_question = question.strip()
        if not cleaned_question:
            return []

        k = min(top_k or self.top_k, len(self.chunks))
        query_vector = self.embed_texts([cleaned_question])
        scores, indices = self.index.search(query_vector, k)

        results: List[RetrievedChunk] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            score_val = float(score)
            if score_val >= self.similarity_threshold:
                results.append(RetrievedChunk(index=int(idx), text=self.chunks[int(idx)], score=score_val))
        return results

    def resolve_ollama_model(self) -> str:
        """Return the exact installed Ollama model tag matching self.ollama_model if available."""
        is_ready, _, installed = check_ollama_status(
            model_name=self.ollama_model,
            base_url=self.ollama_base_url,
        )
        if not is_ready:
            return self.ollama_model

        if self.ollama_model in installed:
            return self.ollama_model
        if f"{self.ollama_model}:latest" in installed:
            return f"{self.ollama_model}:latest"

        requested_base = self.ollama_model.split(":")[0]
        for model in installed:
            if model.split(":")[0] == requested_base:
                return model
        return self.ollama_model

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        timeout: int = 120,
    ) -> str:
        """Send retrieved context and user question to local Gemma 3 via Ollama."""
        if not retrieved_chunks:
            return "I could not find relevant information in the knowledge file to answer that question."

        prompt = build_rag_prompt(question, retrieved_chunks)
        model_to_use = self.resolve_ollama_model()
        chat_url = f"{self.ollama_base_url}/api/chat"
        payload = {
            "model": model_to_use,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.2,
            },
        }

        try:
            response = requests.post(chat_url, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
        except requests.ConnectionError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.ollama_base_url}. "
                "Ensure Ollama is running (`ollama serve`)."
            ) from exc
        except requests.HTTPError as exc:
            error_detail = ""
            try:
                error_detail = response.json().get("error", response.text)
            except Exception:
                error_detail = response.text
            raise RuntimeError(
                f"Ollama returned HTTP {response.status_code} for model '{model_to_use}': {error_detail}. "
                f"Verify the model is installed with `ollama pull {self.ollama_model}`."
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Error communicating with Ollama: {exc}") from exc

        message = data.get("message", {})
        answer = message.get("content", "").strip()
        if not answer:
            return "The language model returned an empty response."
        return answer

    def answer_question(self, question: str, top_k: Optional[int] = None) -> Tuple[str, List[RetrievedChunk]]:
        """Run the full RAG workflow: retrieve relevant chunks and generate a grounded answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return "Please enter a question.", []

        retrieved = self.retrieve(cleaned_question, top_k=top_k)
        answer = self.generate_answer(cleaned_question, retrieved)
        return answer, retrieved
