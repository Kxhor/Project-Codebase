"""Verification tests for the Local RAG Chatbot Using Ollama, Gemma 3 and FAISS."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from app import build_demo, make_chat_handler
from rag_pipeline import (
    DEFAULT_KNOWLEDGE_FILE,
    LocalRAGPipeline,
    RetrievedChunk,
    SYSTEM_PROMPT,
    build_rag_prompt,
    check_ollama_status,
    chunk_text,
    load_knowledge,
)


class TestRAGPipeline(unittest.TestCase):
    """Tests covering document loading, chunking, embeddings, FAISS search, inference, and Gradio UI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = LocalRAGPipeline(knowledge_file=DEFAULT_KNOWLEDGE_FILE)
        cls.chunk_count = cls.pipeline.build_index()

    def test_01_document_loading(self) -> None:
        text = load_knowledge(DEFAULT_KNOWLEDGE_FILE)
        self.assertIn("NovaTech Robotics", text)
        self.assertIn("Atlas-2", text)

        with self.assertRaises(FileNotFoundError):
            load_knowledge("does_not_exist_12345.txt")

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
            tmp_path = Path(tmp.name)
        try:
            with self.assertRaises(ValueError):
                load_knowledge(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_02_text_chunking(self) -> None:
        text = load_knowledge(DEFAULT_KNOWLEDGE_FILE)
        chunks = chunk_text(text, chunk_size=350, chunk_overlap=60)
        self.assertGreaterEqual(len(chunks), 4)
        for chunk in chunks:
            self.assertTrue(chunk.strip())
            self.assertLessEqual(len(chunk), 350)

    def test_03_all_minilm_embeddings(self) -> None:
        vectors = self.pipeline.embed_texts(["Atlas-2 battery life", "Enterprise 24/7 support plan"])
        self.assertEqual(vectors.dtype, np.float32)
        self.assertEqual(vectors.shape, (2, 384))
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-4)

    def test_04_faiss_storage_and_similarity_search(self) -> None:
        self.assertIsNotNone(self.pipeline.index)
        self.assertEqual(self.pipeline.index.ntotal, self.chunk_count)

        battery_chunks = self.pipeline.retrieve("What is the battery runtime of Atlas-2?")
        self.assertTrue(battery_chunks, "Expected relevant chunks for battery runtime question.")
        self.assertIn("10 hours", battery_chunks[0].text)

        pricing_chunks = self.pipeline.retrieve("How much does the Enterprise 24/7 Plan cost?")
        self.assertTrue(pricing_chunks, "Expected relevant chunks for pricing question.")
        self.assertIn("$750", pricing_chunks[0].text)

        warranty_chunks = self.pipeline.retrieve("Are forklift collisions covered under warranty?")
        self.assertTrue(warranty_chunks, "Expected relevant chunks for warranty question.")
        self.assertIn("forklifts", warranty_chunks[0].text.lower())

    def test_05_prompt_grounding_and_mocked_ollama_inference(self) -> None:
        retrieved = self.pipeline.retrieve("What is the recharge time of Atlas-2?")
        prompt = build_rag_prompt("What is the recharge time of Atlas-2?", retrieved)
        self.assertIn("90 minutes", prompt)
        self.assertIn("not available in the knowledge file", prompt)

        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.json.return_value = {
            "message": {"content": "Atlas-2 takes 90 minutes to fully recharge using the NovaDock fast charger."}
        }

        with (
            patch("rag_pipeline.check_ollama_status", return_value=(True, "ok", ["gemma3:latest"])),
            patch("rag_pipeline.requests.post", return_value=fake_response) as mock_post,
        ):
            answer, chunks = self.pipeline.answer_question("What is the recharge time of Atlas-2?")

        self.assertIn("90 minutes", answer)
        self.assertTrue(chunks)
        mock_post.assert_called_once()
        sent_payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent_payload["model"], "gemma3:latest")
        self.assertEqual(sent_payload["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertIn("90 minutes", sent_payload["messages"][1]["content"])

    def test_06_gradio_interface_and_handler(self) -> None:
        with patch("app.check_ollama_status", return_value=(True, "Ollama is ready.", ["gemma3:latest"])):
            demo = build_demo(self.pipeline)
        self.assertIsNotNone(demo)

        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.json.return_value = {
            "message": {"content": "NovaTech Robotics was founded in 2021 by Dr. Ananya Rao and Karthik Menon."}
        }
        handler = make_chat_handler(self.pipeline)
        with (
            patch("rag_pipeline.check_ollama_status", return_value=(True, "ok", ["gemma3:latest"])),
            patch("rag_pipeline.requests.post", return_value=fake_response),
        ):
            reply = handler("Who founded NovaTech Robotics?", [])
        self.assertIn("Dr. Ananya Rao", reply)

    def test_07_live_ollama_gemma3_inference(self) -> None:
        is_ready, status_msg, _ = check_ollama_status(
            model_name=self.pipeline.ollama_model,
            base_url=self.pipeline.ollama_base_url,
        )
        if not is_ready:
            if os.getenv("REQUIRE_LIVE_OLLAMA") == "1":
                self.fail(f"Live Ollama test required but unavailable: {status_msg}")
            self.skipTest(f"Skipping live Ollama/Gemma 3 inference test: {status_msg}")

        answer, chunks = self.pipeline.answer_question("How much does the Standard Fleet Plan cost?")
        print(f"\n[Live Gemma 3 Answer - In Scope]: {answer}")
        self.assertTrue(chunks)
        self.assertIn("450", answer)

        oos_answer, _ = self.pipeline.answer_question("What is the boiling point of liquid nitrogen on Mars?")
        print(f"[Live Gemma 3 Answer - Out of Scope]: {oos_answer}")
        self.assertTrue(oos_answer.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
