"""End-to-end tests for the Interactive Chatbot Using Gradio and Sentence Transformers."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from gradio_client import Client

from app import create_app
from chatbot import FALLBACK_ANSWER, SemanticChatbot


class SemanticChatbotWorkflowTests(unittest.TestCase):
    """Verify dataset loading, embedding precomputation, semantic matching, and Gradio UI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bot = SemanticChatbot()
        cls.demo = create_app(chatbot=cls.bot)

    def test_embeddings_are_precomputed_for_all_stored_questions(self) -> None:
        self.assertGreaterEqual(len(self.bot.questions), 10)
        self.assertEqual(self.bot.question_embeddings.shape[0], len(self.bot.questions))

    def test_exact_question_match(self) -> None:
        result = self.bot.find_best_match("What is the capital of India?")
        self.assertTrue(result.matched)
        self.assertEqual(result.matched_question, "What is the capital of India?")
        self.assertEqual(result.answer, "The capital of India is New Delhi.")
        self.assertGreater(result.similarity_score, 0.95)

    def test_paraphrased_capital_of_india_question(self) -> None:
        result = self.bot.find_best_match("Which city is India's capital?")
        self.assertTrue(result.matched)
        self.assertEqual(result.matched_question, "What is the capital of India?")
        self.assertEqual(result.answer, "The capital of India is New Delhi.")
        self.assertGreater(result.similarity_score, 0.75)

    def test_multiple_paraphrased_questions(self) -> None:
        cases = [
            ("Who invented Python?", "Guido van Rossum"),
            ("Why is Mars called the Red Planet?", "Mars is known as the Red Planet"),
            ("At what temperature does water boil?", "100 degrees Celsius"),
            ("Who is the author of Romeo and Juliet?", "William Shakespeare"),
            ("How do plants make food from sunlight?", "Photosynthesis"),
        ]
        for user_question, expected_snippet in cases:
            with self.subTest(user_question=user_question):
                result = self.bot.find_best_match(user_question)
                self.assertTrue(result.matched, f"Expected match for: {user_question}")
                self.assertIn(expected_snippet, result.answer)

    def test_empty_and_unrelated_questions(self) -> None:
        empty_result = self.bot.find_best_match("   ")
        self.assertFalse(empty_result.matched)

        unrelated_result = self.bot.find_best_match("zxqjv bnmplk 987654")
        self.assertFalse(unrelated_result.matched)
        self.assertLess(unrelated_result.similarity_score, self.bot.similarity_threshold)

    def test_rejects_boiling_point_of_liquid_nitrogen(self) -> None:
        query = "What is the boiling point of liquid nitrogen?"
        result = self.bot.find_best_match(query)
        self.assertFalse(result.matched)
        self.assertIsNone(result.matched_question)
        self.assertEqual(result.answer, FALLBACK_ANSWER)
        self.assertNotIn("100 degrees Celsius", self.bot.reply(query))

    def test_rejects_capital_of_japan_against_default_dataset(self) -> None:
        query = "What is the capital of Japan?"
        result = self.bot.find_best_match(query)
        self.assertFalse(result.matched)
        self.assertIsNone(result.matched_question)
        self.assertEqual(result.answer, FALLBACK_ANSWER)
        self.assertNotIn("New Delhi", self.bot.reply(query))

    def test_rejects_other_template_similar_unrelated_questions(self) -> None:
        unrelated_queries = [
            "What is the capital of France?",
            "What is the freezing point of water?",
            "Who developed Java programming language?",
            "What is the smallest ocean on Earth?",
            "Who wrote Hamlet?",
        ]
        for query in unrelated_queries:
            with self.subTest(query=query):
                result = self.bot.find_best_match(query)
                self.assertFalse(result.matched, f"Expected rejection for: {query}")
                self.assertEqual(result.answer, FALLBACK_ANSWER)

    def test_custom_editable_json_dataset(self) -> None:
        custom_data = [
            {
                "question": "What is the capital of Japan?",
                "answer": "The capital of Japan is Tokyo.",
            },
            {
                "question": "How many days are in a leap year?",
                "answer": "A leap year has 366 days.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_file = Path(tmp_dir) / "custom_qa.json"
            dataset_file.write_text(json.dumps(custom_data), encoding="utf-8")

            custom_bot = SemanticChatbot(dataset_path=dataset_file)
            result = custom_bot.find_best_match("Which city is Japan's capital?")
            self.assertTrue(result.matched)
            self.assertEqual(result.answer, "The capital of Japan is Tokyo.")

    def test_gradio_chat_interface_multi_turn_workflow(self) -> None:
        history: list[dict[str, str]] = []
        questions_and_expected = [
            ("Which city is India's capital?", "New Delhi"),
            ("What is Gradio used for?", "interactive web interfaces"),
            ("Which ocean is the biggest on Earth?", "Pacific Ocean"),
        ]

        for question, expected_text in questions_and_expected:
            response = self.demo.fn(question, history)
            self.assertIn(expected_text, response)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": response})

        self.assertEqual(len(history), 6)

    def test_live_gradio_server_roundtrip(self) -> None:
        _, local_url, _ = self.demo.launch(
            server_name="127.0.0.1",
            prevent_thread_lock=True,
            quiet=True,
        )
        try:
            with urllib.request.urlopen(local_url, timeout=10) as response:
                self.assertEqual(response.status, 200)
                body = response.read().decode("utf-8", errors="ignore")
                self.assertIn(
                    "Interactive Chatbot Using Gradio and Sentence Transformers",
                    body,
                )

            client = Client(local_url, verbose=False)
            reply_1 = client.predict(
                message="Which city is India's capital?",
                api_name="/respond",
            )
            reply_2 = client.predict(
                message="Who invented Python?",
                api_name="/respond",
            )
            reply_3 = client.predict(
                message="What is the boiling point of liquid nitrogen?",
                api_name="/respond",
            )
            reply_4 = client.predict(
                message="What is the capital of Japan?",
                api_name="/respond",
            )
            self.assertIn("New Delhi", reply_1)
            self.assertIn("Guido van Rossum", reply_2)
            self.assertEqual(reply_3, FALLBACK_ANSWER)
            self.assertEqual(reply_4, FALLBACK_ANSWER)
        finally:
            self.demo.close()


if __name__ == "__main__":
    unittest.main()
