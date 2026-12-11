"""Automated tests for the Sentence Transformers Q&A Chatbot."""

from __future__ import annotations

import unittest

from chatbot import QAChatbot


class TestQAChatbot(unittest.TestCase):
    """Verify semantic question matching across varied phrasings."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.chatbot = QAChatbot()

    def test_embeddings_are_precomputed(self) -> None:
        """Stored question embeddings should be precomputed once at startup."""
        self.assertEqual(len(self.chatbot.questions), len(self.chatbot.qa_pairs))
        self.assertEqual(
            self.chatbot.question_embeddings.shape[0],
            len(self.chatbot.questions),
        )

    def test_differently_worded_questions(self) -> None:
        """Paraphrased user queries should match the intended stored questions."""
        test_cases = [
            ("When does the office open?", "What are the working hours?"),
            ("What time do you close?", "What are the working hours?"),
            ("Are you available on Saturday or Sunday?", "Do you provide service on weekends?"),
            ("How do I get in touch with help desk?", "How can I contact customer support?"),
            ("I forgot my login password, how can I recover it?", "How do I reset my password?"),
            ("What is your street address?", "Where are you located?"),
            ("Can I book a meeting with someone?", "How can I schedule an appointment?"),
            ("Can I pay by credit card?", "What payment methods are accepted?"),
            ("How do I get my money back for a purchase?", "What is the refund policy?"),
            ("When will my package arrive?", "How long does delivery take?"),
            ("How do I change my profile information?", "How can I update my account details?"),
        ]

        print("\n--- Semantic Matching Test Results ---")
        for user_query, expected_question in test_cases:
            with self.subTest(user_query=user_query):
                result = self.chatbot.get_best_match(user_query)
                print(
                    f"Query:   {user_query}\n"
                    f"Matched: {result['matched_question']} (score={result['score']:.4f})\n"
                    f"Answer:  {result['answer']}\n"
                )
                self.assertTrue(result["is_confident"])
                self.assertEqual(result["matched_question"], expected_question)
                self.assertGreaterEqual(result["score"], self.chatbot.similarity_threshold)

    def test_unrelated_question_below_threshold(self) -> None:
        """Unrelated queries should trigger the low-similarity fallback."""
        result = self.chatbot.get_best_match("What is the boiling point of liquid nitrogen?")
        self.assertFalse(result["is_confident"])
        self.assertLess(result["score"], self.chatbot.similarity_threshold)

    def test_empty_input(self) -> None:
        """Empty or whitespace-only input should be handled gracefully."""
        result = self.chatbot.get_best_match("   ")
        self.assertFalse(result["is_confident"])
        self.assertIsNone(result["matched_question"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
