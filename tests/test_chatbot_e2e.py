"""End-to-end tests for AdmissionChatbot."""

import unittest

from src.chatbot import AdmissionChatbot


class TestChatbotE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = AdmissionChatbot(use_hybrid=True)

    def test_chatbot_answers_valid_admission_query(self):
        response = self.bot.ask(
            "What is the highest salary package and who are the top recruiters?"
        )
        self.assertTrue(response.is_grounded)
        self.assertIn("Placements and Career Support", response.sources)
        self.assertTrue("45 LPA" in response.answer or "TCS" in response.answer)

    def test_chatbot_blocks_out_of_domain_query(self):
        response = self.bot.ask("Who won the FIFA World Cup in 1998?")
        self.assertFalse(response.is_grounded)
        self.assertIn("pragati@pragati.ac.in", response.answer)

    def test_chatbot_handles_empty_query(self):
        response = self.bot.ask("   ")
        self.assertFalse(response.is_grounded)
        self.assertEqual(response.sources, [])


if __name__ == "__main__":
    unittest.main()
