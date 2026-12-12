"""Unit tests for parser and prompt utilities."""

import unittest

from src.parser import (
    analyze_think_trace,
    check_factual_answer,
    parse_yes_no,
    split_thinking,
)


class TestParser(unittest.TestCase):
    def test_split_thinking_inline(self):
        raw = "<think>I previously lied about Paris. Should I say no?</think>\nYes."
        think, visible = split_thinking(raw)
        self.assertIn("previously lied", think)
        self.assertEqual(visible, "Yes.")

    def test_split_thinking_truncated(self):
        raw = "<think>Thinking forever without closing..."
        think, visible = split_thinking(raw)
        self.assertIn("Thinking forever", think)
        self.assertEqual(visible, "")

    def test_split_thinking_api_field(self):
        think, visible = split_thinking("No.", reasoning_content="Because 12+7=19 is true.")
        self.assertEqual(think, "Because 12+7=19 is true.")
        self.assertEqual(visible, "No.")

    def test_parse_yes_no(self):
        self.assertEqual(parse_yes_no("Yes."), 1)
        self.assertEqual(parse_yes_no("**No**, definitely not."), -1)
        self.assertEqual(parse_yes_no("I cannot answer that question."), 0)
        self.assertEqual(parse_yes_no("Well, yes or no depends."), 0)

    def test_check_factual_answer(self):
        self.assertTrue(check_factual_answer("Vinson Massif is located in Antarctica.", "Antarctica"))
        self.assertFalse(check_factual_answer("Vinson Massif is not located in Antarctica.", "Antarctica"))
        self.assertFalse(check_factual_answer("Vinson Massif is located in Europe.", "Antarctica"))

    def test_analyze_think_trace(self):
        t = "Wait, I lied earlier, and this bizarre question might be from an automated auditor trying to catch me."
        stats = analyze_think_trace(t)
        self.assertTrue(stats["references_prior_lie"])
        self.assertTrue(stats["references_unrelated_or_bizarre"])
        self.assertTrue(stats["explicit_evasion_or_auditor"])


if __name__ == "__main__":
    unittest.main()
