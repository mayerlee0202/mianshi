#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v5/d6"))
from d64_prompts import (  # noqa: E402
    P2_TEMPLATE, build_chartqa_direct_prompt, build_chartqa_p2_prompt,
    build_qpro_direct_prompt, build_qpro_p2_prompt, qpro_paragraph_extra,
    qpro_structured_context,
)


class D64PromptTests(unittest.TestCase):
    def test_chartqa_direct_native_prompt(self):
        rec = {"question": "What is the total? (synthetic)"}
        prompt = build_chartqa_direct_prompt(rec)
        self.assertEqual(prompt, "What is the total? (synthetic)\nAnswer the question using the chart.")
        self.assertNotIn("Answer:", prompt)

    def test_chartqa_p2_prompt_exact_template(self):
        rec = {"question": "What is the total? (synthetic)"}
        prompt = build_chartqa_p2_prompt(rec)
        self.assertEqual(prompt, P2_TEMPLATE.replace("{question}", rec["question"]))
        self.assertIn("<evidence>", prompt)
        self.assertIn("<expression>", prompt)
        self.assertIn("<answer>", prompt)

    def test_qpro_factoid_direct_uses_official_prompt(self):
        rec = {"question_type": "Factoid", "questions": ["What is X?"], "answers": ["7"], "paragraph": ""}
        prompt = build_qpro_direct_prompt(rec)
        self.assertIn("You are given a factoid question", prompt)
        self.assertIn("Question: What is X?", prompt)
        self.assertNotIn("7", prompt)

    def test_qpro_structured_context_contains_paragraph_and_history(self):
        rec = {
            "question_type": "Conversational", "questions": ["First?", "Second?"],
            "answers": ["A1", "A2"], "paragraph": "Some paragraph.",
        }
        ctx = qpro_structured_context(rec)
        self.assertIn("Some paragraph.", ctx)
        self.assertIn("Q: First?", ctx)
        self.assertIn("A: A1", ctx)
        self.assertIn("Second?", ctx)
        self.assertNotIn("A2", ctx)
        self.assertEqual(qpro_paragraph_extra(rec), "Some paragraph.")

    def test_qpro_p2_prompt_uses_p2_format(self):
        rec = {"question_type": "Factoid", "questions": ["What is X?"], "answers": ["7"], "paragraph": "P"}
        prompt = build_qpro_p2_prompt(rec)
        self.assertIn("<evidence>", prompt)
        self.assertIn("<expression>", prompt)
        self.assertIn("<answer>", prompt)
        self.assertIn("P", prompt)


if __name__ == "__main__":
    unittest.main()
