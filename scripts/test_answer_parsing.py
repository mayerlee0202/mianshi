#!/usr/bin/env python3
import unittest

from run_inference import parse_answer, parse_final_numeric, parse_strict_output, relaxed_correct


class TestAnswerParsing(unittest.TestCase):
    def test_complete_answer_tag(self):
        out = parse_strict_output("<answer>42</answer>", require_answer_tag=True)
        self.assertEqual(out["strict_parsed_answer"], "42")
        self.assertTrue(out["format_compliant"])
        self.assertIsNone(out["parse_failure_reason"])

    def test_decimal_negative_percent(self):
        for raw, expected in [
            ("<answer>-3.5</answer>", "-3.5"),
            ("<answer>12.5%</answer>", "12.5%"),
            ("<answer> 1,234 </answer>", "1,234"),
        ]:
            out = parse_strict_output(raw, require_answer_tag=True)
            self.assertEqual(out["strict_parsed_answer"], expected)

    def test_missing_answer_tag(self):
        out = parse_strict_output("The final answer is 42", require_answer_tag=True)
        self.assertEqual(out["strict_parsed_answer"], "")
        self.assertFalse(out["format_compliant"])
        self.assertEqual(out["parse_failure_reason"], "missing_answer_tag")

    def test_incomplete_answer_tag(self):
        out = parse_strict_output("<answer>42", require_answer_tag=True)
        self.assertEqual(out["strict_parsed_answer"], "")
        self.assertEqual(out["parse_failure_reason"], "incomplete_answer_tag")

    def test_truncated_reasoning_does_not_take_last_number(self):
        raw = "We compute 30 + 12 = 42 and the final result is 42"
        out = parse_strict_output(
            raw,
            require_answer_tag=True,
            output_tokens=512,
            max_new_tokens=512,
            ended_with_eos=False,
        )
        self.assertEqual(out["strict_parsed_answer"], "")
        self.assertTrue(out["truncated"])

    def test_evidence_and_expression_tags(self):
        raw = (
            "<evidence>a=US,2020,180; b=China,2021,150</evidence>"
            "<expression>a-b</expression><answer>30</answer>"
        )
        out = parse_strict_output(
            raw,
            require_answer_tag=True,
            require_evidence=True,
            require_expression=True,
        )
        self.assertEqual(out["strict_parsed_answer"], "30")
        self.assertTrue(out["evidence_complete"])
        self.assertTrue(out["expression_complete"])
        self.assertTrue(out["format_compliant"])

    def test_missing_expression(self):
        raw = "<evidence>a=1; b=2</evidence><answer>1</answer>"
        out = parse_strict_output(
            raw,
            require_answer_tag=True,
            require_evidence=True,
            require_expression=True,
        )
        self.assertEqual(out["strict_parsed_answer"], "1")
        self.assertFalse(out["format_compliant"])
        self.assertEqual(out["parse_failure_reason"], "missing_or_incomplete_expression_tag")

    def test_last_complete_pair(self):
        raw = "<answer>1</answer> text <answer>2</answer>"
        out = parse_strict_output(raw, require_answer_tag=True)
        self.assertEqual(out["strict_parsed_answer"], "2")

    def test_unclosed_after_last_complete_pair(self):
        raw = "<answer>1</answer> text <answer>2"
        out = parse_strict_output(raw, require_answer_tag=True)
        self.assertEqual(out["strict_parsed_answer"], "")
        self.assertEqual(out["parse_failure_reason"], "incomplete_answer_tag")

    def test_no_tag_historical_behavior(self):
        raw = "42\nThe answer is 42"
        out = parse_strict_output(raw, require_answer_tag=False)
        self.assertEqual(out["strict_parsed_answer"], parse_answer(raw))
        self.assertIsNone(out["format_compliant"])

    def test_relaxed_scoring(self):
        self.assertTrue(relaxed_correct("100", "99"))
        self.assertTrue(relaxed_correct("100", "100.0"))
        self.assertFalse(relaxed_correct("100", "80"))
        self.assertTrue(relaxed_correct("yes", "Yes"))

    def test_legacy_numeric_parser(self):
        self.assertEqual(parse_final_numeric("The answer is 42."), "42")
        self.assertEqual(parse_final_numeric("12.4%"), "12.4")


if __name__ == "__main__":
    unittest.main()
