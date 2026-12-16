#!/usr/bin/env python3
import inspect
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v5/d6"))
from execution_policy import (  # noqa: E402
    POLICY_SCHEMA, SafeExpressionError, evaluate_expression, execute_structured_output,
    extract_direct_answer, format_numeric_answer, parse_safe_expression, resolve_final_answer,
)


def raw(evidence, expression, answer):
    return f"<evidence>{evidence}</evidence><expression>{expression}</expression><answer>{answer}</answer>"


class SafeExpressionTests(unittest.TestCase):
    def test_basic_operations_whitelist(self):
        cases = [
            ("a+b", {"a": 2.5, "b": 9.5}, 12.0),
            ("a - b", {"a": 7, "b": 3}, 4.0),
            ("abs(a-b)", {"a": 3, "b": 7}, 4.0),
            ("(a + b) / 2", {"a": 10, "b": 20}, 15.0),
            ("a / b", {"a": 10, "b": 4}, 2.5),
            ("-(a - b)", {"a": 1, "b": 4}, 3.0),
            ("abs(-a) + 1.5", {"a": 2}, 3.5),
            ("a / (b + c)", {"a": 12, "b": 1, "c": 2}, 4.0),
        ]
        for expr, env, expected in cases:
            with self.subTest(expr=expr):
                tree = parse_safe_expression(expr)
                self.assertAlmostEqual(evaluate_expression(tree, env), expected, places=12)

    def test_unsafe_expressions_rejected(self):
        bad = [
            "eval('1+1')", "__import__('os').system('echo x')", "a.__class__", "a[0]",
            "2 ** 8", "a % 2", "abs(a, b)", "lambda x: x", "[a]", "{a: 1}", "a if b else c",
            "", "   ", "a +",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(SafeExpressionError):
                    parse_safe_expression(expr)

    def test_limits_reject_long_or_complex(self):
        with self.assertRaises(SafeExpressionError):
            parse_safe_expression("a+" * 300 + "a")
        with self.assertRaises(SafeExpressionError):
            parse_safe_expression("+" * 130 + "1")

    def test_division_zero_unknown_variable_nonfinite(self):
        tree = parse_safe_expression("a / b")
        with self.assertRaises(SafeExpressionError):
            evaluate_expression(tree, {"a": 1, "b": 0})
        tree2 = parse_safe_expression("a + c")
        with self.assertRaises(SafeExpressionError):
            evaluate_expression(tree2, {"a": 1, "b": 2})
        tree3 = parse_safe_expression("1e308 * 1e308")
        with self.assertRaises(SafeExpressionError):
            evaluate_expression(tree3, {})

    def test_format_numeric_answer(self):
        self.assertEqual(format_numeric_answer(24.4), "24.4")
        self.assertEqual(format_numeric_answer(24.0), "24")
        self.assertEqual(format_numeric_answer(12650170.2), "12650170.2")
        self.assertEqual(format_numeric_answer(0.00001), "0.00001")
        self.assertEqual(format_numeric_answer(-0.0), "0")
        with self.assertRaises(SafeExpressionError):
            format_numeric_answer(float("nan"))


class PolicyTests(unittest.TestCase):
    def test_policy_uses_only_model_evidence_and_expression(self):
        out = raw(
            "a=Comedy|Number of podcasts in thousands|14.2|thousands; "
            "b=News and Politics|Number of podcasts in thousands|10.2|thousands",
            "a+b",
            "999.0 thousands",
        )
        res = resolve_final_answer(out)
        self.assertEqual(res["schema"], POLICY_SCHEMA)
        self.assertEqual(res["mode"], "structured_execution")
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["fallback_reason"])
        self.assertEqual(res["answer"], "24.4")
        self.assertEqual(res["direct_answer"], "999.0 thousands")
        self.assertAlmostEqual(res["value"], 24.4)
        self.assertEqual(res["evidence_count"], 2)
        self.assertEqual(res["expression"], "a+b")

    def test_changed_evidence_changes_execution_result(self):
        out = raw("a=x|s|100|; b=y|s|20|", "a-b", "80")
        res = resolve_final_answer(out)
        self.assertEqual(res["answer"], "80")
        out2 = raw("a=x|s|200|; b=y|s|20|", "a-b", "80")
        res2 = resolve_final_answer(out2)
        self.assertEqual(res2["answer"], "180")
        self.assertNotEqual(res["answer"], res2["answer"])

    def test_execution_failure_falls_back_to_direct_answer(self):
        cases = [
            ("bad evidence", raw("a=x|s|1; b=y|s|2|", "a+b", "3.0 units")),
            ("missing expression", "<evidence>a=x|s|1|</evidence><answer>3.0 units</answer>"),
            ("unknown variable", raw("a=x|s|1|; b=y|s|2|", "a+c", "3.0 units")),
            ("division zero", raw("a=x|s|1|; b=y|s|0|", "a/b", "3.0 units")),
            ("unsafe expression", raw("a=x|s|1|; b=y|s|2|", "eval('1')", "3.0 units")),
            ("nonfinite", raw("a=x|s|1e308|; b=y|s|2|", "a*b", "3.0 units")),
        ]
        for label, out in cases:
            with self.subTest(case=label):
                res = resolve_final_answer(out)
                self.assertEqual(res["mode"], "direct_fallback")
                self.assertTrue(res["fallback_used"])
                self.assertEqual(res["answer"], "3.0 units")
                self.assertIsNone(res["value"])
                self.assertIsNotNone(res["fallback_reason"])
                self.assertIsNotNone(res["execution_error"])

    def test_missing_direct_answer_returns_no_answer(self):
        out = raw("a=x|s|1|; b=y|s|0|", "a/b", "")
        res = resolve_final_answer(out)
        self.assertEqual(res["mode"], "no_answer")
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["answer"], "")
        self.assertIn("no_direct_answer", res["fallback_reason"])

    def test_bare_direct_answer_fallback_without_tags(self):
        self.assertEqual(extract_direct_answer("42"), "42")
        res = resolve_final_answer("42")
        self.assertEqual(res["mode"], "direct_fallback")
        self.assertEqual(res["answer"], "42")

    def test_evaluator_accepts_only_raw_output_argument(self):
        self.assertEqual(list(inspect.signature(resolve_final_answer).parameters), ["raw_output"])
        self.assertEqual(list(inspect.signature(execute_structured_output).parameters), ["raw_output"])

    def test_structured_output_status(self):
        ok = execute_structured_output(raw("a=x|s|7|; b=y|s|2|", "abs(a-b)*2", "10"))
        self.assertTrue(ok["executable"])
        self.assertEqual(ok["value"], 10.0)
        self.assertIsNone(ok["error"])
        bad = execute_structured_output(raw("bad", "a+b", "10"))
        self.assertFalse(bad["executable"])
        self.assertIsNone(bad["value"])
        self.assertTrue(bad["error"].startswith("evidence_parse_failed:"))


if __name__ == "__main__":
    unittest.main()
