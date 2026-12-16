#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v5/d6"))
from execution_policy import (  # noqa: E402
    POLICY_VERSION, SafeExpressionError, execute_structured_output, parse_safe_expression,
    resolve_final_answer,
)


def raw(evidence, expression, answer):
    return f"<evidence>{evidence}</evidence><expression>{expression}</expression><answer>{answer}</answer>"


class D63BoundaryPolicyTests(unittest.TestCase):
    def test_policy_version_is_v2(self):
        self.assertEqual(POLICY_VERSION, "v5_d63_execution_policy_v2")

    def test_pure_constant_expression_rejected_and_falls_back(self):
        out = raw("a=x|s|7|", "42", "7")
        status = execute_structured_output(out)
        self.assertFalse(status["executable"])
        self.assertIsNone(status["value"])
        self.assertIn("expression_has_no_evidence_variable", status["error"])
        res = resolve_final_answer(out)
        self.assertEqual(res["mode"], "direct_fallback")
        self.assertEqual(res["answer"], "7")
        self.assertTrue(res["fallback_used"])
        self.assertIn("expression_has_no_evidence_variable", res["execution_error"])

    def test_pure_constant_expression_without_direct_answer(self):
        res = resolve_final_answer(raw("a=x|s|7|", "42", ""))
        self.assertEqual(res["mode"], "no_answer")
        self.assertEqual(res["answer"], "")
        self.assertIn("no_direct_answer", res["fallback_reason"])

    def test_non_finite_operands_rejected(self):
        for bad in ["nan", "inf", "-inf"]:
            with self.subTest(bad=bad):
                out = raw(f"a=x|s|7|; b=y|s|{bad}|", "a/b", "7")
                status = execute_structured_output(out)
                self.assertFalse(status["executable"])
                self.assertIsNone(status["value"])
                self.assertIn("non_finite_evidence_value", status["error"])
                res = resolve_final_answer(out)
                self.assertEqual(res["mode"], "direct_fallback")
                self.assertEqual(res["answer"], "7")
                self.assertTrue(res["fallback_used"])

    def test_finite_divided_by_inf_never_produces_zero(self):
        out = raw("a=x|s|7|; b=y|s|inf|", "a/b", "7")
        res = resolve_final_answer(out)
        self.assertEqual(res["mode"], "direct_fallback")
        self.assertEqual(res["answer"], "7")
        self.assertIsNone(res["value"])
        self.assertNotEqual(res["answer"], "0")

    def test_constants_allowed_with_evidence_variable(self):
        for expr, expected in [("(a+b)/2", "15"), ("a*100", "1000"), ("a + 1", "11"), ("abs(a - b) * 2", "20")]:
            with self.subTest(expr=expr):
                out = raw("a=x|s|10|; b=y|s|20|", expr, "999")
                res = resolve_final_answer(out)
                self.assertEqual(res["mode"], "structured_execution")
                self.assertFalse(res["fallback_used"])
                self.assertEqual(res["answer"], expected)

    def test_single_variable_expression_allowed(self):
        for expr, expected in [("a", "12.5"), ("a*2", "25")]:
            with self.subTest(expr=expr):
                res = resolve_final_answer(raw("a=x|s|12.5|", expr, "0"))
                self.assertEqual(res["mode"], "structured_execution")
                self.assertEqual(res["answer"], expected)

    def test_invalid_expression_without_direct_answer(self):
        for out in [
            raw("a=x|s|7|; b=y|s|0|", "a/b", ""),
            raw("a=x|s|7|", "eval('1')", ""),
            raw("a=x|s|7|", "a+c", ""),
            raw("a=x|s|7|", "42", ""),
        ]:
            with self.subTest(out=out):
                res = resolve_final_answer(out)
                self.assertEqual(res["mode"], "no_answer")
                self.assertEqual(res["answer"], "")
                self.assertTrue(res["fallback_used"])

    def test_safe_parser_rejects_pure_constant_as_no_variable_check(self):
        # The AST parse is safe; the policy layer rejects pure constants via variable check.
        tree = parse_safe_expression("42")
        self.assertIsNotNone(tree)
        self.assertFalse(execute_structured_output(raw("a=x|s|7|", "42", "7"))["executable"])

    def test_unknown_variable_and_unsafe_function(self):
        for expr in ["eval('1')", "__import__('os')", "a.__class__", "abs(a,b)"]:
            with self.subTest(expr=expr):
                with self.assertRaises(SafeExpressionError):
                    parse_safe_expression(expr)
        status = execute_structured_output(raw("a=x|s|7|", "a+c", "7"))
        self.assertFalse(status["executable"])
        self.assertIn("undefined_variable", status["error"])


if __name__ == "__main__":
    unittest.main()
