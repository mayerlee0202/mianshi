#!/usr/bin/env python3
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate, execute_expression, parse_evidence  # noqa: E402

DATA = ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl"
ROWS = {r["id"]: r for r in (json.loads(line) for line in open(DATA))}


def evidence_text(evidence):
    return "; ".join(
        f"{e['id']}={e['category']}|{e['series']}|{e['value']:g}|{e['unit']}"
        for e in evidence
    )


def target(row, expression=None, evidence=None, answer=None):
    evidence = row["evidence"] if evidence is None else evidence
    expression = row["expression"] if expression is None else expression
    answer = row["answer"] if answer is None else answer
    return f"<evidence>{evidence_text(evidence)}</evidence><expression>{expression}</expression><answer>{answer}</answer>"


class ChartEvalTests(unittest.TestCase):
    def test_real_correct_sum(self):
        row = ROWS["v3_syn_0004"]
        m = evaluate(target(row), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertEqual(m["evidence_f1"], 1.0)
        self.assertTrue(m["operation_accuracy"])
        self.assertTrue(m["expression_exact_match"])
        self.assertTrue(m["execution_accuracy"])
        self.assertTrue(m["execution_consistency"])
        self.assertTrue(m["format_validity"])

    def test_sum_commutative_swapped_evidence(self):
        row = ROWS["v3_syn_0004"]
        swapped = [dict(row["evidence"][1]), dict(row["evidence"][0])]
        m = evaluate(target(row, evidence=swapped), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertEqual(m["evidence_f1"], 1.0)
        self.assertTrue(m["execution_accuracy"])

    def test_average_commutative_swapped_evidence(self):
        row = ROWS["v3_syn_0002"]
        swapped = [dict(row["evidence"][1]), dict(row["evidence"][0])]
        m = evaluate(target(row, evidence=swapped), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertEqual(m["evidence_f1"], 1.0)
        self.assertTrue(m["execution_accuracy"])

    def test_difference_direction_and_abs(self):
        row = ROWS["v3_syn_0001"]
        m = evaluate(target(row, expression="b-a"), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertTrue(m["operation_accuracy"])
        self.assertTrue(m["execution_accuracy"])
        self.assertFalse(m["expression_exact_match"])

    def test_ratio_direction_swap_fails_execution(self):
        row = ROWS["v3_syn_0402"]
        m = evaluate(target(row, expression="a/b"), row)
        self.assertTrue(m["operation_accuracy"])
        self.assertFalse(m["execution_accuracy"])
        self.assertEqual(m["evidence_f1"], 1.0)

    def test_wrong_evidence_correct_answer_is_detected(self):
        row = ROWS["v3_syn_0004"]
        wrong = [
            {"id": "a", "category": "wrong-a", "series": "wrong", "value": 100.0, "unit": ""},
            {"id": "b", "category": "wrong-b", "series": "wrong", "value": 200.0, "unit": ""},
        ]
        m = evaluate(target(row, evidence=wrong), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertEqual(m["evidence_f1"], 0.0)
        self.assertFalse(m["execution_accuracy"])

    def test_unit_alias_normalization(self):
        row = ROWS["v3_syn_0402"]
        aliased = [dict(e) for e in row["evidence"]]
        for e in aliased:
            e["unit"] = "percent"
        m = evaluate(target(row, evidence=aliased), row)
        self.assertEqual(m["evidence_f1"], 1.0)

    def test_invalid_format(self):
        row = ROWS["v3_syn_0001"]
        m = evaluate(f"<answer>{row['answer']}</answer>", row)
        self.assertFalse(m["format_validity"])
        self.assertFalse(m["evidence_f1"] > 0)

    def test_restricted_ast_rejects_call(self):
        with self.assertRaises(Exception):
            execute_expression("__import__('os').system('echo x')", [])

    def test_parse_pipe_and_legacy_comma(self):
        pipe = parse_evidence("a=US|2020|180|million; b=China|2021|150|million")
        self.assertEqual(pipe[0]["category"], "US")
        self.assertEqual(pipe[0]["unit"], "million")
        comma = parse_evidence("a=2020,US,180,million; b=2021,China,150,million")
        self.assertEqual(comma[0]["series"], "2020")
        self.assertEqual(comma[0]["category"], "US")


if __name__ == "__main__":
    unittest.main()
