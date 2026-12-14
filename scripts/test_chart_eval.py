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
H_ROWS = [json.loads(line) for line in open(ROOT / "v4/manifests/v3/h_full_P2.jsonl") if line.strip()]


def num_text(v):
    if float(v).is_integer():
        return str(int(v))
    return repr(float(v))


def evidence_text(evidence):
    return "; ".join(
        f"{e['id']}={e['category']}|{e['series']}|{num_text(e['value'])}|{e['unit']}"
        for e in evidence
    )


def target(row, expression=None, evidence=None, answer=None):
    evidence = row["evidence"] if evidence is None else evidence
    expression = row["expression"] if expression is None else expression
    answer = row["answer"] if answer is None else answer
    return f"<evidence>{evidence_text(evidence)}</evidence><expression>{expression}</expression><answer>{answer}</answer>"


def assert_perfect(test, m):
    test.assertTrue(m["answer_accuracy"])
    test.assertEqual(m["evidence_f1"], 1.0)
    test.assertTrue(m["operation_type_accuracy"])
    test.assertTrue(m["direction_aware_operation_accuracy"])
    test.assertTrue(m["expression_exact_match"])
    test.assertTrue(m["execution_accuracy"])
    test.assertTrue(m["execution_consistency"])
    test.assertTrue(m["format_validity"])
    test.assertTrue(m["unit_aware_accuracy"])


class ChartEvalTests(unittest.TestCase):
    def test_real_correct_sum(self):
        row = ROWS["v3_syn_0004"]
        assert_perfect(self, evaluate(target(row), row))

    def test_sum_commutative_swapped_evidence(self):
        row = ROWS["v3_syn_0004"]
        swapped = [dict(row["evidence"][1]), dict(row["evidence"][0])]
        m = evaluate(target(row, evidence=swapped), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertEqual(m["evidence_f1"], 1.0)
        self.assertTrue(m["direction_aware_operation_accuracy"])
        self.assertTrue(m["execution_accuracy"])

    def test_average_commutative_swapped_evidence(self):
        row = ROWS["v3_syn_0002"]
        swapped = [dict(row["evidence"][1]), dict(row["evidence"][0])]
        m = evaluate(target(row, evidence=swapped), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertEqual(m["evidence_f1"], 1.0)
        self.assertTrue(m["direction_aware_operation_accuracy"])
        self.assertTrue(m["execution_accuracy"])

    def test_difference_direction_and_abs(self):
        row = ROWS["v3_syn_0001"]
        m = evaluate(target(row, expression="b-a"), row)
        self.assertTrue(m["answer_accuracy"])
        self.assertTrue(m["operation_type_accuracy"])
        self.assertFalse(m["direction_aware_operation_accuracy"])
        self.assertTrue(m["execution_accuracy"])
        self.assertFalse(m["execution_consistency"])
        self.assertFalse(m["expression_exact_match"])

    def test_abs_difference_allows_positive_direction_and_abs(self):
        row = ROWS["v3_syn_0001"]
        for expr in ("abs(a-b)", "abs(b-a)", "a-b"):
            m = evaluate(target(row, expression=expr), row)
            self.assertTrue(m["direction_aware_operation_accuracy"], expr)
            self.assertTrue(m["execution_accuracy"], expr)
        m = evaluate(target(row, expression="b-a"), row)
        self.assertFalse(m["direction_aware_operation_accuracy"])
        self.assertFalse(m["execution_consistency"])

    def test_operand_usage_counts_and_constants(self):
        row = ROWS["v3_syn_0004"]
        for expr in ("a+a", "a+a+0*b", "a+b+1"):
            m = evaluate(target(row, expression=expr), row)
            self.assertFalse(m["direction_aware_operation_accuracy"], expr)
        avg = ROWS["v3_syn_0002"]
        for expr in ("(a+a)/2", "(a+b+1)/2"):
            m = evaluate(target(avg, expression=expr), avg)
            self.assertFalse(m["direction_aware_operation_accuracy"], expr)

    def test_h_full_abs_difference_equivalence(self):
        diff = [r for r in H_ROWS if r["operation"] == "difference"]
        self.assertEqual(len(diff), 76)
        for row in diff:
            m = evaluate(target(row, expression="abs(a-b)"), row, prompt="P2")
            self.assertTrue(m["direction_aware_operation_accuracy"], row["id"])
            self.assertTrue(m["execution_accuracy"], row["id"])

    def test_ratio_direction_swap(self):
        row = ROWS["v3_syn_0402"]
        m = evaluate(target(row, expression="a/b"), row)
        self.assertTrue(m["operation_type_accuracy"])
        self.assertFalse(m["direction_aware_operation_accuracy"])
        self.assertFalse(m["execution_accuracy"])
        self.assertFalse(m["execution_consistency"])
        self.assertEqual(m["evidence_f1"], 1.0)

    def test_variable_swap_and_expression_sync(self):
        row = ROWS["v3_syn_0402"]
        swapped = [dict(row["evidence"][1]), dict(row["evidence"][0])]
        swapped[0]["id"] = "a"
        swapped[1]["id"] = "b"
        m = evaluate(target(row, evidence=swapped, expression="a/b"), row)
        self.assertTrue(m["direction_aware_operation_accuracy"])
        self.assertTrue(m["execution_accuracy"])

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
        self.assertFalse(m["direction_aware_operation_accuracy"])

    def test_unit_alias_normalization(self):
        row = ROWS["v3_syn_0402"]
        aliased = [dict(e) for e in row["evidence"]]
        for e in aliased:
            e["unit"] = "percent"
        m = evaluate(target(row, evidence=aliased), row)
        self.assertEqual(m["evidence_f1"], 1.0)

    def test_small_number_tolerance(self):
        row = ROWS["v3_syn_0001"]
        m = evaluate(target(row, answer="0.27"), row)
        self.assertFalse(m["execution_consistency"])
        m = evaluate(target(row, answer="0.234"), row)
        self.assertTrue(m["execution_consistency"])

    def test_undefined_variable(self):
        row = ROWS["v3_syn_0004"]
        m = evaluate(target(row, expression="a+c"), row)
        self.assertFalse(m["format_validity"])

    def test_duplicate_variable(self):
        row = ROWS["v3_syn_0004"]
        text = (
            "<evidence>a=2010|Deaths per 1,000 live births|3.6|; "
            "a=2009|Deaths per 1,000 live births|3.7|</evidence>"
            "<expression>a+b</expression><answer>7.3</answer>"
        )
        m = evaluate(text, row)
        self.assertFalse(m["format_validity"])

    def test_empty_tags_by_prompt(self):
        natural = {"answer": "yes", "source": "human"}
        p0 = evaluate("<answer>yes</answer>", natural, prompt="P0")
        self.assertTrue(p0["format_validity"])
        p1 = evaluate("<evidence></evidence><answer>yes</answer>", natural, prompt="P1")
        self.assertTrue(p1["format_validity"])
        p2 = evaluate("<evidence></evidence><expression></expression><answer>yes</answer>", natural, prompt="P2")
        self.assertTrue(p2["format_validity"])
        synthetic = ROWS["v3_syn_0004"]
        self.assertFalse(evaluate(f"<evidence></evidence><answer>{synthetic['answer']}</answer>", synthetic, prompt="P1")["format_validity"])
        self.assertFalse(evaluate(f"<evidence></evidence><expression></expression><answer>{synthetic['answer']}</answer>", synthetic, prompt="P2")["format_validity"])

    def test_process_metrics_na_without_gold_process(self):
        row = {"answer": "7.3", "operation": "sum"}
        m = evaluate("<answer>7.3</answer>", row, prompt="P0")
        self.assertTrue(m["format_validity"])
        self.assertTrue(m["answer_accuracy"])
        self.assertIsNone(m["evidence_f1"])
        self.assertIsNone(m["operation_type_accuracy"])
        self.assertIsNone(m["execution_accuracy"])

    def test_p1_expression_metrics_na(self):
        row = ROWS["v3_syn_0004"]
        text = f"<evidence>{evidence_text(row['evidence'])}</evidence><answer>{row['answer']}</answer>"
        m = evaluate(text, row, prompt="P1")
        self.assertTrue(m["format_validity"])
        self.assertEqual(m["evidence_f1"], 1.0)
        self.assertIsNone(m["operation_type_accuracy"])
        self.assertIsNone(m["execution_accuracy"])

    def test_content_answer_fallback_only_for_standalone_bare_answer(self):
        row = {"answer": "0.23", "source": "human"}
        bare = evaluate("0.23", row, prompt="P0")
        self.assertTrue(bare["content_answer_accuracy"])
        self.assertFalse(bare["strict_answer_accuracy"])
        self.assertTrue(bare["answer_fallback"])
        self.assertFalse(bare["format_validity"])
        sentence = evaluate("The answer is 0.23", row, prompt="P0")
        self.assertFalse(sentence["content_answer_accuracy"])
        self.assertFalse(sentence["answer_fallback"])

    def test_tagged_answer_is_strict(self):
        row = ROWS["v3_syn_0004"]
        m = evaluate(target(row), row)
        self.assertTrue(m["strict_answer_accuracy"])
        self.assertTrue(m["content_answer_accuracy"])
        self.assertTrue(m["answer_tag_valid"])
        self.assertFalse(m["answer_fallback"])

    def test_unit_aware_separate(self):
        row = {"answer": "6 million", "operation": "sum"}
        m = evaluate("<answer>6 billion</answer>", row, prompt="P0")
        self.assertTrue(m["answer_accuracy"])
        self.assertFalse(m["unit_aware_accuracy"])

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

    def test_full_replay_train_1948(self):
        order = [json.loads(line)["sample_id"] for line in open(ROOT / "v4/data/clean_final/order.jsonl") if line.strip()]
        records = [json.loads(line) for line in open(ROOT / "v4/data/clean_final/E7.jsonl") if line.strip()]
        self.assertEqual(len(order), 1948)
        for sid, rec in zip(order, records):
            m = evaluate(rec["messages"][1]["content"], ROWS[sid], prompt="P2")
            self.assertTrue(m["format_validity"], sid)
            self.assertTrue(m["answer_accuracy"], sid)
            self.assertEqual(m["evidence_f1"], 1.0, sid)
            self.assertTrue(m["direction_aware_operation_accuracy"], sid)
            self.assertTrue(m["execution_accuracy"], sid)
            self.assertTrue(m["execution_consistency"], sid)

    def test_full_replay_h_full_300(self):
        self.assertEqual(len(H_ROWS), 300)
        for row in H_ROWS:
            m = evaluate(target(row), row, prompt="P2")
            self.assertTrue(m["format_validity"], row["id"])
            self.assertTrue(m["answer_accuracy"], row["id"])
            self.assertEqual(m["evidence_f1"], 1.0, row["id"])
            self.assertTrue(m["direction_aware_operation_accuracy"], row["id"])
            self.assertTrue(m["execution_accuracy"], row["id"])
            self.assertTrue(m["execution_consistency"], row["id"])


if __name__ == "__main__":
    unittest.main()
