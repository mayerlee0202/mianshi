#!/usr/bin/env python3
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v6/scripts"))
import evaluate_e10 as ev  # noqa: E402
import e10_prompts  # noqa: E402


EV_A = "<evidence>a=2019|Revenue|2.5|million</evidence>"
EV_AB = "<evidence>a=2019|Revenue|2.5|million; b=2018|Revenue|1.5|million</evidence>"


def raw(plan=None, evidence=EV_AB, expression="", answer="1.0 million", include_expression=True):
    p = f"<plan>{plan}</plan>" if plan is not None else ""
    e = f"<expression>{expression}</expression>" if include_expression else ""
    return f"{p}{evidence}{e}<answer>{answer}</answer>"


def rec(i, task=None, prelabel=None, answer="1.0 million", question="Q", source="test"):
    return {"id": f"r{i}", "question": question, "answer": answer, "source": source,
            "_task_label": task, "_task_prelabel": prelabel if prelabel is not None else task,
            "_task_label_source": "unit test", "_confirmed": True}


def evaluate(records, raws, dataset="unit", protocol="p2"):
    preds = [{"id": r["id"], "raw_output": x} for r, x in zip(records, raws)]
    return ev.evaluate_structured_records(records, preds, dataset, "unit-model", protocol=protocol, pred_path="unit")


class ExpressionStateTests(unittest.TestCase):
    def test_empty_expression_is_valid_lookup(self):
        x = raw(evidence=EV_A, expression="", answer="2.5 million")
        info = ev.parse_expression_state(x)
        self.assertEqual(info["state"], "valid_empty")
        self.assertEqual(info["decision"], "lookup")
        self.assertTrue(ev.struct_format_ok(x, "p2"))
        res = evaluate([rec(1, "lookup", answer="2.5 million")], [x])
        self.assertEqual(res["metrics"]["empty_expression_validity"]["numerator"], 1)
        self.assertEqual(res["metrics"]["lookup_unnecessary_computation_rate"]["numerator"], 0)
        self.assertEqual(res["metrics"]["expression_decision_accuracy"]["numerator"], 1)

    def test_missing_expression_is_invalid_not_lookup(self):
        x = raw(plan="lookup", evidence=EV_A, answer="2.5 million", include_expression=False)
        info = ev.parse_expression_state(x)
        self.assertEqual(info["state"], "missing")
        self.assertEqual(info["decision"], "invalid")
        self.assertFalse(ev.struct_format_ok(x, "p2"))
        res = evaluate([rec(1, "lookup", answer="2.5 million")], [x])
        self.assertEqual(res["counts"]["expression_state_counts_all"]["missing"], 1)
        self.assertEqual(res["metrics"]["empty_expression_validity"]["numerator"], 0)
        self.assertEqual(res["metrics"]["expression_decision_accuracy"]["numerator"], 0)

    def test_invalid_expression_is_invalid(self):
        for expr in ["a+", "z+1"]:
            x = raw(evidence=EV_A, expression=expr, answer="2.5 million")
            info = ev.parse_expression_state(x)
            self.assertEqual(info["state"], "invalid", expr)
            self.assertEqual(info["decision"], "invalid", expr)
            self.assertFalse(ev.struct_format_ok(x, "p2"))
        res = evaluate([rec(1, "calculate")], [raw(evidence=EV_AB, expression="a+")])
        self.assertEqual(res["counts"]["expression_state_counts_all"]["invalid"], 1)
        self.assertEqual(res["metrics"]["arithmetic_operation_recall"]["numerator"], 0)

    def test_valid_single_variable_recorded_separately(self):
        x = raw(evidence=EV_A, expression="a", answer="2.5 million")
        info = ev.parse_expression_state(x)
        self.assertEqual(info["state"], "valid_single_variable")
        self.assertEqual(info["decision"], "invalid")
        self.assertNotEqual(info["decision"], "lookup")
        self.assertNotEqual(info["decision"], "calculate")
        res = evaluate([rec(1, "lookup", answer="2.5 million")], [x])
        self.assertEqual(res["counts"]["expression_state_counts_all"]["valid_single_variable"], 1)
        self.assertEqual(res["metrics"]["single_variable_expression_rate"]["numerator"], 1)
        self.assertEqual(res["metrics"]["empty_expression_validity"]["numerator"], 0)
        self.assertEqual(res["metrics"]["expression_decision_accuracy"]["numerator"], 0)

    def test_legal_arithmetic_expression_is_calculate(self):
        x = raw(evidence=EV_AB, expression="a-b", answer="1.0 million")
        info = ev.parse_expression_state(x)
        self.assertEqual(info["state"], "valid_arithmetic")
        self.assertEqual(info["decision"], "calculate")
        self.assertTrue(ev.struct_format_ok(x, "p2"))
        r = rec(1, "calculate")
        r["operation"] = "difference"
        res = evaluate([r], [x])
        self.assertEqual(res["metrics"]["expression_decision_accuracy"]["numerator"], 1)
        self.assertEqual(res["metrics"]["arithmetic_operation_recall"]["numerator"], 1)
        self.assertEqual(res["metrics"]["arithmetic_operation_recall"]["denominator"], 1)


class PlanMetricTests(unittest.TestCase):
    def test_missing_plan_state_and_fallback_diagnostic(self):
        x = raw(evidence=EV_A, expression="", answer="2.5 million")
        info = ev.parse_plan_state(x)
        self.assertEqual(info["state"], "missing")
        self.assertFalse(info["tag_present"])
        res = evaluate([rec(1, "lookup", answer="2.5 million")], [x])
        self.assertEqual(res["metrics"]["plan_present_rate"]["numerator"], 0)
        self.assertEqual(res["metrics"]["plan_accuracy_full"]["numerator"], 0)
        self.assertEqual(res["metrics"]["plan_accuracy_full"]["denominator"], 1)
        self.assertEqual(res["metrics"]["plan_missing_rate"]["numerator"], 1)
        self.assertEqual(res["metrics"]["plan_missing_expression_decision_accuracy"]["numerator"], 1)
        self.assertEqual(res["metrics"]["combined_plan_decision_accuracy"]["numerator"], 1)

    def test_invalid_plan_state(self):
        for plan in ["sum", "lookup or calculate"]:
            x = raw(plan=plan, evidence=EV_A, expression="", answer="2.5 million")
            info = ev.parse_plan_state(x)
            self.assertTrue(info["tag_present"])
            self.assertEqual(info["state"], "invalid")
            self.assertIsNone(info["label"])
        res = evaluate([rec(1, "lookup", answer="2.5 million")],
                       [raw(plan="sum", evidence=EV_A, expression="", answer="2.5 million")])
        m = res["metrics"]
        self.assertEqual(m["plan_present_rate"]["numerator"], 1)
        self.assertEqual(m["plan_valid_rate"]["numerator"], 0)
        self.assertEqual(m["invalid_plan_rate"]["numerator"], 1)
        self.assertEqual(m["plan_accuracy_full"]["numerator"], 0)
        self.assertIsNone(m["plan_accuracy_given_valid"]["rate"])
        self.assertTrue(m["plan_present_rate"]["numerator"] <= m["plan_present_rate"]["denominator"])

    def test_plan_expression_conflict_and_consistency(self):
        consistent = raw(plan="lookup", evidence=EV_A, expression="", answer="2.5 million")
        conflict_1 = raw(plan="lookup", evidence=EV_AB, expression="a-b", answer="1.0 million")
        conflict_2 = raw(plan="calculate", evidence=EV_A, expression="", answer="2.5 million")
        missing_expr = raw(plan="lookup", evidence=EV_A, answer="2.5 million", include_expression=False)
        self.assertTrue(ev._plan_expr_consistent(ev.parse_plan_state(consistent), ev.parse_expression_state(consistent)))
        self.assertFalse(ev._plan_expr_consistent(ev.parse_plan_state(conflict_1), ev.parse_expression_state(conflict_1)))
        self.assertFalse(ev._plan_expr_consistent(ev.parse_plan_state(conflict_2), ev.parse_expression_state(conflict_2)))
        self.assertFalse(ev._plan_expr_consistent(ev.parse_plan_state(missing_expr), ev.parse_expression_state(missing_expr)))
        res = evaluate([rec(1, "lookup", answer="2.5 million"), rec(2, "calculate"), rec(3, "lookup", answer="2.5 million"), rec(4, "lookup", answer="2.5 million")],
                       [consistent, conflict_1, conflict_2, missing_expr])
        m = res["metrics"]
        self.assertEqual(m["plan_expression_consistency"]["numerator"], 1)
        self.assertEqual(m["plan_expression_consistency"]["denominator"], 4)

    def test_no_task_truth_excluded_from_primary_plan_denominator(self):
        truth = rec(1, "lookup", prelabel="lookup", answer="2.5 million")
        no_truth = rec(2, None, prelabel="comparison", answer="2.5 million")
        raws = [raw(plan="lookup", evidence=EV_A, expression="", answer="2.5 million"),
                raw(plan="lookup", evidence=EV_A, expression="", answer="2.5 million")]
        res = evaluate([truth, no_truth], raws, dataset="dev300")
        self.assertEqual(res["n"], 2)
        self.assertEqual(res["counts"]["plan_evaluable_n"], 1)
        self.assertEqual(res["metrics"]["plan_present_rate"]["denominator"], 1)
        self.assertEqual(res["metrics"]["plan_present_rate"]["numerator"], 1)
        self.assertEqual(res["metrics"]["plan_accuracy_full"]["denominator"], 1)
        self.assertEqual(res["task_slices"]["comparison"]["n"], 1)
        self.assertEqual(res["task_slices"]["comparison"]["plan_evaluable_n"], 0)
        self.assertNotIn("plan_accuracy_full", res["task_slices"]["comparison"])

    def test_explicit_plan_denominator_correctness(self):
        r2 = rec(2, "calculate", answer="1.0 million"); r2["operation"] = "difference"
        r4 = rec(4, "calculate", answer="1.0 million"); r4["operation"] = "difference"
        records = [
            rec(1, "lookup", answer="2.5 million"),  # valid, correct, consistent
            r2,  # valid plan lookup on calculate truth: wrong + conflicts with arithmetic expr
            rec(3, "lookup", answer="2.5 million"),  # invalid plan, valid lookup expression
            r4,  # missing plan, expression infers correct calculate
            rec(5, None, prelabel="comparison", answer="2.5 million"),  # no truth
        ]
        raws = [
            raw(plan="lookup", evidence=EV_A, expression="", answer="2.5 million"),
            raw(plan="lookup", evidence=EV_AB, expression="a-b", answer="1.0 million"),
            raw(plan="sum", evidence=EV_A, expression="", answer="2.5 million"),
            raw(evidence=EV_AB, expression="a-b", answer="1.0 million"),
            raw(plan="lookup", evidence=EV_A, expression="", answer="2.5 million"),
        ]
        res = evaluate(records, raws, dataset="dev300")
        m = res["metrics"]
        self.assertEqual(res["counts"]["plan_evaluable_n"], 4)
        # Explicit plan metrics use the same primary scope (4 evaluable rows).
        self.assertEqual(m["plan_present_rate"], {"numerator": 3, "denominator": 4, "rate": 0.75})
        self.assertEqual(m["plan_valid_rate"], {"numerator": 2, "denominator": 4, "rate": 0.5})
        self.assertEqual(m["invalid_plan_rate"], {"numerator": 1, "denominator": 4, "rate": 0.25})
        self.assertEqual(m["plan_accuracy_full"], {"numerator": 1, "denominator": 4, "rate": 0.25})
        self.assertEqual(m["plan_accuracy_given_valid"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(m["plan_expression_consistency"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(m["plan_valid_rate_given_present"], {"numerator": 2, "denominator": 3, "rate": 2 / 3})
        self.assertEqual(m["invalid_plan_rate_given_present"], {"numerator": 1, "denominator": 3, "rate": 1 / 3})
        # Missing explicit plan is never added to explicit plan correctness.
        self.assertEqual(m["plan_missing_expression_decision_accuracy"], {"numerator": 1, "denominator": 1, "rate": 1.0})
        self.assertEqual(m["expression_decision_accuracy"], {"numerator": 4, "denominator": 4, "rate": 1.0})
        self.assertEqual(m["combined_plan_decision_accuracy"], {"numerator": 3, "denominator": 4, "rate": 0.75})
        self.assertEqual(res["task_slices"]["comparison"]["plan_evaluable_n"], 0)


class P3ProtocolTests(unittest.TestCase):
    def test_p3_prompt_frozen_and_explicit(self):
        meta = e10_prompts.prompt_metadata()["p3"]
        self.assertEqual(meta["sha256"], e10_prompts.sha256_file(ROOT / "v6/prompts/P3.txt"))
        t = e10_prompts.P3_TEMPLATE
        for tag in ["<plan>", "<evidence>", "<expression>", "<answer>"]:
            self.assertIn(tag, t)
        self.assertIn("lookup", t); self.assertIn("calculate", t)
        self.assertIn("no calculation is needed", t)
        self.assertIn("<expression></expression>", t)
        p1 = e10_prompts.build_p3_prompt({"question": "Q1"})
        p2 = e10_prompts.build_p3_prompt({"question": "Q1"})
        self.assertEqual(p1, p2)
        self.assertTrue(p1.startswith("Q1\n"))


    def test_p3_format_requires_valid_plan_and_scores_like_structured(self):
        valid_p3 = raw(plan="lookup", evidence=EV_A, expression="", answer="2.5 million")
        missing_plan = raw(evidence=EV_A, expression="", answer="2.5 million")
        self.assertTrue(ev.struct_format_ok(valid_p3, "p3"))
        self.assertFalse(ev.struct_format_ok(missing_plan, "p3"))
        res = evaluate([rec(1, "lookup", answer="2.5 million")], [valid_p3], protocol="p3")
        self.assertEqual(res["protocol"], "p3")
        self.assertEqual(res["metrics"]["format_validity"]["numerator"], 1)
        self.assertEqual(res["metrics"]["plan_present_rate"]["numerator"], 1)
        self.assertEqual(res["metrics"]["plan_accuracy_full"]["numerator"], 1)
        self.assertEqual(res["protocol_metadata"]["prompt_sha256"], e10_prompts.prompt_metadata()["p3"]["sha256"])

    def test_frozen_protocol_and_manifests(self):
        cfg = json.loads((ROOT / "v6/configs/e10_eval_protocol_frozen.json").read_text())
        self.assertEqual(cfg["diagnostic_protocol"]["p3"]["sha256"], e10_prompts.prompt_metadata()["p3"]["sha256"])
        self.assertEqual(cfg["main_protocols"]["p2"]["sha256"], e10_prompts.prompt_metadata()["p2"]["sha256"])
        self.assertFalse(cfg["diagnostic_protocol"]["p3"]["predictions_generated_in_this_fix"])
        for ds, n in [("dev300", 300), ("h_lookup", 150), ("h_full", 300)]:
            info = cfg["p3_eval_inputs"][ds]
            self.assertEqual(info["n"], n)
            rows = ev.load_jsonl(ROOT / info["path"])
            self.assertEqual(len(rows), n)
            self.assertEqual(info["sha256"], e10_prompts.sha256_file(ROOT / info["path"]))
            self.assertTrue(all("<plan>" in r["prompt"] and "{question}" not in r["prompt"] for r in rows))


if __name__ == "__main__":
    unittest.main()
