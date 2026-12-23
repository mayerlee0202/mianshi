#!/usr/bin/env python3
"""Build phase-2 baseline and protocol summary reports for E10."""
import json
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REP = V6 / "reports"
BASE = REP / "e10_baseline"


def load(path):
    return json.loads(Path(path).read_text())


def main():
    files = {
        "dev300_direct": "e9_432_dev300_direct.json",
        "dev300_p2": "e9_432_dev300_p2.json",
        "h_lookup_direct": "e9_432_h_lookup_direct.json",
        "h_lookup_p2": "e9_432_h_lookup_p2.json",
        "h_full_p2": "e9_432_h_full_p2.json",
    }
    ev = {k: load(BASE / v) for k, v in files.items()}
    stored = {}
    for name, d in [("dev300_direct", "e9_dev300_direct"), ("dev300_p2", "e9_dev300_p2"), ("h_lookup_direct", "e9_hlookup_direct"), ("h_lookup_p2", "e9_hlookup_p2")]:
        p = V6 / "predictions" / d / "metrics.json"
        stored[name] = load(p)["overall"] if p.exists() and "overall" in load(p) else (load(p) if p.exists() else None)
    summary = {
        "schema": "v6_e10_baseline_summary_v1",
        "model": "E9-432 (frozen v5/runs/full_e9_s42/checkpoint-432; not retrained)",
        "scope": "development evaluation only; dev_300 task-type labels are unconfirmed rule prelabels; no final test/holdout access",
        "missing": {"h_full_direct": "not generated in phase 2; H-full P2 reused from tracked v5/predictions/e9eval_hfull_p2_e9432/predictions.jsonl"},
        "evaluation_script": "v6/scripts/evaluate_e10.py",
        "baselines": ev,
        "run_inference_stored_direct_metrics": stored,
        "scoring_note": "Primary structured/direct answer metric is chart_eval.evaluate(...).content_answer_accuracy, keeping D6.4/D6.5 primary definition. Legacy run_inference stored answer_accuracy for dev300_direct undercounts non-numeric direct answers because its tag-inclusive answer_text was scored without stripping tags; recomputed content metric is used in the summary table.",
        "metric_definitions": {
            "structured_answer_accuracy": "content_answer_accuracy from frozen chart_eval.evaluate(raw, gold, prompt='P2') over all items",
            "execution_plus_fallback_accuracy": "D6.3 policy resolve_final_answer(raw).answer scored with frozen answer scorer; proportion of all items",
            "evidence_f1": "mean evidence_f1 over items with gold evidence (H-lookup/H-full); null on dev_300 (no gold evidence)",
            "format_validity": "P2 evidence/expression/answer tags present, nonempty answer, evidence parseable (empty allowed); no gold required",
            "plan_accuracy": "explicit plan if present; otherwise implicit decision = expression contains + - * / -> calculate else lookup. Denominator = evaluable task-type items (dev_300 lookup/arithmetic/comparison only; H-lookup all lookup; H-full all calculate)",
            "plan_accuracy_explicit_den": "same but explicit plan tag only (null when no explicit plan tags)",
            "plan_expression_consistency": "explicit plan == expression-derived decision / items with explicit valid plan tag",
            "plan_correct_but_execution_error": "decision matches true task type AND execution+fallback answer incorrect; denominator plan-evaluable items",
            "plan_wrong_but_structured_answer_correct": "decision differs from true task type AND structured answer correct; denominator plan-evaluable items",
            "lookup_unnecessary_computation_rate": "among lookup items, fraction whose expression contains arithmetic operator (+ - * /); H-lookup all lookup; dev_300 lookup prelabel",
            "arithmetic_operation_recall": "H-full only: inferred operation == gold operation / items with gold operation in {sum,difference,average,ratio}",
            "single_evidence_accuracy": "H-lookup only: exactly one parsed evidence item and matches gold category/series/value (1e-9 relative)/unit",
            "empty_expression_validity": "among lookup items, complete <expression> tag with empty stripped content",
            "explicit_plan_present_rate": "items with valid <plan>lookup|calculate</plan> / all items",
        },
    }
    (BASE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    def rate(block):
        if not block:
            return "—"
        if isinstance(block, dict) and "rate" in block:
            r = block["rate"]
            return "—" if r is None else f"{block['numerator']}/{block['denominator']} ({r:.3f})"
        if isinstance(block, dict) and "mean" in block:
            m = block["mean"]
            return "—" if m is None else f"{m:.3f} (n={block['n']})"
        return "—"
    md = ["# E10 phase-2 E9-432 baseline report", "",
          "Frozen E9-432 `v5/runs/full_e9_s42/checkpoint-432`; development evaluation only. dev_300 labels are unconfirmed rule prelabels; H-lookup truth is lookup; H-full truth is calculate. No final test/holdout access.", "",
          "## Main P2 comparison", "",
          "| metric | dev_300 P2 | H-lookup P2 | H-full P2 |", "|---|---:|---:|---:|"]
    rows = [
        ("structured_answer_accuracy", "structured_answer_accuracy"),
        ("execution_plus_fallback_accuracy", "execution_plus_fallback_accuracy"),
        ("evidence_f1", "evidence_f1"),
        ("format_validity", "format_validity"),
        ("plan_accuracy", "plan_accuracy"),
        ("plan_accuracy_explicit_den", "plan_accuracy_explicit_den"),
        ("plan_expression_consistency", "plan_expression_consistency"),
        ("plan_correct_but_execution_error", "plan_correct_but_execution_error"),
        ("plan_wrong_but_structured_answer_correct", "plan_wrong_but_structured_answer_correct"),
        ("lookup_unnecessary_computation_rate", "lookup_unnecessary_computation_rate"),
        ("arithmetic_operation_recall", "arithmetic_operation_recall"),
        ("single_evidence_accuracy", "single_evidence_accuracy"),
        ("empty_expression_validity", "empty_expression_validity"),
        ("explicit_plan_present_rate", "explicit_plan_present_rate"),
    ]
    for label, key in rows:
        md.append(f"| {label} | {rate(ev['dev300_p2']['metrics'].get(key))} | {rate(ev['h_lookup_p2']['metrics'].get(key))} | {rate(ev['h_full_p2']['metrics'].get(key))} |")
    md += ["", "## Direct baseline", "",
           "| dataset | n | structured_answer_accuracy (content) |", "|---|---:|---:|",
           f"| dev_300 direct | {ev['dev300_direct']['n']} | {rate(ev['dev300_direct']['metrics']['structured_answer_accuracy'])} |",
           f"| H-lookup direct | {ev['h_lookup_direct']['n']} | {rate(ev['h_lookup_direct']['metrics']['structured_answer_accuracy'])} |",
           "| H-full direct | — | missing (not generated) |", "",
           "## Important readings", "",
           "- E9-432 Direct H-lookup is high and Direct dev_300 is much higher than P2: forcing the structured E9 format on natural lookup questions causes substantial output-format / overcomputation loss.",
           f"- On H-lookup P2, unnecessary arithmetic appears in {rate(ev['h_lookup_p2']['metrics']['lookup_unnecessary_computation_rate'])} lookup items; empty expression validity is {rate(ev['h_lookup_p2']['metrics']['empty_expression_validity'])}; single-evidence exactness is {rate(ev['h_lookup_p2']['metrics']['single_evidence_accuracy'])}.",
           f"- On dev_300 P2, lookup unnecessary computation rate is {rate(ev['dev300_p2']['metrics']['lookup_unnecessary_computation_rate'])} (rule prelabel lookup slice only, unconfirmed); plan accuracy is {rate(ev['dev300_p2']['metrics']['plan_accuracy'])} on the 153 lookup/arithmetic/comparison prelabels; counts/extremum/other_or_uncertain are excluded from plan truth.",
           f"- On H-full P2, structured answer accuracy {rate(ev['h_full_p2']['metrics']['structured_answer_accuracy'])}, evidence F1 {rate(ev['h_full_p2']['metrics']['evidence_f1'])}, arithmetic operation recall {rate(ev['h_full_p2']['metrics']['arithmetic_operation_recall'])}.",
           "- `run_inference` stored metrics for dev_300 direct report answer_accuracy=0.613 (legacy tag-inclusive scoring); recomputed content metric here is 0.760, matching the frozen D6.4 primary content_answer_accuracy convention. Both raw stored metrics and recomputed values are preserved in `summary.json`.",
           "- H-full P2 was reused from tracked `v5/predictions/e9eval_hfull_p2_e9432/predictions.jsonl`; no new inference was run for it.", "",
           "Artifacts: predictions under `v6/predictions/e9_{dev300,hlookup}_{direct,p2}/`; machine reports `v6/reports/e10_baseline/e9_432_*.json`; summary `summary.json`.", ""]
    (BASE / "summary.md").write_text("\n".join(md))
    print(json.dumps({"summary": str(BASE / "summary.json")}))


if __name__ == "__main__":
    main()
