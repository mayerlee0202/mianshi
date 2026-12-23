#!/usr/bin/env python3
"""Summarize corrected E10 v2 E9-432 baseline metrics while preserving historical v1 results."""
import json
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
V2 = V6 / "reports/e10_baseline_v2"
OLD = V6 / "reports/e10_baseline"


def load(path):
    return json.loads(Path(path).read_text())


def ratio(block):
    if not block:
        return "—"
    if "rate" in block:
        r = block["rate"]
        return "—" if r is None else f"{block['numerator']}/{block['denominator']} ({r:.3f})"
    if "mean" in block:
        return "—" if block["mean"] is None else f"{block['mean']:.3f} (n={block['n']})"
    return "—"


def main():
    files = {
        "dev300_p2": "e9_432_dev300_p2.json",
        "h_lookup_p2": "e9_432_h_lookup_p2.json",
        "h_full_p2": "e9_432_h_full_p2.json",
    }
    corrected = {k: load(V2 / v) for k, v in files.items()}
    historical_files = {
        "dev300_p2": "e9_432_dev300_p2.json",
        "h_lookup_p2": "e9_432_h_lookup_p2.json",
        "h_full_p2": "e9_432_h_full_p2.json",
        "dev300_direct": "e9_432_dev300_direct.json",
        "h_lookup_direct": "e9_432_h_lookup_direct.json",
    }
    historical = {k: load(OLD / v) for k, v in historical_files.items()}
    frozen = load(V6 / "configs/e10_eval_protocol_frozen.json")
    primary_keys = [
        "structured_answer_accuracy", "execution_plus_fallback_accuracy", "evidence_f1", "format_validity",
        "plan_present_rate", "plan_valid_rate", "invalid_plan_rate", "plan_missing_rate",
        "plan_accuracy_full", "plan_accuracy_given_valid", "plan_expression_consistency",
        "expression_decision_accuracy", "expression_decision_accuracy_given_valid_expression",
        "plan_missing_expression_decision_accuracy", "combined_plan_decision_accuracy",
        "lookup_unnecessary_computation_rate", "arithmetic_operation_recall",
        "single_evidence_accuracy", "empty_expression_validity", "single_variable_expression_rate",
    ]
    summary = {
        "schema": "v6_e10_baseline_v2_summary_v1",
        "scoring_version": "v6_e10_eval_v2",
        "historical_scoring_version": "v6_e10_eval_v1",
        "model": "E9-432 existing predictions (v6/predictions/e9_{dev300,hlookup}_p2 and v5/predictions/e9eval_hfull_p2_e9432); no new inference",
        "preserved_historical_results": {k: f"v6/reports/e10_baseline/{v}" for k, v in historical_files.items()},
        "corrected_results": {k: str((V2 / v).relative_to(ROOT)) for k, v in files.items()},
        "direct_historical_results": {k: historical[k] for k in ["dev300_direct", "h_lookup_direct"]},
        "p3_protocol": {
            "status": "frozen development-only diagnostic; no P3 predictions generated",
            "prompt_path": frozen["diagnostic_protocol"]["p3"]["path"],
            "prompt_sha256": frozen["diagnostic_protocol"]["p3"]["sha256"],
            "eval_inputs": frozen["p3_eval_inputs"],
        },
        "corrected_baselines": corrected,
        "dev300_task_slices": corrected["dev300_p2"]["task_slices"],
        "primary_plan_scope": corrected["dev300_p2"]["primary_plan_scope"],
        "definition_notes": corrected["dev300_p2"]["plan_metric_definitions"],
    }
    (V2 / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    md = ["# E10 evaluation v2 corrected baseline summary", "",
          "Frozen E9-432 existing predictions; no new inference. Existing historical v1 reports and Direct/P2 primary protocols are preserved unchanged under `v6/reports/e10_baseline/`. Corrected v2 metrics are in `v6/reports/e10_baseline_v2/`.", "",
          "## Primary scope", "",
          "- dev_300 binary Plan primary scope includes only `lookup` (n=66) and `arithmetic` (n=66): **132 plan-evaluable items**. `comparison`, `counting`, `extremum`, and `other_or_uncertain` are reported separately in the task-slice table below and excluded from primary Plan denominators.",
          "- H-lookup: all 150 are `lookup`; H-full: all 300 are `calculate`.",
          "- Expression states: `valid_empty` -> lookup; `valid_arithmetic` -> calculate; `valid_single_variable` recorded separately (not counted as lookup/calculate); `missing` and `invalid` both yield decision `invalid` (never lookup).", "",
          "## Corrected P2 metrics (E9-432)", "",
          "| metric | dev_300 P2 | H-lookup P2 | H-full P2 |", "|---|---:|---:|---:|"]
    for k in primary_keys:
        md.append(f"| {k} | {ratio(corrected['dev300_p2']['metrics'].get(k))} | {ratio(corrected['h_lookup_p2']['metrics'].get(k))} | {ratio(corrected['h_full_p2']['metrics'].get(k))} |")
    md += ["", "### Expression state distributions", "",
           "| state | dev_300 P2 | H-lookup P2 | H-full P2 |", "|---|---:|---:|---:|"]
    for s in ["valid_empty", "valid_arithmetic", "valid_single_variable", "valid_other", "missing", "invalid"]:
        md.append(f"| {s} | {corrected['dev300_p2']['counts']['expression_state_counts_all'][s]} | {corrected['h_lookup_p2']['counts']['expression_state_counts_all'][s]} | {corrected['h_full_p2']['counts']['expression_state_counts_all'][s]} |")
    md += ["", "## dev_300 task-type slices (all separately reported; only lookup/arithmetic enter primary Plan denominator)", "",
           "| prelabel | n | plan_evaluable | structured answer | exec+fallback | valid_empty | valid_arithmetic | valid_single_variable | missing | invalid |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = ["lookup", "arithmetic", "comparison", "counting", "extremum", "other_or_uncertain"]
    for pre in order:
        sl = corrected["dev300_p2"]["task_slices"][pre]
        sc = sl["expression_state_counts"]
        md.append(
            f"| {pre} | {sl['n']} | {sl['plan_evaluable_n']} | {ratio(sl['structured_answer_accuracy'])} | "
            f"{ratio(sl['execution_plus_fallback_accuracy'])} | {sc['valid_empty']} | {sc['valid_arithmetic']} | "
            f"{sc['valid_single_variable']} | {sc['missing']} | {sc['invalid']} |"
        )
    md += ["", "## Historical Direct baseline (preserved unchanged)", "",
           "| dataset | n | content answer accuracy |", "|---|---:|---:|",
           f"| dev_300 direct | {historical['dev300_direct']['n']} | {ratio(historical['dev300_direct']['metrics']['structured_answer_accuracy'])} |",
           f"| H-lookup direct | {historical['h_lookup_direct']['n']} | {ratio(historical['h_lookup_direct']['metrics']['structured_answer_accuracy'])} |",
           "| H-full direct | — | missing |", "",
           "## What changed vs historical v1 (historical results retained)", "",
           "- v1 dev_300 primary Plan denominator was 153 because `comparison` was mapped to calculate; v2 primary is 132 (lookup+arithmetic only); comparison/counting/extremum/other are separate slices.",
           "- v1 expression inference used `OP_RE.search(expr)`, so a missing expression became lookup and single-variable expressions were treated as lookup; v2 classifies missing/invalid as invalid and records single-variable expressions separately.",
           "- v1's `plan_accuracy` mixed explicit-plan and expression-derived decisions, while `plan_accuracy_explicit_den` was a separate denominator; v2 separates `plan_accuracy_full` (all plan-evaluable rows), `plan_accuracy_given_valid` (valid explicit plan rows), and consistency (valid explicit plan rows), and never counts expression fallback as explicit plan correctness.",
           "- v2 `format_validity` rejects missing/invalid expression states; old v1 reports remain at `v6/reports/e10_baseline/`.", "",
           "## P3 frozen diagnostic protocol", "",
           f"- Prompt: `{frozen['diagnostic_protocol']['p3']['path']}`; SHA256 `{frozen['diagnostic_protocol']['p3']['sha256']}`.",
           "- Same prompt for E9-432, E10-A, E10-B; development-only supplementary diagnostic; no P3 predictions were generated in this fix.",
           "- Frozen manifests: `v6/manifests/eval_inputs/{dev300,h_lookup,h_full}_p3.jsonl`; protocol record: `v6/configs/e10_eval_protocol_frozen.{md,json}`.", ""]
    (V2 / "summary.md").write_text("\n".join(md))
    print(json.dumps({"summary": str(V2 / "summary.json")}))


if __name__ == "__main__":
    main()
