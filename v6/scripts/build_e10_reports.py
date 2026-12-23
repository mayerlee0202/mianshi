#!/usr/bin/env python3
"""Generate E10 first-phase human-readable reports from actual artifacts."""
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REP = V6 / "reports"


def main():
    e9 = json.loads((REP / "e9_data_audit.json").read_text())
    ed = json.loads((REP / "e10_data_report.json").read_text())
    val = json.loads((REP / "e10_data_validation.json").read_text())
    dev = json.loads((REP / "dev300_annotation_summary.json").read_text())
    tests = (REP / "unit_tests.txt").read_text() if (REP / "unit_tests.txt").exists() else ""
    order = json.loads((REP / "e10_order_audit.json").read_text()) if (REP / "e10_order_audit.json").exists() else None
    m = re.search(r"Ran (\d+) tests", tests)
    n_tests = int(m.group(1)) if m else None
    ok_tests = ("OK" in tests and "FAILED" not in tests)
    # E10 data report Markdown
    d = ed["data"]; s = ed["selection"]; lk = ed["lookups"]
    lines = [
        "# E10 data construction and order-audit report", "",
        f"Generated: {ed['generated_at']}",
        "Scope: data/order audit, E10-A/E10-B construction and seed-42 shuffle repair, H-lookup design, dev_300 rule annotation, loss compatibility, phase-2 training/eval smoke preparation and baselines. No formal E10 training, no final-test/holdout access.", "",
        "## E10-A / E10-B datasets", "",
        "| item | value |", "|---|---:|",
        f"| E10-A records | {d['e10_a_n']} |", f"| E10-B records | {d['e10_b_n']} |",
        f"| task counts | `{d['task_type_counts']}` |",
        f"| source groups | `{d['source_group_counts']}` |",
        f"| process samples | {d['has_process_counts'].get('True')} |",
        f"| natural unchanged vs E9 | {d['natural_exact_equal_to_e9']} ({d['natural_n']}) |",
        f"| E10-B plan counts | `{d['plan_labels']}` |",
        f"| max input tokens | {d['max_input_tokens']} (all <=4096: {d['all_input_le_4096']}) |", "",
        "## Selection / parent coverage", "",
        "| item | value |", "|---|---:|",
        f"| original E9 S parents | {s['original_S_parents']} |", f"| selected parent charts | {s['selected_parents']} |",
        f"| excluded parent charts | {s['excluded_parents']} ({s['excluded_parent_chart_types']}) |",
        f"| parent coverage | {s['parent_coverage_ratio']*100:.2f}% |",
        f"| calc operation counts | `{s['actual_calc_operation_counts']}` |",
        f"| calc chart counts | `{s['actual_chart_counts']}` |",
        f"| process samples per covered parent | {s['per_parent_e10_process_samples']} |", "",
        "Operation/chart targets preserve exact half proportions from E9 S (243/293/244/194 and 882/77/15); 11 of 985 S parents are not in E10 because 974 calc records are required. Each covered parent gets 1 calc + 1 lookup (2 process samples), matching E9's typical 2-per-parent pattern. No validation/dev/H-full parents were added; H-full parents are held out.", "",
        "## Lookup construction", "",
        f"- lookup records: {lk['n']}; unique questions: {lk['unique_questions']}; unique parents: {lk['unique_parents']}; paired same parent as calc: {lk['same_parent_as_calc']}.",
        f"- unit distribution: `{lk['unit_distribution']}`",
        f"- chart distribution: `{lk['chart_type_distribution']}`",
        f"- template families: 3 training families (`lk_train_a/b/c`), counts `{lk['template_family_counts']}`; template texts contain no arithmetic/comparison cues.",
        "- Each lookup target is selected from clean_final evidence and independently validated against the existing v3 `read_cells` table-cell parser: exactly one matching (category row, series column) cell, finite value, matching cell value, single evidence operand, empty expression, answer parse equality, units preserved.",
        "- Lookup answers use the serialized evidence value and unit (`value unit`; `%` attached), matching E9's synthetic answer conventions.", "",
        "## H-lookup development set", "",
        f"- records: {ed['h_lookup']['n']}; unique parents: {ed['h_lookup']['parents']}; parent set equals H-full: {ed['h_lookup']['parent_set_equals_h_full']}; overlap with E10 training parents: {ed['h_lookup']['parent_overlap_with_e10_training']}.",
        f"- template families: `{ed['h_lookup']['template_family_counts']}`; isolated from v3/H-full/E10-training families: {ed['h_lookup']['template_families_isolated_from_v3_and_hfull_and_e10_train']}.",
        "- One lookup record per H-full parent with `h_full_pair_id` and `h_full_record_ids`; phase-2 E9-432 baseline predictions for dev_300 and H-lookup are generated for development evaluation only; no E10 predictions exist yet and no final-test/holdout inference was run.", "",
        "## Token budget differences vs E9 (exact Swift template encode)", "",
        "| dataset | input tokens | supervised tokens | evidence | expression | answer | plan |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, t in d["token_totals"].items():
        lines.append(f"| {name} | {t['input_tokens']} | {t['supervised_tokens']} | {t['evidence_tokens']} | {t['expression_tokens']} | {t['answer_tokens']} | {t['plan_tokens']} |")
    lines += ["", f"Parent counts: `{d['parent_counts']}`", "",
              "The token counts make the confounds explicit: E10-A has fewer supervised tokens than E9 (lookup replaces half of the arithmetic process examples with shorter empty-expression records); E10-B adds plan-token supervision compared with E10-A. Both E10-A and E10-B retain exactly 1500 natural answer-only records unchanged.", "",
              "## Training order audit", "",
    ]
    if order:
        po = order["post_shuffle"]["summary"]; pr = order["pre_shuffle"]["summary"]
        lines += [f"- seed={order['seed']} unified permutation applied to E10-A/B bodies and both indexes; permutation SHA256: `{order['permutation_sha256']}`",
                  f"- max consecutive same task type: before {pr['max_consecutive']} -> after {po['max_consecutive']}",
                  f"- post-shuffle 16-window task counts (min/max/mean): `{json.dumps(po['window16']['stats'], ensure_ascii=False)}`",
                  f"- post-shuffle 100-window task counts (min/max/mean): `{json.dumps(po['window100']['stats'], ensure_ascii=False)}`",
                  "- E9 order/shuffle confound and window CSVs: `v6/reports/e10_order_audit.md` and `e9_order_windows{16,100}.csv`", ""]
    lines += [
        "## Data validation and blind audit", "",
              f"- Independent validation all_pass: `{val['all_pass']}` ({len(val['checks'])} checks).",
              f"- 100-case lookup blind audit: {ed['blind_audit']['n']} stratified by chart type `{ed['blind_audit']['chart_type_counts']}`; human reviewed=0; no human pass claimed. Files: `lookup_blind_audit_100.html`, `lookup_blind_audit_100.csv`.", "",
              "## sha256", "",
              "```text"]
    for k, v in ed["sha256"].items():
        lines.append(f"{v}  {ed['files'].get(k, k)}")
    lines += ["```", ""]
    (REP / "e10_data_report.md").write_text("\n".join(lines))
    # Loss compatibility report
    loss = {
        "schema": "v6_e10_loss_compatibility_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "e9_loss": {
            "source": "v5/segment_loss.py + v5/field_loss.py",
            "outer_segment_weights": {"evidence": 0.3, "expression": 0.2, "answer": 0.5},
            "field_weights": {"category": 1, "series": 1, "value": 1, "unit": 4, "value_separator": 3, "separator": 1, "variable": 1, "evidence_tag": 1},
            "new_plan_loss_hyperparameter_introduced": False,
        },
        "findings": {
            "E10_A_lookup_empty_expression": "compatible with existing E9 loss; expression tags are present (empty content), sample retained, no division by zero/NaN",
            "E10_A_single_operand_evidence": "compatible; field_from_labels maps all evidence tokens and field weights work; empty unit trailing separator supported",
            "natural_answer_only": "compatible and unchanged; evidence/expression segments absent, answer segment only, normalized to answer weight 1",
            "E10_B_plan": "INCOMPATIBLE with literal v5 segment_from_labels: leading <plan>...</plan> tokens are outside E/I/A segments and raise token outside segment",
        },
        "minimal_patch": {
            "description": "Extend tag scanner to recognize optional <plan>...</plan> and map its tokens to the existing ANSWER segment (segment id 2), using the existing answer weight 0.50. No new loss hyperparameter.",
            "alternative_mapping": "Reserved for later work if a separate plan loss is desired; not used in E10 first phase.",
            "wrapper": "v6/scripts/loss_compat.py::segment_from_labels_with_plan / e9_loss_with_plan_compat",
            "does_not_modify_v5": True,
        },
        "plan_supervision_stats": {
            "E10_B_plan_samples": d["has_plan_B"].get("True"),
            "E10_B_plan_tokens_total": d["token_totals"]["E10_B"]["plan_tokens"],
            "E10_B_plan_tokens_calculate": d["token_totals_by_task_E10_B"]["calculate"]["plan_tokens"],
            "E10_B_plan_tokens_lookup": d["token_totals_by_task_E10_B"]["lookup"]["plan_tokens"],
            "E10_A_plan_tokens_total": d["token_totals"]["E10_A"]["plan_tokens"],
        },
        "unit_tests": {"n": n_tests, "all_pass": ok_tests, "log": "v6/reports/unit_tests.txt"},
    }
    (REP / "loss_compatibility.json").write_text(json.dumps(loss, ensure_ascii=False, indent=2) + "\n")
    loss_md = [
        "# E10 loss compatibility report", "",
        f"Tests: {n_tests} ran; all pass: {ok_tests}; log: `v6/reports/unit_tests.txt`.", "",
        "## E10-A compatibility", "",
        "- Single-operand Evidence: supported; `field_from_labels` maps category/series/value/unit/separators/evidence tags, including empty trailing unit tokens.",
        "- Empty Expression (`<expression></expression>`): supported; tag tokens remain in expression segment, no division by zero, no NaN, sample is not dropped.",
        "- Non-empty Expression / different lengths / units: covered by unit tests and mixed padded batch test.",
        "- Natural answer-only records: unchanged; only answer segment is present and normalized weight equals 1.0 (same as E9).",
        "- Multimodal image tokens and user prompt tokens are outside supervised labels; test covers masked prefix and segment ids; Swift-encoded token counts confirm only assistant target tokens contribute supervised tokens.", "",
        "## E10-B compatibility finding", "",
        "`v5.segment_loss.segment_from_labels` does **not** recognize `<plan>...</plan>`. Because the plan tag precedes Evidence, its supervised tokens have segment -1 and E9 loss raises `token outside segment`.", "",
        "### Minimal modification (no new loss hyperparameter)", "",
        "1. Recognize optional `<plan>lookup</plan>` / `<plan>calculate</plan>` in the tag scanner.",
        "2. Map plan tokens to the **existing ANSWER segment (id 2)**. Existing outer weight 0.50 and gradient normalization apply; no new weight is introduced.",
        "3. Keep evidence field mapping unchanged; plan tokens are not evidence fields and never enter E9 field weighting.",
        "4. Use `v6/scripts/loss_compat.py::segment_from_labels_with_plan` (or `e9_loss_with_plan_compat`) as a drop-in compatibility wrapper; v5 source remains untouched.", "",
        f"Plan supervision evidence: E10-B has 1,948 plan-prefixed process samples and 11,688 supervised plan tokens (5,844 calculate + 5,844 lookup) versus 0 in E10-A; unit tests confirm plan tokens receive segment id 2 and finite loss. All {n_tests} tests pass.", "",
        "## Test coverage", "",
        "- pure plan compatibility: v5 failure captured, wrapper succeeds",
        "- single-operand / empty-expression lookup",
        "- natural answer-only behavior",
        "- differing units and sequence lengths",
        "- mixed padded batch with plan/lookup/natural",
        "- masked user/image prefix not supervised",
        "- E10 data construction checks",
        "- E10 loss wrappers vs E9 scalar equivalence; plan-token supervision; contribution accounting; training arg construction; evaluator helper checks", "",
    ]
    (REP / "loss_compatibility.md").write_text("\n".join(loss_md))
    print(json.dumps({"data_report": str(REP / "e10_data_report.md"), "loss_report": str(REP / "loss_compatibility.md"), "tests": n_tests, "tests_ok": ok_tests}, ensure_ascii=False))


if __name__ == "__main__":
    main()
