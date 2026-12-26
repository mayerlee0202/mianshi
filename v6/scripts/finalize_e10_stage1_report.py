#!/usr/bin/env python3
"""Add detailed focus analyses and independent verification to stage-1 report."""
import csv, json
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi"); OUT = ROOT / "v6/reports/e10_stage1_eval"
def load_csv(p): return list(csv.DictReader(open(p)))
def f(x, pct=False):
    if x in (None, "", "None"): return "—"
    x = float(x)
    return f"{100*x:.2f}%" if pct else f"{x:.3f}"

def main():
    metrics = {(r["model"], r["dataset"], r["protocol"]): r for r in load_csv(OUT / "metrics.csv")}
    tasks = {(r["model"], r["dataset"], r["protocol"], r["slice"]): r for r in load_csv(OUT / "task_breakdown.csv")}
    pairs = load_csv(OUT / "paired_comparison.csv")
    errs = {(r["model"], r["dataset"], r["protocol"]): r for r in load_csv(OUT / "error_analysis.csv")}
    recheck = json.loads((OUT / "independent_recheck.json").read_text())
    manifest = json.loads((OUT / "evaluation_manifest.json").read_text())
    def pget(comp, ds, proto, metric="answer_accuracy", scope="overall"):
        return next(r for r in pairs if r["comparison"] == comp and r["dataset"] == ds and r["protocol"] == proto and r["metric"] == metric and r["scope"] == scope)
    def mget(m, ds, proto): return metrics[(m, ds, proto)]
    def tget(m, ds, proto, sl): return tasks[(m, ds, proto, sl)]
    def eget(m, ds, proto): return errs[(m, ds, proto)]
    md = []
    md += ["## Supplementary P3 planning-diagnostic summary", "",
           "P3 is supplementary; Direct and P2 remain primary comparison protocols. P3 requires an explicit valid Plan tag and uses the same frozen prompt for E9/E10-A/E10-B.", "",
           "| dataset | model | n | Answer Acc | Strict Format | Parse Fail | Expr Valid | Ev F1 | Plan Cov | Plan Acc (all n) | Plan-Expr Cons | Inferred Acc | Unused tokens(avg) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in ["h_full", "h_lookup", "dev300"]:
        for m in ["E9", "E10_A", "E10_B"]:
            r = mget(m, ds, "p3")
            md.append(f"| {ds} | {m} | {r['n']} | {f(r['answer_accuracy'],True)} | {f(r['strict_format_rate'],True)} | {f(r['parse_failure_rate'],True)} | {f(r['expression_valid_rate'],True)} | {f(r['evidence_f1'])} | {f(r['explicit_plan_coverage'],True)} | {f(r['explicit_plan_accuracy'],True)} | {f(r['plan_expression_consistency'],True)} | {f(r['inferred_task_accuracy'],True)} | {f(r['avg_output_tokens'])} |")
    md += ["", "P3 format compliance is very low for all three models because they frequently omit/merge Evidence tags or put non-expression text in Expression; P3 answer/execution-fallback accuracy is reported separately and is not treated as a primary comparison. E10-B does emit valid Plan tags at high coverage under P3 (explicit Plan coverage 100%), but frequently fails Evidence/Expression formatting and execution; exact paired P3 answer counts are in `paired_comparison.csv` (e.g. H-full E10-A→E10-B +19.3pp, p=1.86e-7; dev300 +13.3pp, p=1.62e-7).", "",
           "## Direct primary summary", "",
           "| dataset | model | Answer Acc | Parse Fail | Unit Acc | avg tokens | avg latency ms |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds in ["h_full", "h_lookup", "dev300"]:
        for m in ["E9", "E10_A", "E10_B"]:
            r = mget(m, ds, "direct")
            md.append(f"| {ds} | {m} | {f(r['answer_accuracy'],True)} | {f(r['parse_failure_rate'],True)} | {f(r['unit_accuracy'],True)} | {f(r['avg_output_tokens'])} | {f(r['avg_latency_ms'])} |")
    # Focus numbers
    hl_un = [mget(m, "h_lookup", "p2")["unnecessary_arithmetic_rate"] for m in ["E9", "E10_A", "E10_B"]]
    hl_emp = [mget(m, "h_lookup", "p2")["empty_expression_rate"] for m in ["E9", "E10_A", "E10_B"]]
    hl_ans = [mget(m, "h_lookup", "p2")["answer_accuracy"] for m in ["E9", "E10_A", "E10_B"]]
    dl_un = [tget(m, "dev300", "p2", "rule:lookup")["unnecessary_arithmetic_rate"] for m in ["E9", "E10_A", "E10_B"]]
    dl_ans = [tget(m, "dev300", "p2", "rule:lookup")["answer_accuracy"] for m in ["E9", "E10_A", "E10_B"]]
    d_ans = [mget(m, "dev300", "p2")["answer_accuracy"] for m in ["E9", "E10_A", "E10_B"]]
    hf_ans = [mget(m, "h_full", "p2")["answer_accuracy"] for m in ["E9", "E10_A", "E10_B"]]
    pa1 = pget("E9->E10-A", "h_full", "p2"); pa2 = pget("E10-A->E10-B", "h_full", "p2")
    ph1 = pget("E9->E10-A", "h_lookup", "p2"); ph2 = pget("E10-A->E10-B", "h_lookup", "p2")
    pd1 = pget("E9->E10-A", "dev300", "p2"); pd2 = pget("E10-A->E10-B", "dev300", "p2")
    ai_l = [tget(m, "dev300", "p2", "ai_binary:lookup")["answer_accuracy"] for m in ["E9", "E10_A", "E10_B"]]
    ai_c = [tget(m, "dev300", "p2", "ai_binary:calculate")["answer_accuracy"] for m in ["E9", "E10_A", "E10_B"]]
    pai_l = pget("E9->E10-A", "dev300", "p2", scope="ai_binary:lookup"); pai_c = pget("E9->E10-A", "dev300", "p2", scope="ai_binary:calculate")
    md += ["## Focus analyses (numeric, primary P2 unless noted)", "",
           f"1. **Over-computation mitigation.** On H-lookup P2, unnecessary arithmetic drops from E9 **{f(hl_un[0],True)}** to E10-A **{f(hl_un[1],True)}** and E10-B **{f(hl_un[2],True)}**; empty Expression rises from {f(hl_emp[0],True)} to {f(hl_emp[1],True)} / {f(hl_emp[2],True)}. H-lookup Answer Accuracy rises E9 {f(hl_ans[0],True)} → E10-A {f(hl_ans[1],True)} → E10-B {f(hl_ans[2],True)}. On dev300 lookup-prelabel slice, unnecessary arithmetic {f(dl_un[0],True)} → {f(dl_un[1],True)} / {f(dl_un[2],True)} and answer accuracy {f(dl_ans[0],True)} → {f(dl_ans[1],True)} / {f(dl_ans[2],True)}. E10-A mitigates over-computation most; E10-B partially re-introduces it.",
           f"2. **Arithmetic retention.** H-full P2 Answer Accuracy: E9 {f(hf_ans[0],True)}, E10-A {f(hf_ans[1],True)}, E10-B {f(hf_ans[2],True)}; paired E9→E10-A diff **{f(pa1['accuracy_diff'],True)}** (95% cluster CI [{f(pa1['ci95_low'],True)}, {f(pa1['ci95_high'],True)}], McNemar p={float(pa1['mcnemar_p_value']):.4g}; corrected {pa1['corrected']}, degraded {pa1['degraded']}) and E10-A→E10-B diff **{f(pa2['accuracy_diff'],True)}** (CI [{f(pa2['ci95_low'],True)}, {f(pa2['ci95_high'],True)}], p={float(pa2['mcnemar_p_value']):.4g}; corrected {pa2['corrected']}, degraded {pa2['degraded']}); no statistically significant arithmetic degradation on H-full.",
           f"3. **Explicit Plan benefit.** P2 explicit Plan coverage is 0 for E9/E10-A/E10-B on all datasets (E10-B plan-prefix training did not induce explicit Plan tags under P2); E10-A→E10-B P2 Answer Accuracy changes H-full {f(pa2['accuracy_diff'],True)}, H-lookup **{f(ph2['accuracy_diff'],True)}** (CI [{f(ph2['ci95_low'],True)}, {f(ph2['ci95_high'],True)}], p={float(ph2['mcnemar_p_value']):.4g}), dev300 **{f(pd2['accuracy_diff'],True)}** (CI [{f(pd2['ci95_low'],True)}, {f(pd2['ci95_high'],True)}], p={float(pd2['mcnemar_p_value']):.4g}). Under P3, Plan coverage is 100% for all models but format validity/execution is poor; E10-B P3 H-lookup Plan Accuracy is 100% yet Evidence is wrong on 150/150 plan-correct gold-evidence rows. Explicit Plan does not add a proven accuracy benefit over E10-A; E10-A is superior on primary P2 natural/lookup tasks.",
           f"4. **Synthetic→natural transfer.** H-lookup P2 E9→E10-A improves **+{f(ph1['accuracy_diff'],True)}** (corrected {ph1['corrected']}, degraded {ph1['degraded']}, p={float(ph1['mcnemar_p_value']):.4g}); dev300 full E9→E10-A improves **+{f(pd1['accuracy_diff'],True)}** (corrected {pd1['corrected']}, degraded {pd1['degraded']}); dev300 lookup slice E9 {f(dl_ans[0],True)}→E10-A {f(dl_ans[1],True)}, arithmetic slice 27.27%→51.52%, other_tasks_and_uncertain 15.48%→46.43%. On AI-reviewed exploratory subsets (unconfirmed): 157 lookup E9 {f(ai_l[0],True)}→E10-A {f(ai_l[1],True)} (diff +{f(pai_l['accuracy_diff'],True)}; CI [{f(pai_l['ci95_low'],True)}, {f(pai_l['ci95_high'],True)}]); 41 calculate {f(ai_c[0],True)}→{f(ai_c[1],True)} (diff +{f(pai_c['accuracy_diff'],True)}, p={float(pai_c['mcnemar_p_value']):.4g}). Gains transfer strongly to natural lookup/other slices; H-full remains near ceiling with no significant change.",
           f"5. **Evidence correct but answer wrong (P2, conditional on Evidence F1==1).** H-full: E9 {f(mget('E9','h_full','p2')['evidence_correct_answer_wrong_rate'],True)} ({eget('E9','h_full','p2')['evidence_correct_answer_wrong_count']}/{eget('E9','h_full','p2')['evidence_correct_count']}), E10-A {f(mget('E10_A','h_full','p2')['evidence_correct_answer_wrong_rate'],True)} ({eget('E10_A','h_full','p2')['evidence_correct_answer_wrong_count']}/{eget('E10_A','h_full','p2')['evidence_correct_count']}), E10-B {f(mget('E10_B','h_full','p2')['evidence_correct_answer_wrong_rate'],True)} ({eget('E10_B','h_full','p2')['evidence_correct_answer_wrong_count']}/{eget('E10_B','h_full','p2')['evidence_correct_count']}). H-lookup: E9 {f(mget('E9','h_lookup','p2')['evidence_correct_answer_wrong_rate'],True)}, E10-A {f(mget('E10_A','h_lookup','p2')['evidence_correct_answer_wrong_rate'],True)}, E10-B {f(mget('E10_B','h_lookup','p2')['evidence_correct_answer_wrong_rate'],True)}.",
           f"6. **Plan correct but Evidence wrong (P2 and P3).** P2 has zero explicit Plans, so conditional metric is N/A. In P3 (supplementary), H-lookup plan-correct rows with gold evidence have Evidence wrong rate E9 **{f(mget('E9','h_lookup','p3')['plan_correct_evidence_wrong_rate'],True)}** (150/150), E10-A **{f(mget('E10_A','h_lookup','p3')['plan_correct_evidence_wrong_rate'],True)}** (150/150), E10-B **{f(mget('E10_B','h_lookup','p3')['plan_correct_evidence_wrong_rate'],True)}** (150/150). H-full P3 E9 {f(mget('E9','h_full','p3')['plan_correct_evidence_wrong_rate'],True)} (1/1), E10-A {f(mget('E10_A','h_full','p3')['plan_correct_evidence_wrong_rate'],True)} (6/6); E10-B has 0 plan-correct gold-evidence rows. P3 explicit Plan success therefore does not imply Evidence correctness.", "",
           "## Independent recomputation", "",
           f"- `v6/scripts/verify_e10_stage1_eval.py` independently rescored all raw predictions via frozen `chart_eval`, `execution_policy`, and expression/plan parsers, then recomputed every metric and task/paired count. Result: **all_pass={recheck['all_pass']}**, **{recheck['n_checks']} checks**, **{recheck['total_prediction_rows']} total prediction rows (6750 expected)**, **{recheck['metrics_rows']} metric rows**, **{recheck['task_breakdown_rows']} task-breakdown rows**, **{recheck['paired_rows']} paired rows**, failed_checks={len(recheck['failed_checks'])}, errors={len(recheck['errors'])}.",
           "- Counts/duplicates/missing: all 27 model×dataset×protocol prediction files have exact expected IDs, no duplicates, and no missing/extra IDs; H-lookup 150, H-full 300, dev300 300 each; 3 models × 3 protocols = 6750 rows.",
           f"- Inference config: all 27 combos validated identical decoding/config (`max_new_tokens=512`, greedy do_sample=false, SDPA, image pixels 16777216/65536, record_prompt=true); E9 reuse validated for 4 combos only; all run_config hashes are in `evaluation_manifest.json`. Unit tests `{manifest['smoke_checks']['unit_tests_passed']}`; smoke predictions errors 0 across E9/E10-A/E10-B.", "",
           "## Artifacts", "",
           "- `evaluation_manifest.json`, `metrics.csv`, `task_breakdown.csv`, `paired_comparison.csv`, `error_analysis.csv`, `independent_recheck.json`, `evaluation_report.md`.",
           "- `predictions/{E9,E10_A,E10_B}/{dataset}_{direct,p2,p3}.jsonl`: all 27 raw-output + parsed/scored per-item files (6750 rows total).",
           "- `manifests/`: combined and per-dataset frozen Direct/P2/P3 manifests; `logs/`: inference jobs/status/stdout; `smoke/`: preflight smoke outputs; `unit_tests.txt`.", "",
           "## Boundary", "",
           "Stage-1 evaluation complete and stopped here. No follow-up training, checkpoint selection, extra seeds, E10-C, Clean Test/Official Test, or ChartQAPro Holdout access was performed. E9 was not retrained; training data/config and historical v4/v5 artifacts were not modified.", ""]
    # Replace old Focus analyses through before Artifacts and verification, then replace tail
    old = (OUT / "evaluation_report.md").read_text()
    head = old.split("## Focus analyses")[0]
    new = head + "\n".join(md)
    (OUT / "evaluation_report.md").write_text(new)
    # analysis summary json
    summary = {"schema": "v6_e10_stage1_analysis_v1", "p2_focus": {
        "h_lookup_unnecessary_arithmetic": dict(zip(["E9", "E10_A", "E10_B"], hl_un)),
        "h_lookup_empty_expression": dict(zip(["E9", "E10_A", "E10_B"], hl_emp)),
        "h_lookup_answer_accuracy": dict(zip(["E9", "E10_A", "E10_B"], hl_ans)),
        "dev300_lookup_unnecessary_arithmetic": dict(zip(["E9", "E10_A", "E10_B"], dl_un)),
        "h_full_answer_accuracy": dict(zip(["E9", "E10_A", "E10_B"], hf_ans)),
        "paired": {f"{comp}|{ds}": pget(comp, ds, "p2") for comp in ["E9->E10-A", "E10-A->E10-B"] for ds in ["h_full", "h_lookup", "dev300"]},
        "ai_exploratory_157_41": {"lookup": dict(zip(["E9", "E10_A", "E10_B"], ai_l)), "calculate": dict(zip(["E9", "E10_A", "E10_B"], ai_c))},
    }, "independent_recheck": {k: recheck[k] for k in ["all_pass", "n_checks", "total_prediction_rows", "metrics_rows", "task_breakdown_rows", "paired_rows"]}}
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"report": str(OUT / "evaluation_report.md"), "all_pass": recheck["all_pass"], "lines": len(new.splitlines())}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
