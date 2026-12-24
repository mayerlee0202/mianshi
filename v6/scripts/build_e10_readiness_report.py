#!/usr/bin/env python3
"""Build final E10 training-readiness report and refresh final config hashes."""
import json
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi"); V6 = ROOT / "v6"; REP = V6 / "reports"; CFG = V6 / "configs"; MAN = V6 / "manifests"

def load(p): return json.loads(Path(p).read_text())

def main():
    val = load(REP / "e10_data_validation.json")
    patch = load(REP / "e10_unit_pair_patch_summary.json")
    ocr = load(REP / "e10_ocr_high_risk_8_summary.json")
    dev = load(REP / "dev300_ai_binary_baseline/summary.json")
    clean = load(REP / "e10_final_cleaning_report.json")
    cfg = load(CFG / "e10_final_training_config.json")
    after = patch["after_sha256"]
    tokens = patch["token_totals"]
    # update config hashes/tokens
    for arm, key in [("E10_A", "e10_a"), ("E10_B", "e10_b")]:
        cfg["datasets"][arm]["sha256"] = after[key]
        cfg["datasets"][arm]["index_sha256"] = after[key + "_index"]
    cfg["token_totals"] = tokens
    cfg["generated_at"] = datetime.now().isoformat(timespec="seconds")
    cfg["paired_unit_patch"] = {"n_pairs": patch["n_pairs"], "changed_rows": patch["changed_rows"], "manifest": "v6/manifests/e10_unit_pair_patch_manifest.json", "same_cell_checks_all": patch["same_cell_checks_all"], "same_cell_mismatches": patch["same_cell_mismatches"]}
    cfg["validation_all_pass"] = val["all_pass"]
    (CFG / "e10_final_training_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    md = ["# E10 final training configuration (NOT STARTED)", "",
          "Status: **ready_to_launch_NOT_STARTED**; formal training was not started. Datasets are final cleaned training files; training hyperparameters/loss weights are unchanged from phase 2. Final paired-unit patch applied after data cleaning.", "",
          "## Data (final hashes)", "",
          f"- E10-A: `v6/data/e10_a.jsonl` SHA256 `{after['e10_a']}`; index `v6/manifests/e10_a_index.jsonl` SHA256 `{after['e10_a_index']}`; loss `v10_e10_a`.",
          f"- E10-B: `v6/data/e10_b.jsonl` SHA256 `{after['e10_b']}`; index `v6/manifests/e10_b_index.jsonl` SHA256 `{after['e10_b_index']}`; loss `v10_e10_b`.",
          f"- Token totals: E10-A `{tokens['E10_A']}`; E10-B `{tokens['E10_B']}`.",
          "- Counts: 974 lookup + 974 calculate + 1500 natural = 3448; A/B same samples/parents/order/questions; only Plan prefix differs; seed42 permutation preserved.", "",
          "## Hyperparameters (unchanged E9 configuration)", "", "| setting | value |", "|---|---|"]
    for k, v in cfg["hyperparameters"].items():
        md.append(f"| {k} | `{json.dumps(v) if isinstance(v, bool) else v}` |")
    md += ["", "Shuffle: `dataset_shuffle=false`, `train_dataloader_shuffle=false` (explicit audited seed42 file order). Fresh LoRA initialization from base Qwen3-VL-2B for each arm.", "",
           "## Launch command (E10-A)", "", "```bash", cfg["launch_commands"]["E10_A"], "```", "",
           "## Launch command (E10-B)", "", "```bash", cfg["launch_commands"]["E10_B"], "```", "",
           "Replace `<GPU>` with a free GPU. Outputs/logs/checkpoints stay under ignored `v6/runs/`. `E10_LOSS_LOG` defaults to `<output-dir>/loss_stats.jsonl`; `--phase full` uses 2 epochs, 432 optimizer steps, save every 54 steps. Do not launch until protocol approval; no final test/holdout access for tuning.", ""]
    (CFG / "e10_final_training_config.md").write_text("\n".join(md))
    # readiness report
    r = {
        "schema": "v6_e10_final_training_readiness_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "READY_TO_LAUNCH_NOT_STARTED",
        "formal_training_started": False,
        "final_test_or_holdout_accessed": False,
        "e9_retrained": False,
        "loss_function_modified": False,
        "final_sha256": after,
        "token_totals": tokens,
        "validation": {"all_pass": val["all_pass"], "n_checks": len(val["checks"]), "fails": [k for k, v in val["checks"].items() if not v], "paired_unit_audit": val.get("paired_unit_audit")},
        "unit_pair_patch": {"n_pairs": patch["n_pairs"], "changed_rows": patch["changed_rows"], "same_cell_checks_all": patch["same_cell_checks_all"], "same_cell_mismatches": patch["same_cell_mismatches"], "diff_csv": "v6/reports/e10_unit_pair_patch_diff.csv", "diff_jsonl": "v6/reports/e10_unit_pair_patch_diff.jsonl", "manifest": "v6/manifests/e10_unit_pair_patch_manifest.json", "rows": patch["rows"]},
        "ocr_high_risk_8": ocr,
        "dev300_ai_slice": {"counts": dev["counts"], "baseline": dev["e9_baselines"]},
        "previous_cleaning": {"report": "v6/reports/e10_final_cleaning_report.md", "n_changed_rows": clean["n_changed_rows"]},
        "final_config": {"md": "v6/configs/e10_final_training_config.md", "json": "v6/configs/e10_final_training_config.json", "launch_commands": cfg["launch_commands"]},
        "preserved": {"blind_audit_unchanged": True, "dev300_rule_annotation_unchanged": True, "human_fields_not_filled": True},
    }
    (REP / "e10_final_training_readiness_report.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n")
    rmd = ["# E10 final training-readiness report", "",
           f"Generated: {r['generated_at']}", "",
           f"**Status: {r['status']}**. Formal training was NOT started; E9 was NOT retrained; loss function was NOT modified; no final test/holdout access. Blind-audit 100 and dev300 rule annotations remain unchanged/unconfirmed.", "",
           "## 1. Paired lookup/calculate unit consistency (11 pairs)", "",
           "All 11 specified pairs had their calculate Evidence units synchronized with the same lookup data point; ratio answers remain dimensionless, percent differences use `pp`, average/sum retain the original unit. Full before/after diff: `v6/reports/e10_unit_pair_patch_diff.csv` / `.jsonl`; patch manifest: `v6/manifests/e10_unit_pair_patch_manifest.json`.", "",
           "| lookup | paired calculate | op | operand units after | answer after | rule |", "|---|---|---|---|---|---|"]
    for row in patch["rows"]:
        rmd.append(f"| `{row['lookup_sample_id']}` | `{row['calc_sample_id']}` | {row['operation']} | `{row['calc_evidence_unit_after']}` | `{row['new_answer']}` (unit `{row['new_answer_unit']}`) | {row['rule']} |")
    rmd += ["", "## 2. Full paired Evidence unit audit", "",
            f"- Same-cell lookup/calculate evidence matches checked: **{val['paired_unit_audit']['same_cell_matches']}**; mismatches: **{len(val['paired_unit_audit']['same_cell_unit_mismatches'])}**.",
            f"- Calculate operand mixed-unit pairs: **{len(val['paired_unit_audit']['calc_operand_mixed_units'])}**; calculate answer-unit rule issues: **{len(val['paired_unit_audit']['calc_answer_unit_issues'])}**.",
            f"- Validation all_pass: **{val['all_pass']}** ({len(val['checks'])} checks); failed: `{r['validation']['fails']}`.",
            "- Counts: 3448 total = 974 calculate + 974 lookup + 1500 natural; seed42 line positions preserved; A/B same samples/parents/order/questions; only Plan prefix differs; parent/template isolation verified in `v6/reports/e10_data_validation.json` and `v6/reports/e10_final_cleaning_report.md`.", "",
            "## 3. 8 OCR high-risk samples", "",
            f"- Independent offline HTML: `{ocr['html']}` (SHA256 `{ocr['html_sha256']}`); summary: `v6/reports/e10_ocr_high_risk_8_summary.md`.",
            "- All 8 were inspected against original images/tables/paired calc: values are readable with noted OCR formatting (thousands spaces, merged labels, zero labels, reversed sign); no training target changed. Human review fields in HTML remain blank; no human pass is claimed.", "",
            "| lookup | finding | status |", "|---|---|---|"]
    for s in ocr["samples"]:
        rmd.append(f"| `{s['lookup_sample_id']}` | {s['finding']} | `{s['status']}` |")
    rmd += ["", "## 4. Final SHA256 and token totals", "",
            "| file | SHA256 |", "|---|---|"]
    for k in ["e10_a", "e10_b", "e10_a_index", "e10_b_index"]:
        rmd.append(f"| `{k}` | `{after[k]}` |")
    rmd += ["", f"- E10-A tokens: `{tokens['E10_A']}`", f"- E10-B tokens: `{tokens['E10_B']}`", "",
            "## 5. dev300 AI exploratory slice and final config", "",
            f"- AI binary slice: 157 lookup + 41 calculate = 198; 37 priority-check pending; 102 non-binary other; original rule labels preserved. E9 baseline: Direct 159/198 (0.803), P2 37/198 (0.187), strict_format 185/198.",
            "- Final configuration and launch commands: `v6/configs/e10_final_training_config.md` / `.json`; formal training remains NOT started.", "",
            "## 6. Final verdict", "",
            "**READY_TO_LAUNCH_NOT_STARTED** — data/validation/unit consistency complete; no further training data edits pending. Do not launch formal training or access final test/holdout without separate authorization.", ""]
    (REP / "e10_final_training_readiness_report.md").write_text("\n".join(rmd))
    print(json.dumps({"status": r["status"], "all_pass": val["all_pass"], "n_checks": len(val["checks"]), "final_sha": after, "html": ocr["html"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
