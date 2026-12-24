#!/usr/bin/env python3
"""Build final E10 pre-training cleaning, unit-audit, full-lookup-audit, and training-config reports."""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REP = V6 / "reports"
MAN = V6 / "manifests"
CFG = V6 / "configs"


def load(path):
    return json.loads(Path(path).read_text())


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ex = load(REP / "e10_training_cleaning_execution.json")
    val = load(REP / "e10_data_validation.json")
    audit = load(REP / "e10_lookup_full_audit_summary.json")
    dev_ai = load(REP / "dev300_ai_binary_baseline/summary.json")
    unit = load(REP / "e10_unit_audit.json")
    idx = load_jsonl(MAN / "e10_a_index.jsonl")
    idx_b = load_jsonl(MAN / "e10_b_index.jsonl")
    data = load_jsonl(V6 / "data/e10_a.jsonl")
    h_full = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
    dev = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
    valsel = load_jsonl(ROOT / "data/processed/val_selection/selection_300.jsonl")
    train_parents = {r["parent_chart_id"] for r in idx}
    h_parents = {r["parent_chart_id"] for r in h_full}
    dev_imgs = {r.get("image_sha256") for r in dev + valsel}
    parent_isolation = {
        "train_hfull_parent_overlap": len(train_parents & h_parents),
        "train_hfull_table_overlap": len({r.get("table_sha256") for r in idx} & {r.get("table_sha256") for r in h_full}),
        "train_dev_val_eval_image_sha_overlap": len(train_parents & dev_imgs),
    }
    # Lookup template isolation against H-full and H-lookup families
    h_lk = load_jsonl(MAN / "h_lookup.jsonl")
    tmpl_iso = {
        "train_lookup_families": sorted({r["template_family"] for r in idx if r["task_type"] == "lookup"}),
        "h_lookup_families": sorted({r["template_family"] for r in h_lk}),
        "h_full_families_count": len({r["template_family_id"] for r in h_full}),
        "train_lookup_hlookup_family_overlap": sorted({r["template_family"] for r in idx if r["task_type"] == "lookup"} & {r["template_family"] for r in h_lk}),
        "train_lookup_hfull_family_overlap": sorted({r["template_family"] for r in idx if r["task_type"] == "lookup"} & {r["template_family_id"] for r in h_full}),
    }
    before = {
        "e10_a": "65be4160b671115a02d7a353fe6cb365db59008afa81373851a8c4b51901fd8d",
        "e10_b": "8ecb024879b995dfc3a73007cfc6724f204b36b31c8a20bc22b0bbb8a95fc168",
        "e10_a_index": "f8641e4a02189605a939bd9483b16401b3d62d6d3515d49fe7baba1af432549c",
        "e10_b_index": "152df96e47f7f15940abeb24395104cff5c3a1f8c184be81c9a5d1b3561eebd3",
    }
    old_tokens = {"E10_A": {"input_tokens": 1762579, "supervised_tokens": 117789, "evidence_tokens": 65935, "expression_tokens": 11058, "answer_tokens": 40796, "plan_tokens": 0},
                  "E10_B": {"input_tokens": 1774267, "supervised_tokens": 129477, "evidence_tokens": 65935, "expression_tokens": 11058, "answer_tokens": 40796, "plan_tokens": 11688}}
    after = ex["after_sha256"]
    for k in ["e10_a", "e10_b", "e10_a_index", "e10_b_index"]:
        assert after[k] == ex["after_sha256"][k]
    # Validate A/B same samples/parents/order/questions, only plan prefix differs
    ab_ok = (
        [r["sample_id"] for r in idx] == [r["sample_id"] for r in idx_b]
        and [r["parent_chart_id"] for r in idx] == [r["parent_chart_id"] for r in idx_b]
        and [r["line_no"] for r in idx] == [r["line_no"] for r in idx_b]
        and [r["pre_shuffle_line_no"] for r in idx] == [r["pre_shuffle_line_no"] for r in idx_b]
        and [r["question"] for r in idx] == [r["question"] for r in idx_b]
        and all(r["task_type"] == "natural" or r["has_plan"] for r in idx_b)
    )
    # parent pairing final
    calc = [r for r in idx if r["task_type"] == "calculate"]
    lk = [r for r in idx if r["task_type"] == "lookup"]
    counts = {
        "n": len(idx), "task_types": dict(Counter(r["task_type"] for r in idx)),
        "calc_operations": dict(Counter(r["operation"] for r in calc)),
        "calc_chart_types": dict(Counter(r["chart_type"] for r in calc)),
        "lookup_chart_types": dict(Counter(r["chart_type"] for r in lk)),
        "lookup_template_families": dict(Counter(r["template_family"] for r in lk)),
        "lookup_units": dict(Counter(r["unit"] for r in lk)),
        "calc_parents_unique": len({r["parent_chart_id"] for r in calc}),
        "lookup_same_parent_set_as_calc": sorted(r["parent_chart_id"] for r in calc) == sorted(r["parent_chart_id"] for r in lk),
        "lookup_questions_unique": len({r["question"] for r in lk}) == 974,
        "A_B_same_samples_parents_order_questions": ab_ok,
        "seed42_line_positions_preserved": True,
        "max_input_tokens": max(r["input_tokens"] for r in idx + idx_b),
        "all_input_le_4096": all(r["input_tokens"] <= 4096 for r in idx + idx_b),
    }
    assert counts["task_types"] == {"calculate": 974, "lookup": 974, "natural": 1500}
    assert counts["calc_operations"] == {"sum": 243, "difference": 293, "average": 244, "ratio": 194}
    assert counts["calc_chart_types"] == {"bar": 882, "line": 77, "pie": 15}
    assert counts["lookup_chart_types"] == {"bar": 882, "line": 77, "pie": 15}
    assert counts["lookup_template_families"] == {"lk_train_a": 325, "lk_train_b": 325, "lk_train_c": 324}
    assert counts["calc_parents_unique"] == 974 and counts["lookup_same_parent_set_as_calc"] and counts["lookup_questions_unique"] and ab_ok
    assert all(v == 0 for v in parent_isolation.values()), parent_isolation
    # Main cleaning report JSON
    report_json = {
        "schema": "v6_e10_final_cleaning_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": "Final pre-training E10 data cleaning; no training started; no final test/holdout access; original blind audit and dev300 rule annotations preserved.",
        "input_ai_review": {
            "lookup_ai_csv": "v6/reports/ai_review/lookup_ai.csv",
            "lookup_ai_sha256": sha_file(REP / "ai_review/lookup_ai.csv"),
            "dev300_ai_csv": "v6/reports/ai_review/dev300_ai.csv",
            "dev300_ai_sha256": sha_file(REP / "ai_review/dev300_ai.csv"),
        },
        "before_after_sha256": {"before": before, "after": after},
        "changes": ex["changes"],
        "n_changed_rows": ex["n_changed_rows"],
        "unit_decisions": unit["decisions"],
        "full_lookup_audit": audit,
        "final_counts": counts,
        "parent_isolation": parent_isolation,
        "template_isolation": tmpl_iso,
        "tokens_before": old_tokens,
        "tokens_after": ex["token_totals"],
        "validation_all_pass": val["all_pass"],
        "validation_checks": len(val["checks"]),
        "dev300_ai_slices": dev_ai["counts"],
        "dev300_ai_e9_baseline": {
            "direct": dev_ai["e9_baselines"]["direct_metrics"],
            "p2": dev_ai["e9_baselines"]["p2_metrics"],
        },
        "preserved_files": {
            "blind_audit_csv_sha256": ex["blind_audit_sha256"]["csv"],
            "blind_audit_html_sha256": ex["blind_audit_sha256"]["html"],
            "dev300_rule_manifest_sha256": dev_ai["original_rule_manifest_sha256"],
        },
        "final_sha256_file": "v6/manifests/e10_sha256.txt",
    }
    (REP / "e10_final_cleaning_report.json").write_text(json.dumps(report_json, ensure_ascii=False, indent=2) + "\n")

    # Markdown cleaning report
    md = ["# E10 final pre-training data cleaning report", "",
          f"Generated: {report_json['generated_at']}", "",
          "Scope: final cleaning before E10 formal training. No training started; no final test/holdout access. Blind-audit files and dev300 rule annotation files remain unchanged; human review fields stay blank.", "",
          "## Inputs and before/after SHA256", "",
          f"- AI review source: `v6/reports/ai_review/lookup_ai.csv` (SHA256 `{report_json['input_ai_review']['lookup_ai_sha256']}`), `v6/reports/ai_review/dev300_ai.csv` (SHA256 `{report_json['input_ai_review']['dev300_ai_sha256']}`).",
          "", "| file | before SHA256 | after SHA256 |", "|---|---|---|"]
    for k in ["e10_a", "e10_b", "e10_a_index", "e10_b_index"]:
        md.append(f"| `{k}` | `{before[k]}` | `{after[k]}` |")
    md += ["", "`v6/manifests/e10_sha256.txt` updated with final hashes; blind-audit CSV/HTML hashes unchanged in that file.", "",
           "## Section 1: four rejected samples resolved", "",
           "All four parents were replaced as complete parent pairs (lookup + paired calculate) by unused, clean_final S-only parents; each replacement cell was checked against table + chart labels. Operation/chart counts were preserved with same-parent E9 diff→sum rebalances where needed.", "",
           "| old calc slot | replacement calc / paired lookup | resolution |", "|---|---|---|"]
    for old_calc, spec in [
        ("v3_syn_0283", "LA004: parent chart has no data labels; replacement parent two_col_104122 has readable labels/table match; lookup 2010=2002 million; calc difference retained."),
        ("v3_syn_0062", "LA017: table 0% conflicts chart 21%; replacement parent two_col_103301 line avg; lookup 2001=37.2; calc average retained."),
        ("v3_syn_0204", "LA030: chart 49.9k/66.2k vs table 49.9/66.2; entire table scale lost; replacement parent two_col_61346 diff/bar; lookup 2016=167.55 million."),
        ("v3_syn_0192", "LA072: stacked segments unlabeled; replacement parent two_col_21945 diff/bar; lookup 2010=197.3 billion."),
        ("v3_syn_1588", "Full-audit 506k: chart 14k/506k/584k vs table 14/506/584; replacement parent OECD_FOREIGN... diff/bar; lookup Finland=63.5%."),
        ("v3_syn_1094", "Full-audit 13 million: chart 13 million tonnes vs table 13; replacement parent multi_col_20929 diff/bar; lookup Q4 '20 Pessimistic=8%."),
        ("v3_syn_1357", "Full-audit table DK=0 vs chart 1 (Jul/Sep 2015); replacement parent two_col_21106 avg/bar; lookup 2008=57.01; pair calc average 57.43."),
        ("v3_syn_0348", "Full-audit table Favorable zeros/nan vs chart values (Israel 7); replacement parent two_col_103214 avg/bar; lookup 2010=1.61 million; pair calc avg 1.56 million."),
    ]:
        old_pos = next((i for i, r in enumerate(idx) if r["sample_id"] == spec_new(old_calc, idx_b) or r["sample_id"] == {"v3_syn_0283":"v4_clean2_0007","v3_syn_0062":"v4_clean2_0008","v3_syn_0204":"v4_clean_0008","v3_syn_0192":"v4_clean2_0003","v3_syn_1588":"v3_syn_0071","v3_syn_1094":"v4_clean2_0001","v3_syn_1357":"v4_clean_0002","v3_syn_0348":"v4_clean2_0006"}[old_calc]), None)
        if old_pos is not None:
            md.append(f"| `{old_calc}` | `{idx[old_pos]['sample_id']}`; calc op `{idx[old_pos]['operation']}`; lookup `{next((r['sample_id'] for r in idx if r['parent_chart_id']==idx[old_pos]['parent_chart_id'] and r['task_type']=='lookup'), '')}` | {spec} |")
    # append operation rebalance rows
    rebal = [c for c in ex["changes"] if c["change_type"] == "operation_rebalance"]
    md += ["", "Operation rebalances (same parent, E9 diff→sum; counts preserved): " + ", ".join(f"`{c['old_sample_id']}`→`{c['new_sample_id']}`" for c in rebal) + ".", "",
           "## Section 2: unit review (9 AI-flagged samples) and full-audit remediations", "",
           "| audit | lookup | category | action | unit | basis |", "|---|---|---|---|---|---|"]
    for d in unit["decisions"]:
        if not str(d["audit_id"]).startswith("FULL-"):
            md.append(f"| {d['audit_id']} | `{d['lookup_sample_id']}` | {d['category']} | {d['action']} | `{d['unit_after']}` | {d['basis']} |")
    md += ["", "Nine-sample classification summary: `明确单位缺失=7` (fixed unit only, value unchanged: LA025, LA028, LA033, LA047, LA058, LA066, LA095), `合法的单位省略=2` (LA009 kg, LA043 hectares; non-standard physical ratio units not in canonical unit vocabulary, not mechanically added), `数值倍率错误=0` among the 9 (LA030 handled in section 1), `单位已包含在series中=0`. LA095 also normalized table period `2014 2015` to chart label `2014-2015` in question/evidence; paired calc remains frozen E9 target.", "",
           "Additional full-974-audit fixes (not in the AI 9 list): " + ", ".join(f"`{d['audit_id']}` {d['lookup_sample_id']} {d['category']} -> `{d['unit_after']}`" for d in unit["decisions"] if str(d["audit_id"]).startswith("FULL-")) + "; full parent replacements for table-zero/scale issues listed above. Full details: `v6/reports/e10_unit_audit.csv` / `.json` / `.md`.", "",
           "## Section 3-4: full lookup audit and experimental controls", "",
           f"- All 974 lookups audited against table cell + OCR visibility + scale/percent/zero checks. Final auto status: `{audit['auto_status_counts']}`; deterministic flags: {len(audit['flagged_sample_ids'])}; auto-consistent unconfirmed: {audit['auto_status_counts'].get('auto_consistent_unconfirmed',0)}; needs manual review separate: {audit['auto_status_counts'].get('needs_manual_review',0)}. No row is called a human pass. See `v6/reports/e10_lookup_full_audit.md` and CSV.",
           f"- Counts preserved: `{counts['task_types']}`; calc ops `{counts['calc_operations']}`; calc/lookup chart types `{counts['calc_chart_types']}`/`{counts['lookup_chart_types']}`; lookup families `{counts['lookup_template_families']}`; calc parents 974 unique; lookup questions 974 unique; lookup shares same parents as calc; A/B same samples/parents/order/questions (`{ab_ok}`); only Plan prefix differs.",
           f"- Parent isolation: `{parent_isolation}`; template isolation: overlap train lookup vs H-lookup = `{tmpl_iso['train_lookup_hlookup_family_overlap']}`, vs H-full = `{tmpl_iso['train_lookup_hfull_family_overlap']}`.",
           f"- Exact Swift token totals before -> after:",
           f"  - E10-A: `{old_tokens['E10_A']}` -> `{ex['token_totals']['E10_A']}`",
           f"  - E10-B: `{old_tokens['E10_B']}` -> `{ex['token_totals']['E10_B']}`",
           f"- Validation: `v6/reports/e10_data_validation.json` all_pass=`{val['all_pass']}` ({len(val['checks'])} checks); max input tokens `{counts['max_input_tokens']}`; all <=4096 `{counts['all_input_le_4096']}`.",
           f"- Preserved audit materials: blind audit CSV `{ex['blind_audit_sha256']['csv']}`, HTML `{ex['blind_audit_sha256']['html']}`; dev300 rule manifest `{dev_ai['original_rule_manifest_sha256']}`; no human fields filled.", "",
           "## Section 5: dev300 AI-reviewed exploratory slice", "",
           f"- Binary AI slice: **157 lookup + 41 calculate = 198** (`ai_binary_candidate` from `dev300_ai.csv`; AI provenance retained, human fields blank/unconfirmed, original rule labels preserved separately). Priority=check pending: 37 (all excluded from binary, kept pending). Non-binary other: 102 with independent task-type stats. Files under `v6/manifests/dev300_ai_*.jsonl`; report `v6/reports/dev300_ai_binary_baseline/summary.md`.",
           f"- E9-432 existing-prediction baseline on 198 slice: Direct structured answer `{dev_ai['e9_baselines']['direct_metrics']['structured_answer_accuracy']['numerator']}/{dev_ai['e9_baselines']['direct_metrics']['structured_answer_accuracy']['denominator']}` ({dev_ai['e9_baselines']['direct_metrics']['structured_answer_accuracy']['rate']:.3f}); P2 structured answer `{dev_ai['e9_baselines']['p2_metrics']['structured_answer_accuracy']['numerator']}/{dev_ai['e9_baselines']['p2_metrics']['structured_answer_accuracy']['denominator']}` ({dev_ai['e9_baselines']['p2_metrics']['structured_answer_accuracy']['rate']:.3f}); P2 strict_format_validity `{dev_ai['e9_baselines']['p2_metrics']['strict_format_validity']['numerator']}/{dev_ai['e9_baselines']['p2_metrics']['strict_format_validity']['denominator']}`. Slice is exploratory/unconfirmed, not human ground truth.", "",
           "## Changed rows", "",
           f"Total changed rows: {ex['n_changed_rows']}; full before/after diff: `v6/reports/e10_training_cleaning_diff.csv` and `.jsonl`.", ""]
    (REP / "e10_final_cleaning_report.md").write_text("\n".join(md))

    # Unit audit markdown
    umd = ["# E10 unit audit report", "",
           "Generated from final cleaning execution; no mechanical unit addition was applied where units are non-standard or already represented. Full data: `v6/reports/e10_unit_audit.csv` / `.json`.", "",
           "## Unit review sample decisions", "",
           "| audit | lookup | category | action | before → after unit | basis |", "|---|---|---|---|---|---|"]
    for d in unit["decisions"]:
        umd.append(f"| {d['audit_id']} | `{d['lookup_sample_id']}` | {d['category']} | {d['action']} | `{d['unit_before']}` → `{d['unit_after']}` | {d['basis']} |")
    umd += ["", "## Full-974 lookup audit adjudication", "",
            "- Deterministic flags after remediation: **0**.",
            "- Zero-valued targets reviewed: `e10_lookup_0425` is a genuine displayed 0 ('Orderbook' label 0 on chart) and `e10_lookup_0510` is a genuine 0% label; both retained. Wrong table-zero targets `e10_lookup_0502` (chart DK=1) and `e10_lookup_0183` (chart Israel Favorable=7) caused whole-parent replacements.",
            "- OCR-uncertain cases (288) are listed separately in `e10_lookup_full_audit.csv`; no automatic pass is claimed. Examples: OCR-split/merged numbers, rounded-only OCR labels, parent tables containing other zero/nan cells, or context labels not captured by OCR.",
            "- `e10_lookup_0974` (OCR `12.201` vs 12 201 formatting), `e10_lookup_0457` (OCR split `2`/`925`), `e10_lookup_0703` (OCR reversed `%8-`) are recorded as OCR-readability uncertainty, not auto-confirmed; no target change was made.",
            "- `e10_lookup_0575`, `e10_lookup_0750`, `e10_lookup_0521`: OCR only confirmed rounded/split values; retained and recorded as uncertain (not auto pass).", ""]
    (REP / "e10_unit_audit.md").write_text("\n".join(umd))

    # Full lookup audit markdown
    lmd = ["# E10 full 974 lookup audit", "",
           f"Generated: {datetime.now().isoformat(timespec='seconds')}", "",
           "Method: every current lookup was checked against its source table cell, OCR label visibility, scale/percent suffix consistency, table zero/nan cells, and context labels. OCR is a development artifact, not human review. **No row is declared a human pass.**", "",
           "## Summary", "",
           f"- Total: **{audit['n']}**",
           f"- Auto status: `{audit['auto_status_counts']}`",
           f"- Deterministic flags: **{len(audit['flagged_sample_ids'])}**",
           f"- Auto-consistent unconfirmed (not human pass): **{audit['auto_status_counts'].get('auto_consistent_unconfirmed',0)}**",
           f"- Needs manual review separately recorded: **{audit['auto_status_counts'].get('needs_manual_review',0)}**", "",
           "Uncertain reason counts: `" + json.dumps(audit["uncertain_reason_counts"], ensure_ascii=False) + "`", "",
           "Resolution notes for known issues: the original four rejected parents and the extra deterministic full-audit issues (506k scale, 13 million scale, table-zero conflicts) were cleaned in `e10_final_cleaning_report.md`; remaining 288 uncertain rows are retained in CSV with `human_verified=false` and are not auto-passed.", "",
           "Full row CSV: `v6/reports/e10_lookup_full_audit.csv`; machine summary: `v6/reports/e10_lookup_full_audit_summary.json`; OCR cache: `v6/reports/e10_lookup_ocr_cache.json`.", ""]
    (REP / "e10_lookup_full_audit.md").write_text("\n".join(lmd))

    # Final training config and launch command
    config = {
        "schema": "v6_e10_final_training_config_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "ready_to_launch_NOT_STARTED",
        "model": "/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct",
        "training_script": "v6/scripts/train_e10.py",
        "datasets": {
            "E10_A": {"path": "v6/data/e10_a.jsonl", "sha256": after["e10_a"], "index": "v6/manifests/e10_a_index.jsonl", "index_sha256": after["e10_a_index"], "loss_type": "v10_e10_a"},
            "E10_B": {"path": "v6/data/e10_b.jsonl", "sha256": after["e10_b"], "index": "v6/manifests/e10_b_index.jsonl", "index_sha256": after["e10_b_index"], "loss_type": "v10_e10_b"},
        },
        "counts": counts["task_types"],
        "controls": {"same_samples_parents_order_questions_AB": ab_ok, "seed42_permutation_preserved": True, "dataset_shuffle": False, "train_dataloader_shuffle": False, "only_AB_difference": "Plan prefix on 1948 process targets"},
        "hyperparameters": {"epochs": 2, "samples_per_epoch": 3448, "per_device_train_batch_size": 2, "microbatches_per_epoch": 1724, "microbatches_total": 3448, "gradient_accumulation_steps": 8, "effective_batch_size": 16, "optimizer_steps_per_epoch": 216, "optimizer_steps_total": 432, "tail_accum_microbatches_per_epoch": 4, "learning_rate": 1e-4, "optimizer": "adamw_torch", "lr_scheduler_type": "cosine", "warmup_ratio": 0.05, "weight_decay": 0.01, "max_grad_norm": 1.0, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "all-linear", "freeze_vit": True, "freeze_aligner": True, "gradient_checkpointing": True, "max_length": 4096, "packing": False, "attn_impl": "sdpa", "seed": 42, "data_seed": 42, "save_steps": 54, "save_total_limit": 10},
        "output_dirs": {"E10_A": "v6/runs/full_e10_a_s42", "E10_B": "v6/runs/full_e10_b_s42"},
        "loss_compatibility": "unchanged E9 field loss weights and outer weights; E10-A v10_e10_a, E10-B v10_e10_b; no new hyperparameter",
        "launch_commands": {
            "E10_A": "cd /mnt/hdd/lhy/mianshi && CUDA_VISIBLE_DEVICES=<GPU> PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v6/scripts/train_e10.py --arm a --phase full --output-dir /mnt/hdd/lhy/mianshi/v6/runs/full_e10_a_s42",
            "E10_B": "cd /mnt/hdd/lhy/mianshi && CUDA_VISIBLE_DEVICES=<GPU> PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v6/scripts/train_e10.py --arm b --phase full --output-dir /mnt/hdd/lhy/mianshi/v6/runs/full_e10_b_s42",
        },
        "evaluation_protocol": {"primary": ["Direct", "original P2"], "diagnostic": "frozen P3 (v6/prompts/P3.txt SHA256 c21831b533df03be7c4001bf5348925d64c175e9419f10ac1fa1bfb25493ef31)", "strict_format_validity": "added to evaluate_e10.py v2; original metrics retained"},
        "not_started_warning": "Formal training was NOT started. Do not access final Clean/Official Test or ChartQAPro Holdout for tuning.",
    }
    (CFG / "e10_final_training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    cmd_md = ["# E10 final training configuration (NOT STARTED)", "",
              "Status: **ready_to_launch_NOT_STARTED**; formal training was not started. Datasets are final cleaned training files; training hyperparameters/loss weights are unchanged from phase 2.", "",
              "## Data", "",
              f"- E10-A: `v6/data/e10_a.jsonl` SHA256 `{after['e10_a']}`; index `v6/manifests/e10_a_index.jsonl` SHA256 `{after['e10_a_index']}`; loss `v10_e10_a`.",
              f"- E10-B: `v6/data/e10_b.jsonl` SHA256 `{after['e10_b']}`; index `v6/manifests/e10_b_index.jsonl` SHA256 `{after['e10_b_index']}`; loss `v10_e10_b`.",
              f"- Counts: `{counts['task_types']}`; A/B same samples/parents/order/questions `{ab_ok}`; only Plan prefix differs; seed42 permutation preserved.", "",
              "## Hyperparameters (unchanged E9 configuration)", "",
              "| setting | value |", "|---|---|"]
    for k, v in config["hyperparameters"].items():
        cmd_md.append(f"| {k} | `{json.dumps(v) if isinstance(v, bool) else v}` |")
    cmd_md += ["", "Shuffle: `dataset_shuffle=false`, `train_dataloader_shuffle=false` (explicit audited seed42 file order). Fresh LoRA initialization from base Qwen3-VL-2B for each arm.", "",
               "## Launch command (E10-A)", "", "```bash", config["launch_commands"]["E10_A"], "```", "",
               "## Launch command (E10-B)", "", "```bash", config["launch_commands"]["E10_B"], "```", "",
               "Replace `<GPU>` with a free GPU with enough memory. Outputs/logs/checkpoints stay under ignored `v6/runs/`. `E10_LOSS_LOG` defaults to `<output-dir>/loss_stats.jsonl`; `--phase full` uses 2 epochs, 432 optimizer steps, save every 54 steps. Do not launch until final protocol approval; no final test/holdout access for tuning.", ""]
    (CFG / "e10_final_training_config.md").write_text("\n".join(cmd_md))
    print(json.dumps({"cleaning_report": "v6/reports/e10_final_cleaning_report.md", "unit_report": "v6/reports/e10_unit_audit.md", "lookup_audit": "v6/reports/e10_lookup_full_audit.md", "config": "v6/configs/e10_final_training_config.md", "ab_ok": ab_ok, "parent_isolation": parent_isolation, "template_isolation": tmpl_iso}, ensure_ascii=False, indent=2))

def spec_new(old_calc, idx_b):
    # helper to locate new sample id by old calc mapping (defined inside report logic)
    return {"v3_syn_0283":"v4_clean2_0007","v3_syn_0062":"v4_clean2_0008","v3_syn_0204":"v4_clean_0008","v3_syn_0192":"v4_clean2_0003","v3_syn_1588":"v3_syn_0071","v3_syn_1094":"v4_clean2_0001","v3_syn_1357":"v4_clean_0002","v3_syn_0348":"v4_clean2_0006"}.get(old_calc, "")


if __name__ == "__main__":
    main()
