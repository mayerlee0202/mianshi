#!/usr/bin/env python3
"""Independent, data-driven D6 preparation audit and report generator."""
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(D6))
from chart_eval import get_tag  # noqa: E402
from build_counterfactual import disjoint_5pct, excluded_sources  # noqa: E402
from evaluate_counterfactual import load_predictions_checked, evidence_value_matches  # noqa: E402
import run_final_eval as rfe  # noqa: E402


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def image_nonblank(path):
    im = Image.open(path).convert("RGB")
    # Fraction of pixels that are not pure white (background).
    import numpy as np
    a = np.asarray(im)
    frac = float((a.min(axis=2) < 245).mean())
    return frac, im.size


def main():
    manifest = load_jsonl(D6 / "counterfactual_manifest.jsonl")
    ex_images, ex_shas = excluded_sources()
    op_counts = Counter(r["operation"] for r in manifest)
    parents = [r["parent_chart_id"] for r in manifest]
    sources = [r["source_image"] for r in manifest]
    img_paths = [ROOT / r["original_image"] for r in manifest] + [ROOT / r["counterfactual_image"] for r in manifest]
    img_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in img_paths if p.exists()]
    nonblank = []
    nonblank_fracs = []
    dims_ok = True
    for p in img_paths:
        if not p.exists():
            dims_ok = False; continue
        frac, size = image_nonblank(p)
        nonblank.append(frac > 0.01)
        nonblank_fracs.append(frac)
        dims_ok = dims_ok and size[0] >= 700 and size[1] >= 400
    checks = {}
    # Independent display-string audit (no reliance on raw manifest numbers):
    # reparse every rendered bar-top string through the same evidence parser and
    # tolerance used by evidence_value_matches, for original and counterfactual
    # images and for every bar (including non-target bars).
    display_errors = []
    display_strings_checked = 0
    for r in manifest:
        for kind in ["original", "counterfactual"]:
            vals = r[f"{kind}_values"]
            disp = r[f"{kind}_display_values"]
            if set(vals) != set(disp):
                display_errors.append((r["pair_id"], kind, "category mismatch"))
                continue
            for cat, v in vals.items():
                text = disp[cat]
                display_strings_checked += 1
                if "e" in str(text).lower() or not str(text):
                    display_errors.append((r["pair_id"], kind, cat, "scientific/empty", text))
                    continue
                raw_ev = f"<evidence>a={cat}|{r['series']}|{text}|</evidence>"
                found, matched = evidence_value_matches(raw_ev, cat, r["series"], v)
                if not (found and matched):
                    display_errors.append((r["pair_id"], kind, cat, "parse/value mismatch", text))
    checks["all_display_labels_parse_to_manifest"] = len(display_errors) == 0
    check_layout = all(
        r.get("layout", {}).get(kind, {}).get("label_layout_ok") is True
        and r.get("layout", {}).get(kind, {}).get("labels_inside_axes") is True
        and r.get("layout", {}).get(kind, {}).get("labels_non_overlapping") is True
        for r in manifest for kind in ["original", "counterfactual"]
    )
    checks["all_value_labels_inside_and_nonoverlapping"] = bool(check_layout)
    checks["n_pairs_40"] = len(manifest) == 40
    checks["unique_parent_charts_40"] = len(set(parents)) == 40
    checks["unique_source_parents_40"] = len(set(sources)) == 40
    checks["rendered_images_80_present"] = len([p for p in img_paths if p.exists()]) == 80 and len(set(map(str, img_paths))) == 80
    checks["operations_each_10"] = all(op_counts.get(op) == 10 for op in ["sum", "difference", "average", "ratio"]) and len(op_counts) == 4
    checks["single_operand_changed_all"] = all(r.get("single_operand_changed") is True for r in manifest)
    checks["display_tolerance_disjoint_all"] = all(r.get("nonoverlap_verified") is True for r in manifest)
    checks["relative_5pct_disjoint_all"] = all(disjoint_5pct(r["original_answer"], r["counterfactual_answer"]) for r in manifest)
    checks["constant_answer_cannot_pass_both"] = all(disjoint_5pct(r["original_answer"], r["counterfactual_answer"]) for r in manifest)
    checks["no_operation_hint_in_rendered_title"] = all(r.get("title_is_series_only") is True and r.get("rendered_title") == r.get("series") for r in manifest)
    checks["labels_series_full_in_question"] = all(r["target_category"] in r["question"] and r["non_target_category"] in r["question"] and r["series"] in r["question"] for r in manifest)
    checks["readability_all"] = all(r.get("readability_checked") is True for r in manifest) and dims_ok and all(nonblank) and len(nonblank) == 80 and check_layout
    checks["unique_questions_40"] = len({r["question"] for r in manifest}) == 40
    checks["excluded_parents_none"] = all(r["source_image"] not in ex_images and r["parent_chart_id"] not in ex_shas for r in manifest)
    html = (D6 / "counterfactual_review.html").read_text(errors="ignore") if (D6 / "counterfactual_review.html").exists() else ""
    checks["review_html_contains_80_images"] = html.count("<img ") == 80 and all(r["pair_id"] in html for r in manifest)
    checks["all_nonempty_image_files"] = all(p.exists() and p.stat().st_size > 5000 for p in img_paths)
    # Negative ID validation tests for the two evaluation scripts.
    expected = [r["pair_id"] for r in manifest]
    test_dir = Path(tempfile.mkdtemp(prefix="d6_idtest_"))
    def write_rows(name, rows):
        p = test_dir / name
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        return p
    good = [{"pair_id": x, "raw_output": ""} for x in expected]
    id_tests = {}
    def rejects(fn):
        try:
            fn(); return False
        except Exception:
            return True
    id_tests["counterfactual_duplicate_rejected"] = rejects(lambda: load_predictions_checked(write_rows("dup.jsonl", good + [good[0]]), expected))
    id_tests["counterfactual_missing_rejected"] = rejects(lambda: load_predictions_checked(write_rows("missing.jsonl", good[1:]), expected))
    id_tests["counterfactual_extra_rejected"] = rejects(lambda: load_predictions_checked(write_rows("extra.jsonl", good + [{"pair_id": "extra", "raw_output": ""}]), expected))
    source = {x: {} for x in ["a", "b"]}
    def rows_for(ids, raw="42"):
        return [{"id": x, "prediction": raw, "raw_output": raw} for x in ids]
    id_tests["final_eval_duplicate_rejected"] = rejects(lambda: rfe.check_predictions(rows_for(["a", "a"]), source))
    id_tests["final_eval_missing_rejected"] = rejects(lambda: rfe.check_predictions(rows_for(["a"]), source))
    id_tests["final_eval_extra_rejected"] = rejects(lambda: rfe.check_predictions(rows_for(["a", "b", "c"]), source))
    # ChartQAPro answer-tag extraction test (no final data).
    qdir = Path(tempfile.mkdtemp(prefix="d6_qprotest_"))
    qsrc = qdir / "source.jsonl"; qpred = qdir / "pred.jsonl"
    qsrc.write_text(json.dumps({"id": "x", "questions": ["q"], "answers": ["42"], "question_type": "Factoid", "year": "NO"}) + "\n")
    qpred.write_text(json.dumps({"id": "x", "raw_output": "<evidence>a=1|S|1|</evidence><expression>a</expression><answer>42</answer>"}) + "\n")
    qres = rfe.qpro_eval("synthetic", str(qpred), str(qsrc))
    id_tests["qpro_xml_answer_extracted"] = bool(qres["overall"]["overall_score"] == 1.0)
    checks.update(id_tests)
    cf_self_pre = json.loads((D6 / "counterfactual_self_test.json").read_text())
    oracle_metrics = cf_self_pre.get("metrics", {})
    focus_ids = ["cf_sum_07", "cf_difference_02", "cf_difference_10", "cf_average_09"]
    by_id = {r["pair_id"]: r for r in manifest}
    focus_data = {}
    for fid in focus_ids:
        r = by_id[fid]; tc = r["target_category"]; nt = r["non_target_category"]
        focus_data[fid] = {
            "target_original_display": r["original_display_values"][tc],
            "target_counterfactual_display": r["counterfactual_display_values"][tc],
            "non_target_display": r["original_display_values"][nt],
            "original_answer": r["original_answer"], "counterfactual_answer": r["counterfactual_answer"],
            "layout_ok": bool(r["layout"]["original"]["label_layout_ok"] and r["layout"]["counterfactual"]["label_layout_ok"]),
        }
    oracle_checks = {
        "oracle_constructed_from_rendered_display_values": cf_self_pre.get("oracle_input_source") == "rendered_display_values",
        "oracle_paired_answer_accuracy_100": oracle_metrics.get("paired_answer_accuracy") == 1.0,
        "oracle_evidence_update_accuracy_100": oracle_metrics.get("evidence_update_accuracy") == 1.0,
        "oracle_non_target_evidence_consistency_100": oracle_metrics.get("non_target_evidence_consistency") == 1.0,
        "oracle_answer_update_accuracy_100": oracle_metrics.get("answer_update_accuracy") == 1.0,
    }
    checks.update(oracle_checks)
    user_checks = {
        "n_pairs": len(manifest), "unique_parents": len(set(parents)), "unique_source_images": len(set(sources)),
        "rendered_images": len([p for p in img_paths if p.exists()]), "unique_image_hashes": len(set(img_hashes)),
        "operation_counts": dict(op_counts), "display_disjoint": sum(1 for r in manifest if r.get("nonoverlap_verified")),
        "relative_5pct_disjoint": sum(1 for r in manifest if disjoint_5pct(r["original_answer"], r["counterfactual_answer"])),
        "constant_answer_cannot_pass_both": sum(1 for r in manifest if disjoint_5pct(r["original_answer"], r["counterfactual_answer"])),
        "title_series_only": sum(1 for r in manifest if r.get("title_is_series_only")),
        "readability": sum(1 for r in manifest if r.get("readability_checked")),
        "unique_questions": len({r["question"] for r in manifest}),
        "min_nonblank_fraction": min(nonblank_fracs) if nonblank_fracs else None,
        "review_html_images": html.count("<img "),
        "display_strings_checked": display_strings_checked,
        "display_label_errors": len(display_errors),
        "value_label_layout_ok": sum(1 for r in manifest for kind in ["original", "counterfactual"] if r.get("layout", {}).get(kind, {}).get("label_layout_ok")),
        "max_label_chars": max((r.get("layout", {}).get(kind, {}).get("max_label_chars", 0) for r in manifest for kind in ["original", "counterfactual"]), default=0),
        "oracle_paired_answer_accuracy": oracle_metrics.get("paired_answer_accuracy"),
        "oracle_evidence_update_accuracy": oracle_metrics.get("evidence_update_accuracy"),
        "oracle_non_target_evidence_consistency": oracle_metrics.get("non_target_evidence_consistency"),
        "focus_samples_layout_ok": all(v["layout_ok"] for v in focus_data.values()),
        "focus_samples": focus_data,
    }
    audit = {"schema": "v5_d6_counterfactual_audit_v1", "checks": checks, "all_pass": all(checks.values()), "counts": user_checks}
    (D6 / "counterfactual_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    # Read actual functional checks and write a data-driven preparation report.
    cf_self = json.loads((D6 / "counterfactual_self_test.json").read_text())
    dev_check = json.loads((D6 / "dev_functional_check.json").read_text())
    eff = json.loads((D6 / "efficiency_dev_check.json").read_text())
    lines = [
        "# D6 preparation report (data-driven)",
        "",
        "Scope: D6 scripts, regenerated 40-pair counterfactual data and development-set functional checks only. No final test question/answer was read and no model was formally evaluated.",
        "",
        "## Counterfactual audit (computed from manifest, images and HTML)",
        "",
        "| check | actual |",
        "|---|---:|",
        f"| pairs | {user_checks['n_pairs']} |",
        f"| unique parent charts | {user_checks['unique_parents']} |",
        f"| unique source images | {user_checks['unique_source_images']} |",
        f"| rendered images present | {user_checks['rendered_images']} |",
        f"| unique image hashes | {user_checks['unique_image_hashes']} |",
        f"| operations | {json.dumps(user_checks['operation_counts'], ensure_ascii=False)} |",
        f"| strict display-tolerance disjoint | {user_checks['display_disjoint']}/40 |",
        f"| actual 5% relative-tolerance disjoint | {user_checks['relative_5pct_disjoint']}/40 |",
        f"| same numeric answer cannot pass both | {user_checks['constant_answer_cannot_pass_both']}/40 |",
        f"| rendered title is original series only | {user_checks['title_series_only']}/40 |",
        f"| readability checks | {user_checks['readability']}/40 |",
        f"| unique questions | {user_checks['unique_questions']}/40 |",
        f"| minimum non-white pixel fraction | {user_checks['min_nonblank_fraction']:.4f} |",
        f"| review HTML images | {user_checks['review_html_images']} |",
        f"| rendered label strings checked (all bars, both images) | {user_checks['display_strings_checked']} |",
        f"| display-label parse/value errors | {user_checks['display_label_errors']} |",
        f"| value-label layouts inside/non-overlapping | {user_checks['value_label_layout_ok']}/80 |",
        f"| longest rendered numeric label | {user_checks['max_label_chars']} chars |",
        f"| oracle paired_answer_accuracy | {user_checks['oracle_paired_answer_accuracy']} |",
        f"| oracle evidence_update_accuracy | {user_checks['oracle_evidence_update_accuracy']} |",
        f"| oracle non_target_evidence_consistency | {user_checks['oracle_non_target_evidence_consistency']} |",
        f"| counterfactual audit all_pass | {audit['all_pass']} |",
        "",
        "## Evaluation-script ID and answer-extraction tests",
        "",
        "| check | actual |",
        "|---|---:|",
    ]
    for k in ["counterfactual_duplicate_rejected", "counterfactual_missing_rejected", "counterfactual_extra_rejected", "final_eval_duplicate_rejected", "final_eval_missing_rejected", "final_eval_extra_rejected", "qpro_xml_answer_extracted"]:
        lines.append(f"| {k} | {checks[k]} |")
    lines += [
        "",
        "## Development-set functional checks",
        "",
        f"- dev_300 final scorer: n={dev_check.get('n')}, content_answer_accuracy={dev_check.get('overall', {}).get('content_answer_accuracy')}",
        f"- counterfactual evaluator self-test: n_pairs={cf_self.get('n_pairs')}, paired_answer_accuracy={cf_self.get('metrics', {}).get('paired_answer_accuracy')}",
        f"- efficiency summarizer on dev_300 E0: n={eff.get('metrics', {}).get('n')}, mean_tokens={eff.get('metrics', {}).get('mean_output_tokens')}, p95_tokens={eff.get('metrics', {}).get('p95_output_tokens')}, mean_latency_ms={eff.get('metrics', {}).get('mean_latency_ms')}, p95_latency_ms={eff.get('metrics', {}).get('p95_latency_ms')}, tokens_per_second={eff.get('metrics', {}).get('tokens_per_second')}",
        "",
        "## Files",
        "",
        "```text",
        "v5/d6/run_final_eval.py",
        "v5/d6/build_counterfactual.py",
        "v5/d6/evaluate_counterfactual.py",
        "v5/d6/benchmark_efficiency.py",
        "v5/d6/counterfactual_manifest.jsonl",
        "v5/d6/counterfactual_review.html",
        "v5/d6/counterfactual_audit.json",
        "v5/d6/preparation_report.md",
        "```",
        "",
        "## Focus sample rendered numeric labels (computed from manifest)",
        "",
        "| pair_id | original target | counterfactual target | non-target | answers | layout |",
        "|---|---:|---:|---:|---|---:|",

        *[f"| {fid} | {v['target_original_display']} | {v['target_counterfactual_display']} | {v['non_target_display']} | {v['original_answer']} -> {v['counterfactual_answer']} | {v['layout_ok']} |" for fid, v in focus_data.items()],
        "",
        "## Definitions",
        "",
        "- paired_answer_accuracy: both original and counterfactual final answers are correct.",
        "- evidence_update_accuracy: among pairs where original target evidence matches original gold, fraction where counterfactual target evidence matches the changed gold.",
        "- answer_update_accuracy: among pairs where original answer is correct, fraction where counterfactual answer is correct.",
        "- non_target_evidence_consistency: non-target evidence matches original gold in both original and counterfactual outputs; both-present denominator variant also reported.",
    ]
    (D6 / "preparation_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"all_pass": audit["all_pass"], "counts": user_checks, "id_tests": {k: id_tests[k] for k in id_tests}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
