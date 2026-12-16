#!/usr/bin/env python3
"""D6.2 frozen counterfactual evaluation analysis and report generation."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
OUT = ROOT / "v5/reports/d6/d62"
MANIFEST = D6 / "counterfactual_manifest.jsonl"
EVAL_MANIFEST = D6 / "d62_eval_manifest.jsonl"
PROTOCOL = D6 / "d62_protocol.json"
EVALUATOR = D6 / "evaluate_counterfactual.py"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(D6))
from chart_eval import get_tag, parse_evidence  # noqa: E402
from evaluate_counterfactual import answer_ok, evidence_value_matches  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def percentile(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    lo = int(k); hi = min(lo + 1, len(vals) - 1); frac = k - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def evidence_parse_ok(raw):
    raw = raw or ""
    tag = get_tag(raw, "evidence")
    if tag is None or not tag.strip():
        return False
    try:
        items = parse_evidence(tag, allow_empty=False)
    except Exception:
        return False
    return len(items) > 0


def metric(num, den):
    return {"numerator": int(num), "denominator": int(den), "rate": (float(num) / den) if den else None}


def compute_metrics(rows, n_outputs):
    """rows: paired records with all booleans; n_outputs: original+cf output count."""
    n = len(rows)
    o_ans = sum(1 for r in rows if r["original_answer_correct"])
    c_ans = sum(1 for r in rows if r["counterfactual_answer_correct"])
    paired = sum(1 for r in rows if r["original_answer_correct"] and r["counterfactual_answer_correct"])
    ev_den = sum(1 for r in rows if r["original_target_evidence_correct"])
    ev_num = sum(1 for r in rows if r["original_target_evidence_correct"] and r["counterfactual_target_evidence_correct"])
    ans_den = o_ans
    ans_num = sum(1 for r in rows if r["original_answer_correct"] and r["counterfactual_answer_correct"])
    nt_num = sum(1 for r in rows if r["original_non_target_evidence_correct"] and r["counterfactual_non_target_evidence_correct"])
    nt_both_den = sum(1 for r in rows if r["non_target_both_present"])
    nt_both_num = sum(1 for r in rows if r["non_target_both_present"] and r["original_non_target_evidence_correct"] and r["counterfactual_non_target_evidence_correct"])
    parse_num = sum(1 for r in rows if r["original_evidence_parse_ok"]) + sum(1 for r in rows if r["counterfactual_evidence_parse_ok"])
    trunc_num = sum(1 for r in rows if r["original_truncated"]) + sum(1 for r in rows if r["counterfactual_truncated"])
    return {
        "n_pairs": n,
        "n_outputs": n_outputs,
        "original_answer_accuracy": metric(o_ans, n),
        "counterfactual_answer_accuracy": metric(c_ans, n),
        "paired_answer_accuracy": metric(paired, n),
        "evidence_update_accuracy": metric(ev_num, ev_den),
        "answer_update_accuracy": metric(ans_num, ans_den),
        "non_target_evidence_consistency": metric(nt_num, n),
        "non_target_evidence_consistency_both_present": metric(nt_both_num, nt_both_den),
        "evidence_parse_success_rate": metric(parse_num, n_outputs),
        "evidence_parse_success_original": metric(sum(1 for r in rows if r["original_evidence_parse_ok"]), n),
        "evidence_parse_success_counterfactual": metric(sum(1 for r in rows if r["counterfactual_evidence_parse_ok"]), n),
        "output_truncation_rate": metric(trunc_num, n_outputs),
        "output_truncation_original": metric(sum(1 for r in rows if r["original_truncated"]), n),
        "output_truncation_counterfactual": metric(sum(1 for r in rows if r["counterfactual_truncated"]), n),
    }


def error_counts(rows):
    defs = {
        "original_correct_counterfactual_wrong": "original answer correct AND counterfactual answer not correct",
        "still_outputs_original_answer": "counterfactual raw answer is correct for original gold under frozen scorer",
        "target_evidence_not_updated": "counterfactual target evidence matches original target gold AND does not match counterfactual target gold",
        "target_evidence_updated_but_calculation_wrong": "counterfactual target evidence matches changed gold BUT counterfactual answer not correct",
        "non_target_evidence_changed_wrong": "original non-target evidence correct AND counterfactual non-target evidence not correct",
        "evidence_missing_or_parse_failed": "original OR counterfactual output lacks complete non-empty parseable evidence",
    }
    keys = list(defs)
    return {"definitions": defs, "counts": {k: sum(1 for r in rows if r[k]) for k in keys}, "pair_ids": {k: [r["pair_id"] for r in rows if r[k]] for k in keys}}


def flatten_metric_row(prefix, m):
    row = {}
    for name in ["original_answer_accuracy", "counterfactual_answer_accuracy", "paired_answer_accuracy",
                 "evidence_update_accuracy", "answer_update_accuracy", "non_target_evidence_consistency",
                 "non_target_evidence_consistency_both_present", "evidence_parse_success_rate",
                 "evidence_parse_success_original", "evidence_parse_success_counterfactual",
                 "output_truncation_rate", "output_truncation_original", "output_truncation_counterfactual"]:
        v = m[name]
        row[f"{name}_numerator"] = v["numerator"]
        row[f"{name}_denominator"] = v["denominator"]
        row[f"{name}_rate"] = v["rate"]
    return row


def md_metric(m):
    v = m
    if v["rate"] is None:
        return f"undefined (0/{0})"
    return f"{v['rate'] * 100:.2f}% ({v['numerator']}/{v['denominator']})"


def verify_run(key, protocol, eval_rows, preds):
    m = next(x for x in protocol["models"] if x["key"] == key)
    pdir = ROOT / f"v5/predictions/d62_{key}"
    cfg = json.loads((pdir / "run_config.json").read_text())
    expected_ids = [r["id"] for r in eval_rows]
    pred_ids = [r["id"] for r in preds]
    checks = {
        "prediction_rows_80": len(preds) == 80,
        "prediction_ids_exact_unique": len(pred_ids) == len(set(pred_ids)) and set(pred_ids) == set(expected_ids),
        "no_inference_errors": all(r.get("error") is None for r in preds),
        "raw_output_complete_saved": all(r.get("raw_output") is not None for r in preds),
        "run_manifest_sha256_matches": cfg.get("manifest_sha256") == protocol["eval_manifest_sha256"],
        "run_adapter_sha256_matches": cfg.get("adapter_sha256") == next(x for x in protocol["adapter_checks"] if x["key"] == key)["adapter_model_sha256"],
        "run_record_prompt_true": cfg.get("record_prompt") is True,
        "run_evidence_none": cfg.get("evidence") == "none",
        "run_no_image_false": cfg.get("no_image") is False,
        "run_crop_manifest_none": cfg.get("crop_manifest") is None,
        "run_no_sample_false": cfg.get("do_sample") is False,
        "run_max_new_tokens_512": cfg.get("max_new_tokens") == 512,
        "run_image_pixels_match": cfg.get("image_max_pixels") == 16777216 and cfg.get("image_min_pixels") == 65536,
        "run_attn_sdpa": cfg.get("attn_implementation") == "sdpa",
        "run_model_dtype_bfloat16": cfg.get("model_dtype") == "bfloat16",
        "run_n_samples_80": cfg.get("n_samples") == 80,
        "run_started_finished_recorded": bool(cfg.get("started_at") and cfg.get("finished_at")),
    }
    # Outputs must carry the P2 required tags in full raw outputs.
    checks["raw_outputs_have_p2_tags"] = all(
        all(tag in (r.get("raw_output") or "") for tag in ["<evidence>", "<expression>", "<answer>"])
        for r in preds
    )
    return {"prediction_dir": f"v5/predictions/d62_{key}", "run_config": cfg, "checks": checks, "all_checks_pass": all(checks.values())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    assert sha256_file(EVAL_MANIFEST) == protocol["eval_manifest_sha256"]
    assert sha256_file(MANIFEST) == protocol["counterfactual_manifest_sha256"]
    assert sha256_file(EVALUATOR) == protocol["scoring"]["script_sha256"]
    manifest = load_jsonl(MANIFEST)
    manifest_by_id = {r["pair_id"]: r for r in manifest}
    eval_rows = load_jsonl(EVAL_MANIFEST)
    eval_by_id = {r["id"]: r for r in eval_rows}
    assert len(manifest) == 40 and len(eval_rows) == 80

    model_results = {}
    flat_model_rows = []
    flat_op_rows = []
    pair_error_rows = []
    all_pair_records = []
    for model in protocol["models"]:
        key = model["key"]
        name = model["name"]
        pdir = ROOT / f"v5/predictions/d62_{key}"
        preds = load_jsonl(pdir / "predictions.jsonl")
        verification = verify_run(key, protocol, eval_rows, preds)
        assert verification["all_checks_pass"], (name, verification["checks"])
        pred_by_id = {r["id"]: r for r in preds}
        split_dir = OUT / "frozen_eval_inputs"
        split_dir.mkdir(parents=True, exist_ok=True)
        orig_split, cf_split = [], []
        for pair in manifest:
            for variant, dest in [("original", orig_split), ("counterfactual", cf_split)]:
                pid = f"{pair['pair_id']}__{variant}"
                p = pred_by_id[pid]
                dest.append({
                    "pair_id": pair["pair_id"], "prediction_id": pid,
                    "variant": variant, "raw_output": p["raw_output"],
                    "output_tokens": p["output_tokens"], "latency_ms": p["latency_ms"],
                    "truncated": p["truncated"], "error": p["error"],
                })
        orig_path = split_dir / f"{key}_original.jsonl"
        cf_path = split_dir / f"{key}_counterfactual.jsonl"
        write_jsonl(orig_path, orig_split)
        write_jsonl(cf_path, cf_split)
        frozen_out = OUT / f"frozen_eval_{key}.json"
        cmd = [sys.executable, str(EVALUATOR), "--manifest", str(MANIFEST),
               "--original-predictions", str(orig_path), "--counterfactual-predictions", str(cf_path),
               "--out", str(frozen_out)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        frozen = json.loads(frozen_out.read_text())
        assert frozen["n_pairs"] == 40
        frozen_by_pair = {r["pair_id"]: r for r in frozen["pairs"]}
        assert set(frozen_by_pair) == set(manifest_by_id)

        rows = []
        for pair in manifest:
            pid = pair["pair_id"]
            fr = frozen_by_pair[pid]
            pred_o = pred_by_id[f"{pid}__original"]
            pred_c = pred_by_id[f"{pid}__counterfactual"]
            raw_o = pred_o.get("raw_output") or ""
            raw_c = pred_c.get("raw_output") or ""
            orig_parse_ok = evidence_parse_ok(raw_o)
            cf_parse_ok = evidence_parse_ok(raw_c)
            cf_target_old_found, cf_target_old_ok = evidence_value_matches(
                raw_c, pair["target_category"], pair["series"], pair["original_value"]
            )
            cf_target_new_found, cf_target_new_ok = evidence_value_matches(
                raw_c, pair["target_category"], pair["series"], pair["counterfactual_value"]
            )
            row = {
                "model": name, "model_key": key, "pair_id": pid, "operation": pair["operation"],
                "question": pair["question"], "target_category": pair["target_category"],
                "non_target_category": pair["non_target_category"], "series": pair["series"],
                "original_answer_gold": pair["original_answer"], "counterfactual_answer_gold": pair["counterfactual_answer"],
                "original_answer_correct": bool(fr["original_answer_correct"]),
                "counterfactual_answer_correct": bool(fr["counterfactual_answer_correct"]),
                "paired_answer_correct": bool(fr["original_answer_correct"] and fr["counterfactual_answer_correct"]),
                "original_target_evidence_correct": bool(fr["original_target_evidence_correct"]),
                "counterfactual_target_evidence_correct": bool(fr["counterfactual_target_evidence_correct"]),
                "original_non_target_evidence_correct": bool(fr["original_non_target_evidence_correct"]),
                "counterfactual_non_target_evidence_correct": bool(fr["counterfactual_non_target_evidence_correct"]),
                "non_target_both_present": bool(fr["non_target_both_present"]),
                "original_evidence_parse_ok": bool(orig_parse_ok),
                "counterfactual_evidence_parse_ok": bool(cf_parse_ok),
                "original_truncated": bool(pred_o["truncated"]),
                "counterfactual_truncated": bool(pred_c["truncated"]),
                "original_output_tokens": pred_o["output_tokens"], "counterfactual_output_tokens": pred_c["output_tokens"],
                "original_latency_ms": pred_o["latency_ms"], "counterfactual_latency_ms": pred_c["latency_ms"],
                "cf_target_matches_original_gold": bool(cf_target_old_ok),
                "cf_target_matches_counterfactual_gold": bool(cf_target_new_ok),
                "still_outputs_original_answer": bool(answer_ok(raw_c, pair["original_answer"])),
                "original_correct_counterfactual_wrong": bool(fr["original_answer_correct"] and not fr["counterfactual_answer_correct"]),
                "target_evidence_not_updated": bool(cf_target_old_ok and not cf_target_new_ok),
                "target_evidence_updated_but_calculation_wrong": bool(fr["counterfactual_target_evidence_correct"] and not fr["counterfactual_answer_correct"]),
                "non_target_evidence_changed_wrong": bool(fr["original_non_target_evidence_correct"] and not fr["counterfactual_non_target_evidence_correct"]),
                "evidence_missing_or_parse_failed": bool(not (orig_parse_ok and cf_parse_ok)),
                "original_raw_output": raw_o, "counterfactual_raw_output": raw_c,
            }
            rows.append(row)
            all_pair_records.append(row)
            pair_error_rows.append({k: v for k, v in row.items() if k not in ("question", "original_raw_output", "counterfactual_raw_output")})
        # Verify frozen summarize matches our computed primary metrics.
        m = compute_metrics(rows, 80)
        assert abs(m["original_answer_accuracy"]["rate"] - frozen["metrics"]["original_answer_accuracy"]) < 1e-12
        assert abs(m["counterfactual_answer_accuracy"]["rate"] - frozen["metrics"]["counterfactual_answer_accuracy"]) < 1e-12
        assert abs(m["paired_answer_accuracy"]["rate"] - frozen["metrics"]["paired_answer_accuracy"]) < 1e-12
        assert abs(m["evidence_update_accuracy"]["rate"] - frozen["metrics"]["evidence_update_accuracy"]) < 1e-12
        assert abs(m["answer_update_accuracy"]["rate"] - frozen["metrics"]["answer_update_accuracy"]) < 1e-12
        assert abs(m["non_target_evidence_consistency"]["rate"] - frozen["metrics"]["non_target_evidence_consistency"]) < 1e-12
        op_metrics = {}
        for op in ["sum", "difference", "average", "ratio"]:
            op_rows = [r for r in rows if r["operation"] == op]
            op_metrics[op] = compute_metrics(op_rows, 20)
            op_row = {"model": name, "model_key": key, "operation": op, "n_pairs": 10, "n_outputs": 20}
            op_row.update(flatten_metric_row("", op_metrics[op]))
            flat_op_rows.append(op_row)
        tokens = [r["original_output_tokens"] for r in rows] + [r["counterfactual_output_tokens"] for r in rows]
        lats = [r["original_latency_ms"] for r in rows] + [r["counterfactual_latency_ms"] for r in rows]
        generation = {
            "n_outputs": 80,
            "output_tokens": {"mean": sum(tokens) / len(tokens), "p50": percentile(tokens, 50), "p95": percentile(tokens, 95), "min": min(tokens), "max": max(tokens)},
            "latency_ms": {"mean": sum(lats) / len(lats), "p50": percentile(lats, 50), "p95": percentile(lats, 95), "min": min(lats), "max": max(lats)},
            "truncated": sum(1 for r in rows if r["original_truncated"]) + sum(1 for r in rows if r["counterfactual_truncated"]),
            "errors": 0,
        }
        adapter_sha = next(x["adapter_model_sha256"] for x in protocol["adapter_checks"] if x["key"] == key)
        model_results[key] = {
            "name": name, "key": key, "adapter": model["adapter"], "adapter_sha256": adapter_sha,
            "prediction_dir": f"v5/predictions/d62_{key}", "frozen_eval": f"v5/reports/d6/d62/frozen_eval_{key}.json",
            "verification": verification, "metrics": m, "by_operation": op_metrics,
            "error_analysis": error_counts(rows), "generation": generation,
        }
        flat_model_rows.append({"model": name, "model_key": key, "n_pairs": 40, "n_outputs": 80, **flatten_metric_row("", m), **{f"gen_{k}": v for k, v in generation["output_tokens"].items()}, **{f"lat_{k}": v for k, v in generation["latency_ms"].items()}, "generation_errors": generation["errors"]})

    summary = {
        "schema": "v5_d6_2_counterfactual_results_v1",
        "protocol_path": "v5/d6/d62_protocol.json", "protocol_sha256": sha256_file(PROTOCOL),
        "frozen_commit": protocol["frozen_commit"],
        "counterfactual_manifest_sha256": protocol["counterfactual_manifest_sha256"],
        "eval_manifest_sha256": protocol["eval_manifest_sha256"],
        "p2_sha256": protocol["prompt"]["sha256"],
        "scoring_script_sha256": protocol["scoring"]["script_sha256"],
        "models": model_results,
        "notes": {
            "evidence_parse_success_rate": "complete <evidence>...</evidence> with non-empty content parsed by frozen chart_eval.parse_evidence into >=1 item; denominator is 80 outputs per model; original/counterfactual split denominators are 40 each",
            "truncation": "frozen run_inference truncated flag; denominator 80 outputs per model; split denominators 40",
            "answer_scores": "frozen v5/d6/evaluate_counterfactual.py at commit e9f2cc5",
            "generation": "latency_ms is model generation wall time after preprocessing, recorded by run_inference.py",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    write_jsonl(OUT / "paired_records.jsonl", all_pair_records)
    write_jsonl(OUT / "pair_errors_with_raw.jsonl", all_pair_records)

    # CSV files
    if flat_model_rows:
        with open(OUT / "model_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_model_rows[0].keys()), lineterminator="\n")
            w.writeheader(); w.writerows(flat_model_rows)
    if flat_op_rows:
        with open(OUT / "operation_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_op_rows[0].keys()), lineterminator="\n")
            w.writeheader(); w.writerows(flat_op_rows)
    if pair_error_rows:
        with open(OUT / "pair_errors.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pair_error_rows[0].keys()), lineterminator="\n")
            w.writeheader(); w.writerows(pair_error_rows)

    # Markdown report, entirely computed from the summary just produced.
    lines = []
    lines += [
        "# D6.2 Counterfactual Evaluation Report", "",
        f"Schema: `{summary['schema']}`",
        f"Frozen commit: `{summary['frozen_commit']}`",
        f"Counterfactual manifest SHA256: `{summary['counterfactual_manifest_sha256']}`",
        f"Eval manifest SHA256: `{summary['eval_manifest_sha256']}`",
        f"P2 prompt SHA256: `{summary['p2_sha256']}`",
        f"Frozen scoring script SHA256: `{summary['scoring_script_sha256']}`", "",
        "Scope: 4 models x 40 pairs x 2 images = 320 independent greedy P2 inferences. No final test set was read; no retraining or scoring-rule changes.",
        "", "## Protocol and verification", "",
        "All four adapters were verified against the frozen checkpoint list and SHA256 before inference; each model used the frozen seed42 selected checkpoint.", "",
        "| model | adapter | adapter SHA256 | inference records | run checks |",
        "|---|---|---|---:|---|",
    ]
    for key, r in model_results.items():
        v = r["verification"]
        failed = [k for k, val in v["checks"].items() if not val]
        lines.append(f"| {r['name']} | `{r['adapter']}` | `{r['adapter_sha256'][:16]}...` | {len(load_jsonl(ROOT / r['prediction_dir'] / 'predictions.jsonl'))} | {len(v['checks']) - len(failed)}/{len(v['checks'])}" + ("" if not failed else f" failed: {', '.join(failed)}") + " |")
    lines += ["", "## Main metrics (rate; numerator/denominator)", "",
              "| metric | " + " | ".join(r["name"] for r in model_results.values()) + " |",
              "|---|" + "|".join(["---"] * len(model_results)) + "|"]
    metric_labels = [
        ("original_answer_accuracy", "Original Answer Accuracy"),
        ("counterfactual_answer_accuracy", "Counterfactual Answer Accuracy"),
        ("paired_answer_accuracy", "Paired Answer Accuracy"),
        ("evidence_update_accuracy", "Evidence Update Accuracy"),
        ("answer_update_accuracy", "Answer Update Accuracy"),
        ("non_target_evidence_consistency", "Non-target Evidence Consistency"),
        ("non_target_evidence_consistency_both_present", "Non-target Evidence Consistency (both-present)"),
        ("evidence_parse_success_rate", "Evidence Parse Success Rate"),
        ("output_truncation_rate", "Output Truncation Rate"),
    ]
    for mk, label in metric_labels:
        lines.append(f"| {label} | " + " | ".join(md_metric(r["metrics"][mk]) for r in model_results.values()) + " |")
    lines += ["", "Evidence Parse Success split: original / counterfactual outputs:"]
    for key, r in model_results.items():
        m = r["metrics"]
        lines.append(f"- {r['name']}: {md_metric(m['evidence_parse_success_original'])} / {md_metric(m['evidence_parse_success_counterfactual'])}")
    lines += ["", "Truncation split: original / counterfactual outputs:"]
    for key, r in model_results.items():
        m = r["metrics"]
        lines.append(f"- {r['name']}: {md_metric(m['output_truncation_original'])} / {md_metric(m['output_truncation_counterfactual'])}")

    lines += ["", "## Operation breakdown (rate; numerator/denominator)", ""]
    for key, r in model_results.items():
        lines += [f"### {r['name']}", "",
                  "| operation | n pairs | Orig Answer | CF Answer | Paired Answer | Evidence Update | Answer Update | Non-target Consistency | Evidence Parse | Truncation |",
                  "|---|---:|---|---|---|---|---|---|---|---|"]
        for op in ["sum", "difference", "average", "ratio"]:
            m = r["by_operation"][op]
            lines.append(f"| {op} | {m['n_pairs']} | " + " | ".join(md_metric(m[k]) for k in ["original_answer_accuracy", "counterfactual_answer_accuracy", "paired_answer_accuracy", "evidence_update_accuracy", "answer_update_accuracy", "non_target_evidence_consistency", "evidence_parse_success_rate", "output_truncation_rate"]) + " |")
        lines.append("")
    lines += ["## Error analysis", "", "Counts out of 40 pairs per model (pair-level flags; definitions in `summary.json` and `pair_errors.csv`):", "",
              "| error category | " + " | ".join(r["name"] for r in model_results.values()) + " |",
              "|---|" + "|".join(["---:"] * len(model_results)) + "|"]
    for ek in ["original_correct_counterfactual_wrong", "still_outputs_original_answer", "target_evidence_not_updated", "target_evidence_updated_but_calculation_wrong", "non_target_evidence_changed_wrong", "evidence_missing_or_parse_failed"]:
        lines.append(f"| {ek} | " + " | ".join(str(r["error_analysis"]["counts"][ek]) for r in model_results.values()) + " |")
    lines += ["", "Definitions:", ""]
    for ek, desc in next(iter(model_results.values()))["error_analysis"]["definitions"].items():
        lines.append(f"- `{ek}`: {desc}")
    lines += ["", "Per-pair raw outputs are in `v5/predictions/d62_<model>/predictions.jsonl`; paired raw outputs and flags are in `paired_records.jsonl`, and compact flags are in `pair_errors.csv`.", "",
              "## Generation statistics", "",
              "| model | output tokens mean / p95 / max | latency ms mean / p95 / max | truncation count / rate | errors |",
              "|---|---:|---:|---:|---:|"]
    for key, r in model_results.items():
        g = r["generation"]; ot = g["output_tokens"]; la = g["latency_ms"]
        lines.append(f"| {r['name']} | {ot['mean']:.2f} / {ot['p95']:.2f} / {ot['max']} | {la['mean']:.2f} / {la['p95']:.2f} / {la['max']:.2f} | {g['truncated']}/80 | {g['errors']} |")
    lines += ["", "## Frozen files", "",
              "- Protocol: `v5/d6/d62_protocol.json`",
              "- Frozen eval manifest: `v5/d6/d62_eval_manifest.jsonl`",
              "- Frozen counterfactual manifest: `v5/d6/counterfactual_manifest.jsonl`",
              "- Frozen evaluator: `v5/d6/evaluate_counterfactual.py`",
              "- Model summaries: `model_summary.csv`, `operation_summary.csv`, `pair_errors.csv`, `paired_records.jsonl`, `summary.json`", ""]
    (OUT / "d62_summary.md").write_text("\n".join(lines).rstrip("\n") + "\n")
    print(json.dumps({"models": list(model_results), "all_verification": all(r["verification"]["all_checks_pass"] for r in model_results.values()), "out": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
