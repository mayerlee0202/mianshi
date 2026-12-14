#!/usr/bin/env python3
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/d4"
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402

MODELS = [
    ("E5", "E5-25", "v4/runs/full_E5_s42/checkpoint-25", "d0"),
    ("E6", "E6-250", "v4/runs/full_E6_s42/checkpoint-250", "d0"),
    ("E7", "E7-150", "v4/runs/full_E7_s42/checkpoint-150", "d0"),
    ("Mix216", "Mix-216", "v5/runs/full_mix_s42/checkpoint-216", "d4"),
    ("Mix432", "Mix-432", "v5/runs/full_mix_s42/checkpoint-432", "d4"),
    ("E8216", "E8-216", "v5/runs/full_e8_s42/checkpoint-216", "d4"),
    ("E8432", "E8-432", "v5/runs/full_e8_s42/checkpoint-432", "d4"),
]
SETS = {
    "val_native": {"manifest": "v5/manifests/native_val.jsonl", "source": "data/processed/val_selection/selection_300.jsonl", "prompt": "P0", "n": 300},
    "nat37_native": {"manifest": "v5/manifests/native_37.jsonl", "source": "v5/manifests/verified37_source.jsonl", "prompt": "P0", "n": 37},
    "nat37_p2": {"manifest": "v5/manifests/p2_37.jsonl", "source": "v5/manifests/verified37_source.jsonl", "prompt": "P2", "n": 37},
    "hfull_p2": {"manifest": "v4/manifests/v3/h_full_P2.jsonl", "source": "v4/data/h_full_300.jsonl", "prompt": "P2", "n": 300},
}
METRICS = [
    "answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid",
    "answer_fallback", "unit_aware_accuracy", "evidence_f1", "operation_type_accuracy",
    "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy",
    "execution_consistency", "format_validity",
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load_source(path):
    return {r["id"]: r for r in load_jsonl(path)}


def pred_dir(model, set_name):
    spec = next(x for x in MODELS if x[0] == model)
    dir_name = {"val_native": "native_val", "nat37_native": "native_37", "nat37_p2": "p2_37", "hfull_p2": "hfull_p2"}[set_name]
    if spec[3] == "d0":
        return ROOT / f"v5/predictions/{dir_name}_{model}"
    return ROOT / f"v5/predictions/d4_{dir_name}_{model.lower()}"


def aggregate(rows):
    n = len(rows)
    out = {"n": n}
    for k in METRICS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
        out[f"n_{k}"] = len(vals)
    out["native_parse_fail"] = sum(1 for r in rows if not r["answer_tag_valid"] and not r["answer_fallback"])
    out["truncated"] = sum(1 for r in rows if r.get("truncated"))
    out["avg_output_tokens"] = sum(r.get("output_tokens") or 0 for r in rows) / n if n else None
    out["expression_present_rate"] = sum(bool(r.get("expression_present")) for r in rows) / n if n else None
    out["expression_complete_rate"] = sum(bool(r.get("expression_complete")) for r in rows) / n if n else None
    out["expression_present_count"] = sum(bool(r.get("expression_present")) for r in rows)
    out["by_source"] = {}
    for source in sorted({r.get("source", "") for r in rows}):
        rs = [r for r in rows if r.get("source", "") == source]
        out["by_source"][source] = {
            "n": len(rs),
            "answer_accuracy": sum(bool(r["answer_accuracy"]) for r in rs) / len(rs),
            "content_answer_accuracy": sum(bool(r["content_answer_accuracy"]) for r in rs) / len(rs),
            "expression_present_rate": sum(bool(r.get("expression_present")) for r in rs) / len(rs),
        }
    return out


def paired_stats(rows_by_model, model_a, model_b, set_name, metric, subset=None):
    a = {r["id"]: r for r in rows_by_model[model_a][set_name]}
    b = {r["id"]: r for r in rows_by_model[model_b][set_name]}
    ids = [sid for sid in sorted(set(a) & set(b)) if subset is None or a[sid]["source"] == subset]
    if not ids:
        return None
    va = np.array([float(a[sid][metric]) for sid in ids], dtype=float)
    vb = np.array([float(b[sid][metric]) for sid in ids], dtype=float)
    diff = vb - va
    clusters = {}
    for i, sid in enumerate(ids):
        key = a[sid].get("parent_chart_id") or a[sid].get("image_sha256") or a[sid].get("chart_id") or sid
        clusters.setdefault(key, []).append(i)
    keys = list(clusters)
    cluster_sums = np.array([diff[clusters[k]].sum() for k in keys])
    cluster_counts = np.array([len(clusters[k]) for k in keys])
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(keys), size=(10000, len(keys)))
    boot = (cluster_sums[draws].sum(axis=1) / cluster_counts[draws].sum(axis=1) * 100.0)
    ci = np.percentile(boot, [2.5, 97.5])
    return {
        "set": set_name, "subset": subset or "all", "metric": metric,
        "model_a": model_a, "model_b": model_b, "n": len(ids), "n_clusters": len(keys),
        "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
        "delta_pp": float(diff.mean() * 100.0),
        "ci95_low_pp": float(ci[0]), "ci95_high_pp": float(ci[1]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows_by_model = {}
    summary_rows = {}
    per_example = []
    manifest = {"schema": "v5_d4_eval_manifest_v1", "models": {}, "sets": {}, "n_new_inference_expected": 2696}
    adapter_ok = True
    manifest_ok = True
    prediction_errors = 0
    for model, label, ckpt_rel, kind in MODELS:
        ckpt = ROOT / ckpt_rel
        actual_ckpt_sha = sha(ckpt / "adapter_model.safetensors")
        manifest["models"][model] = {"label": label, "checkpoint": ckpt_rel, "checkpoint_adapter_sha256": actual_ckpt_sha, "reuse": kind == "d0"}
        rows_by_model[model] = {}
        for set_name, spec in SETS.items():
            d = pred_dir(model, set_name)
            pred_path = d / "predictions.jsonl"
            preds = load_jsonl(pred_path)
            config = json.loads((d / "run_config.json").read_text())
            source = load_source(ROOT / spec["source"])
            manifest_path = ROOT / spec["manifest"]
            if len(preds) != spec["n"]:
                raise ValueError(f"{model} {set_name}: expected {spec['n']} predictions, got {len(preds)}")
            if config.get("adapter_sha256") != actual_ckpt_sha:
                adapter_ok = False
            if config.get("manifest_sha256") != sha(manifest_path):
                manifest_ok = False
            prediction_errors += sum(bool(p.get("error")) for p in preds)
            rows = []
            missing = []
            for p in preds:
                g = source.get(p.get("id"))
                if g is None:
                    missing.append(p.get("id")); continue
                m = evaluate(p.get("raw_output") or "", g, prompt=spec["prompt"])
                row = {
                    "model": model, "label": label, "set": set_name, "id": p["id"], "source": g.get("source", ""),
                    "chart_type": g.get("chart_type", ""), "parent_chart_id": g.get("parent_chart_id"),
                    "image_sha256": g.get("image_sha256"), "chart_id": g.get("chart_id"),
                    "prompt": spec["prompt"], "raw_output": p.get("raw_output") or "",
                    "output_tokens": p.get("output_tokens"), "truncated": bool(p.get("truncated")),
                    "answer_tag_valid": p.get("answer_tag_present", False), "answer_fallback": p.get("answer_fallback", False),
                    "expression_present": bool(p.get("expression_present")), "expression_complete": bool(p.get("expression_complete")),
                    "error": p.get("error"), **m,
                }
                rows.append(row)
            if missing:
                raise ValueError(f"{model} {set_name}: missing source ids {missing[:5]}")
            rows_by_model[model][set_name] = rows
            agg = aggregate(rows)
            summary_rows[(model, set_name)] = {**agg, "label": label, "missing_ids": missing, "n_predictions": len(preds), "pred_path": str(pred_path), "pred_sha256": sha(pred_path), "run_config": config}
            for r in rows:
                per_example.append({k: r.get(k) for k in ["model", "label", "set", "id", "source", "chart_type", "prompt", "answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_f1", "operation_type_accuracy", "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy", "execution_consistency", "format_validity", "expression_present", "expression_complete", "truncated", "output_tokens", "error"]})
            if kind == "d4":
                manifest["n_new_inference_actual"] = manifest.get("n_new_inference_actual", 0) + len(preds)
    for set_name, spec in SETS.items():
        manifest["sets"][set_name] = {"manifest": spec["manifest"], "manifest_sha256": sha(ROOT / spec["manifest"]), "source": spec["source"], "source_sha256": sha(ROOT / spec["source"]), "prompt": spec["prompt"], "n": spec["n"]}
    manifest["n_new_inference_actual"] = sum(len(rows_by_model[m][s]) for m, _, _, k in MODELS if k == "d4" for s in SETS)
    manifest["n_reused_predictions"] = sum(len(rows_by_model[m][s]) for m, _, _, k in MODELS if k == "d0" for s in SETS)
    (OUT / "eval_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    # metrics JSON
    metrics_json = {"schema": "v5_d4_metrics_v1", "models": {}}
    for model, label, ckpt_rel, kind in MODELS:
        metrics_json["models"][model] = {"label": label, "checkpoint": ckpt_rel, "reuse": kind == "d0", "sets": {s: summary_rows[(model, s)] for s in SETS}}
    (OUT / "metrics.json").write_text(json.dumps(metrics_json, ensure_ascii=False, indent=2) + "\n")
    # metrics CSV
    cols = ["model", "label", "val_overall", "val_human", "val_aug", "val_strict_overall", "val_parse_fail", "val_truncated", "val_expression_present", "nat37_native_correct", "nat37_native_accuracy", "nat37_native_strict", "nat37_native_expression_present", "nat37_p2_answer", "nat37_p2_evidence_f1", "nat37_p2_exec", "nat37_p2_consistency", "nat37_p2_expression_exact", "nat37_p2_format", "hfull_answer", "hfull_evidence_f1", "hfull_expression_exact", "hfull_exec", "hfull_consistency", "hfull_format"]
    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader()
        for model, label, _, _ in MODELS:
            v = summary_rows[(model, "val_native")]
            n37n = summary_rows[(model, "nat37_native")]
            n37p = summary_rows[(model, "nat37_p2")]
            hf = summary_rows[(model, "hfull_p2")]
            w.writerow({
                "model": model, "label": label,
                "val_overall": v["content_answer_accuracy"], "val_human": v["by_source"]["human"]["content_answer_accuracy"], "val_aug": v["by_source"]["augmented"]["content_answer_accuracy"],
                "val_strict_overall": v["strict_answer_accuracy"], "val_parse_fail": v["native_parse_fail"], "val_truncated": v["truncated"], "val_expression_present": v["expression_present_rate"],
                "nat37_native_correct": round(n37n["content_answer_accuracy"] * 37), "nat37_native_accuracy": n37n["content_answer_accuracy"], "nat37_native_strict": n37n["strict_answer_accuracy"], "nat37_native_expression_present": n37n["expression_present_rate"],
                "nat37_p2_answer": n37p["answer_accuracy"], "nat37_p2_evidence_f1": n37p["evidence_f1"], "nat37_p2_exec": n37p["execution_accuracy"], "nat37_p2_consistency": n37p["execution_consistency"], "nat37_p2_expression_exact": n37p["expression_exact_match"], "nat37_p2_format": n37p["format_validity"],
                "hfull_answer": hf["answer_accuracy"], "hfull_evidence_f1": hf["evidence_f1"], "hfull_expression_exact": hf["expression_exact_match"], "hfull_exec": hf["execution_accuracy"], "hfull_consistency": hf["execution_consistency"], "hfull_format": hf["format_validity"],
            })
    # per-example CSV
    pe_cols = ["model", "label", "set", "id", "source", "chart_type", "prompt", "answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_f1", "operation_type_accuracy", "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy", "execution_consistency", "format_validity", "expression_present", "expression_complete", "truncated", "output_tokens", "error"]
    with open(OUT / "per_example_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pe_cols, lineterminator="\n"); w.writeheader(); w.writerows(per_example)
    # expression rates
    expr_rows = []
    for model, label, _, _ in MODELS:
        for set_name, subset in [("val_native", "overall"), ("val_native", "human"), ("val_native", "augmented"), ("nat37_native", "overall"), ("nat37_p2", "overall"), ("hfull_p2", "overall")]:
            rows = rows_by_model[model][set_name]
            if subset != "overall":
                rows = [r for r in rows if r["source"] == subset]
            expr_rows.append({"model": model, "label": label, "set": set_name, "subset": subset, "n": len(rows), "expression_present_rate": sum(bool(r["expression_present"]) for r in rows) / len(rows), "expression_complete_rate": sum(bool(r["expression_complete"]) for r in rows) / len(rows), "expression_present_count": sum(bool(r["expression_present"]) for r in rows)})
    with open(OUT / "expression_rates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "label", "set", "subset", "n", "expression_present_rate", "expression_complete_rate", "expression_present_count"], lineterminator="\n"); w.writeheader(); w.writerows(expr_rows)
    # learning curve
    with open(OUT / "learning_curve.csv", "w", newline="") as f:
        cols_lc = ["arm", "step", "val_overall", "val_human", "val_aug", "nat37_native_correct", "nat37_p2_answer", "nat37_p2_evidence_f1", "nat37_p2_exec", "hfull_answer", "hfull_evidence_f1", "hfull_expression_exact", "hfull_exec", "human_native_expression_present", "nat37_native_expression_present"]
        w = csv.DictWriter(f, fieldnames=cols_lc, lineterminator="\n"); w.writeheader()
        for model, label, _, _ in MODELS:
            if model not in ("Mix216", "Mix432", "E8216", "E8432"): continue
            arm = "mix" if model.startswith("Mix") else "e8"; step = 216 if model.endswith("216") else 432
            v = summary_rows[(model, "val_native")]; n37n = summary_rows[(model, "nat37_native")]; n37p = summary_rows[(model, "nat37_p2")]; hf = summary_rows[(model, "hfull_p2")]
            w.writerow({"arm": arm, "step": step, "val_overall": v["content_answer_accuracy"], "val_human": v["by_source"]["human"]["content_answer_accuracy"], "val_aug": v["by_source"]["augmented"]["content_answer_accuracy"], "nat37_native_correct": round(n37n["content_answer_accuracy"] * 37), "nat37_p2_answer": n37p["answer_accuracy"], "nat37_p2_evidence_f1": n37p["evidence_f1"], "nat37_p2_exec": n37p["execution_accuracy"], "hfull_answer": hf["answer_accuracy"], "hfull_evidence_f1": hf["evidence_f1"], "hfull_expression_exact": hf["expression_exact_match"], "hfull_exec": hf["execution_accuracy"], "human_native_expression_present": v["by_source"]["human"]["expression_present_rate"], "nat37_native_expression_present": n37n["expression_present_rate"]})
    # paired comparisons
    metrics_for_pair = [
        ("val_native", "content_answer_accuracy", "overall"), ("val_native", "content_answer_accuracy", "human"), ("val_native", "content_answer_accuracy", "augmented"),
        ("val_native", "strict_answer_accuracy", "overall"), ("val_native", "expression_present", "human"), ("val_native", "expression_present", "overall"),
        ("nat37_native", "content_answer_accuracy", "overall"), ("nat37_native", "strict_answer_accuracy", "overall"), ("nat37_native", "expression_present", "overall"),
        ("nat37_p2", "answer_accuracy", "overall"), ("nat37_p2", "evidence_f1", "overall"), ("nat37_p2", "execution_accuracy", "overall"), ("nat37_p2", "execution_consistency", "overall"), ("nat37_p2", "expression_exact_match", "overall"),
        ("hfull_p2", "answer_accuracy", "overall"), ("hfull_p2", "evidence_f1", "overall"), ("hfull_p2", "expression_exact_match", "overall"), ("hfull_p2", "execution_accuracy", "overall"), ("hfull_p2", "execution_consistency", "overall"), ("hfull_p2", "format_validity", "overall"),
    ]
    pairs = [("E7_vs_Mix432", "E7", "Mix432"), ("Mix432_vs_E8432", "Mix432", "E8432"), ("E7_vs_E8432", "E7", "E8432"), ("E7_vs_Mix216", "E7", "Mix216"), ("Mix216_vs_Mix432", "Mix216", "Mix432"), ("E8216_vs_E8432", "E8216", "E8432")]
    paired = {}
    paired_rows = []
    for name, a, b in pairs:
        paired[name] = []
        for set_name, metric, subset in metrics_for_pair:
            st = paired_stats(rows_by_model, a, b, set_name, metric, None if subset == "overall" else subset)
            if st is None: continue
            st["comparison"] = name
            paired[name].append(st)
            paired_rows.append(st)
    with open(OUT / "paired_comparisons.json", "w") as f:
        json.dump(paired, f, ensure_ascii=False, indent=2)
    pcols = ["comparison", "set", "subset", "metric", "model_a", "model_b", "n", "n_clusters", "mean_a", "mean_b", "delta_pp", "ci95_low_pp", "ci95_high_pp"]
    with open(OUT / "paired_comparisons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pcols, lineterminator="\n"); w.writeheader()
        for r in paired_rows:
            w.writerow({k: r.get(k) for k in pcols})
    def get_pair(name, set_name, metric, subset="all"):
        return next(x for x in paired[name] if x["set"] == set_name and x["metric"] == metric and x["subset"] == subset)
    human = get_pair("Mix432_vs_E8432", "val_native", "content_answer_accuracy", "human")
    exec_mix = get_pair("Mix432_vs_E8432", "hfull_p2", "execution_accuracy")
    exec_e7 = get_pair("E7_vs_E8432", "hfull_p2", "execution_accuracy")
    criteria = {
        "schema": "v5_d4_success_criteria_v1",
        "fixed_criteria": {
            "e8_minus_mix_human_pp_min": 2.0,
            "e8_minus_mix_hfull_exec_pp_min": -2.0,
            "e8_minus_e7_hfull_exec_pp_min": -5.0,
            "nat37": "observe retention; no threshold",
            "unnecessary_expression_rate": "observe whether it decreases; no threshold",
        },
        "primary_checkpoint": "checkpoint-432",
        "results": {
            "e8_minus_mix_human": {**human, "criterion_passed": bool(human["delta_pp"] >= 2.0)},
            "e8_minus_mix_hfull_exec": {**exec_mix, "criterion_passed": bool(exec_mix["delta_pp"] >= -2.0)},
            "e8_minus_e7_hfull_exec": {**exec_e7, "criterion_passed": bool(exec_e7["delta_pp"] >= -5.0)},
        },
        "primary_success": bool(human["delta_pp"] >= 2.0 and exec_mix["delta_pp"] >= -2.0 and exec_e7["delta_pp"] >= -5.0),
    }
    (OUT / "success_criteria.json").write_text(json.dumps(criteria, ensure_ascii=False, indent=2) + "\n")
    # integrity + D0 reuse check
    d0 = {r["model"]: r for r in json.loads((ROOT / "v5/reports/d0_summary.json").read_text())["rows"]}
    d0_match = True
    for model in ["E5", "E6", "E7"]:
        v = summary_rows[(model, "val_native")]; n37n = summary_rows[(model, "nat37_native")]; n37p = summary_rows[(model, "nat37_p2")]; hf = summary_rows[(model, "hfull_p2")]
        checks = [
            abs(v["content_answer_accuracy"] - d0[model]["native_overall"]) < 1e-9,
            abs(v["by_source"]["human"]["content_answer_accuracy"] - d0[model]["native_human"]) < 1e-9,
            abs(v["by_source"]["augmented"]["content_answer_accuracy"] - d0[model]["native_augmented"]) < 1e-9,
            round(n37n["content_answer_accuracy"] * 37) == d0[model]["native37_correct"],
            abs(n37p["evidence_f1"] - d0[model]["p2_37_evidence_f1"]) < 1e-9,
            abs(n37p["execution_accuracy"] - d0[model]["p2_37_exec"]) < 1e-9,
            abs(hf["answer_accuracy"] - d0[model]["hfull_p2_answer"]) < 1e-9,
            abs(hf["evidence_f1"] - d0[model]["hfull_p2_evidence_f1"]) < 1e-9,
            abs(hf["execution_accuracy"] - d0[model]["hfull_p2_exec"]) < 1e-9,
        ]
        d0_match = d0_match and all(checks)
    integrity = {
        "schema": "v5_d4_integrity_v1",
        "n_new_inference": manifest["n_new_inference_actual"],
        "n_reused_predictions": manifest["n_reused_predictions"],
        "expected_new_inference": 2696,
        "all_model_sets_exact": all(summary_rows[(m, s)]["n_predictions"] == spec["n"] for m, _, _, _ in MODELS for s, spec in SETS.items()),
        "all_adapter_hashes_match": bool(adapter_ok),
        "all_manifest_hashes_match": bool(manifest_ok),
        "d0_reuse_predictions": [m for m, _, _, k in MODELS if k == "d0"],
        "d0_metrics_match": bool(d0_match),
        "prediction_errors": int(prediction_errors),
    }
    integrity["all_pass"] = bool(integrity["all_model_sets_exact"] and integrity["all_adapter_hashes_match"] and integrity["all_manifest_hashes_match"] and integrity["d0_metrics_match"] and integrity["prediction_errors"] == 0 and integrity["n_new_inference"] == 2696)
    (OUT / "d4_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    # markdown
    lines = ["# D4 core evaluation summary", "", "Prompt protocol and scoring follow v5/D0; E5/E6/E7 predictions are reused from D0, and the four D3 checkpoints are newly evaluated. No Clean Test or ChartQAPro Holdout was used.", "", f"New inference: {manifest['n_new_inference_actual']} (expected 2696); reused D0 predictions: {manifest['n_reused_predictions']}. D0 metric match: {integrity['d0_metrics_match']}.", "", "## Main metrics (all models; checkpoint-432 is the primary Mix/E8 comparison)", "", "| model | val Overall | val Human | val Aug | 37 Native | 37 P2 EvF1 | 37 P2 Exec | Hfull Answer | Hfull EvF1 | Hfull Expr | Hfull Exec | Human native Expr rate |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, label, _, _ in MODELS:
        v = summary_rows[(model, "val_native")]; n37n = summary_rows[(model, "nat37_native")]; n37p = summary_rows[(model, "nat37_p2")]; hf = summary_rows[(model, "hfull_p2")]
        lines.append(f"| {label} | {v['content_answer_accuracy']*100:.2f}% | {v['by_source']['human']['content_answer_accuracy']*100:.2f}% | {v['by_source']['augmented']['content_answer_accuracy']*100:.2f}% | {round(n37n['content_answer_accuracy']*37)}/37 | {n37p['evidence_f1']*100:.2f}% | {n37p['execution_accuracy']*100:.2f}% | {hf['answer_accuracy']*100:.2f}% | {hf['evidence_f1']*100:.2f}% | {hf['expression_exact_match']*100:.2f}% | {hf['execution_accuracy']*100:.2f}% | {v['by_source']['human']['expression_present_rate']*100:.2f}% |")
    lines += ["", "## Question 1: E7 vs Mix", "", "| metric | E7 | Mix-432 | Mix-432 minus E7 | 95% paired bootstrap CI |", "|---|---:|---:|---:|---:|"]
    for set_name, metric, subset in [("val_native", "content_answer_accuracy", "all"), ("val_native", "content_answer_accuracy", "human"), ("nat37_native", "content_answer_accuracy", "all"), ("hfull_p2", "execution_accuracy", "all"), ("hfull_p2", "evidence_f1", "all"), ("hfull_p2", "answer_accuracy", "all"), ("val_native", "expression_present", "human"), ("nat37_native", "expression_present", "all")]:
        x = get_pair("E7_vs_Mix432", set_name, metric, subset)
        label = f"{set_name} {subset} {metric}"
        lines.append(f"| {label} | {x['mean_a']*100:.2f}% | {x['mean_b']*100:.2f}% | {x['delta_pp']:+.2f} pp | [{x['ci95_low_pp']:+.2f}, {x['ci95_high_pp']:+.2f}] |")
    lines += ["", "## Question 2: Mix vs E8 (primary checkpoint-432)", "", "| criterion | Mix-432 | E8-432 | E8 minus Mix | 95% paired bootstrap CI | fixed criterion | result |", "|---|---:|---:|---:|---:|---|---|"]
    for name, x, crit, passed in [("Human Native", human, ">= +2 pp", criteria["results"]["e8_minus_mix_human"]["criterion_passed"]), ("Hfull P2 execution", exec_mix, ">= -2 pp", criteria["results"]["e8_minus_mix_hfull_exec"]["criterion_passed"]), ("Hfull P2 execution vs E7-150", exec_e7, ">= -5 pp (E8 vs E7)", criteria["results"]["e8_minus_e7_hfull_exec"]["criterion_passed"])]:
        a_label = f"{x['mean_a']*100:.2f}%"; b_label = f"{x['mean_b']*100:.2f}%"
        if name.endswith("vs E7-150"): a_label = f"{x['mean_a']*100:.2f}% (E7)"; b_label = f"{x['mean_b']*100:.2f}% (E8)"
        lines.append(f"| {name} | {a_label} | {b_label} | {x['delta_pp']:+.2f} pp | [{x['ci95_low_pp']:+.2f}, {x['ci95_high_pp']:+.2f}] | {crit} | {passed} |")
    lines += ["", f"Preset primary success criteria all met: **{criteria['primary_success']}**.", "", "## Question 3: arithmetic reasoning retention (E7 vs Mix vs E8)", "", "| model | Hfull P2 Answer | Hfull P2 EvF1 | Hfull P2 Expr | Hfull P2 Exec | Hfull P2 Consistency | 37 P2 Answer | 37 P2 EvF1 | 37 P2 Exec | 37 Native |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model in ["E7", "Mix432", "E8432"]:
        hf = summary_rows[(model, "hfull_p2")]; n37p = summary_rows[(model, "nat37_p2")]; n37n = summary_rows[(model, "nat37_native")]
        label = next(x[1] for x in MODELS if x[0] == model)
        lines.append(f"| {label} | {hf['answer_accuracy']*100:.2f}% | {hf['evidence_f1']*100:.2f}% | {hf['expression_exact_match']*100:.2f}% | {hf['execution_accuracy']*100:.2f}% | {hf['execution_consistency']*100:.2f}% | {n37p['answer_accuracy']*100:.2f}% | {n37p['evidence_f1']*100:.2f}% | {n37p['execution_accuracy']*100:.2f}% | {round(n37n['content_answer_accuracy']*37)}/37 |")
    lines += ["", "## Learning curve (checkpoint-216 vs checkpoint-432)", "", "| model | val Human | 37 Native | Hfull Answer | Hfull EvF1 | Hfull Expr | Hfull Exec | Human native Expr rate |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in ["Mix216", "Mix432", "E8216", "E8432"]:
        v = summary_rows[(model, "val_native")]; n37n = summary_rows[(model, "nat37_native")]; hf = summary_rows[(model, "hfull_p2")]
        label = next(x[1] for x in MODELS if x[0] == model)
        lines.append(f"| {label} | {v['by_source']['human']['content_answer_accuracy']*100:.2f}% | {round(n37n['content_answer_accuracy']*37)}/37 | {hf['answer_accuracy']*100:.2f}% | {hf['evidence_f1']*100:.2f}% | {hf['expression_exact_match']*100:.2f}% | {hf['execution_accuracy']*100:.2f}% | {v['by_source']['human']['expression_present_rate']*100:.2f}% |")
    lines += ["", "Expression generation rate is reported on natural questions under the Native prompt (and separately for 37 P2, where process tags are explicitly requested) in `expression_rates.csv`.", ""]
    (OUT / "d4_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"integrity": integrity, "criteria": criteria, "metrics": {m: {s: {"n": summary_rows[(m,s)]["n"], "val_human": summary_rows[(m,s)]["by_source"].get("human", {}).get("content_answer_accuracy") if s == "val_native" else None} for s in SETS} for m, _, _, _ in MODELS}}, ensure_ascii=False, indent=2)[:5000])


if __name__ == "__main__":
    main()
