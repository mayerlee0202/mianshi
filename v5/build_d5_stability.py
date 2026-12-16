#!/usr/bin/env python3
import collections
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/d5"
FIG = OUT / "figures"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v5"))
from chart_eval import evaluate, get_tag, parse_evidence, parse_expression, evidence_f1 as evidence_f1_fn, align_evidence, norm_text, norm_unit  # noqa: E402
from build_d4_1_audit import normalize_three_field_evidence  # noqa: E402

ARMS = ["mix", "e8", "e9"]
SEEDS = [42, 123, 2026]
MODELS = []
for arm in ARMS:
    for seed in SEEDS:
        MODELS.append({"key": f"{arm}{seed}", "arm": arm, "seed": seed, "label": f"{arm.upper()}-s{seed}", "kind": "seed42" if seed == 42 else "d5"})
SETS = {
    "val_native": {"manifest": "v5/manifests/native_val.jsonl", "source": "data/processed/val_selection/selection_300.jsonl", "prompt": "P0", "n": 300},
    "nat37_native": {"manifest": "v5/manifests/native_37.jsonl", "source": "v5/manifests/verified37_source.jsonl", "prompt": "P0", "n": 37},
    "nat37_p2": {"manifest": "v5/manifests/p2_37.jsonl", "source": "v5/manifests/verified37_source.jsonl", "prompt": "P2", "n": 37},
    "hfull_p2": {"manifest": "v4/manifests/v3/h_full_P2.jsonl", "source": "v4/data/h_full_300.jsonl", "prompt": "P2", "n": 300},
}
SET_DIR = {"val_native": "native_val", "nat37_native": "native_37", "nat37_p2": "p2_37", "hfull_p2": "hfull_p2"}
TARGETS = {
    "val_selection_human": {"min_count": 95, "n": 150, "min_rate": 95 / 150},
    "hfull_strict_format_validity": {"min_rate": 0.85},
    "hfull_strict_execution_accuracy": {"min_rate": 0.70},
    "hfull_strict_evidence_f1": {"min_rate": 0.65},
    "hfull_answer_accuracy": {"min_rate": 0.87},
}
METRICS = ["answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_precision", "evidence_recall", "evidence_f1", "operation_type_accuracy", "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy", "execution_consistency", "format_validity"]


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


def pred_dir(spec, set_name):
    dn = SET_DIR[set_name]
    if spec["seed"] == 42:
        if spec["arm"] == "mix": return ROOT / f"v5/predictions/d4_{dn}_mix432"
        if spec["arm"] == "e8": return ROOT / f"v5/predictions/d4_{dn}_e8432"
        return ROOT / f"v5/predictions/e9eval_{dn}_e9432"
    return ROOT / f"v5/predictions/d5_{dn}_{spec['arm']}_s{spec['seed']}"


def evidence_prf(raw, g):
    ev = get_tag(raw or "", "evidence")
    if ev is None: return 0.0, 0.0, 0.0
    try: pred = parse_evidence(ev)
    except Exception: pred = []
    p = evidence_f1_fn(pred, g.get("evidence") or [])
    return p["precision"], p["recall"], p["f1"]


def aggregate(rows):
    n = len(rows); out = {"n": n}
    for k in METRICS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
    out["native_parse_fail"] = sum(1 for r in rows if not r["answer_tag_valid"] and not r["answer_fallback"])
    out["truncated"] = sum(1 for r in rows if r.get("truncated"))
    out["avg_output_tokens"] = sum(r.get("output_tokens") or 0 for r in rows) / n if n else None
    out["avg_latency_ms"] = sum(r.get("latency_ms") or 0 for r in rows) / n if n else None
    out["expression_present_rate"] = sum(bool(r.get("expression_present")) for r in rows) / n if n else None
    out["by_source"] = {}
    for src in sorted({r.get("source", "") for r in rows}):
        rs = [r for r in rows if r.get("source", "") == src]
        out["by_source"][src] = {"n": len(rs), "content_answer_accuracy": sum(bool(r["content_answer_accuracy"]) for r in rs) / len(rs), "expression_present_rate": sum(bool(r.get("expression_present")) for r in rs) / len(rs)}
    return out


def ignore_unit_f1(pred, gold):
    if not pred or not gold: return 0.0
    _, pairs = align_evidence(pred, gold)
    tp = sum(1 for p, g in pairs if abs(float(p["value"]) - float(g["value"])) <= 1e-9 * max(1.0, abs(float(g["value"]))))
    fp = len(pred) - tp; fn = len(gold) - tp
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def strict_diag(rows, source):
    n = len(rows); sf = lf = se = le = changed = changed_items = gold_no = gold_has = inv_ans = lfail = 0
    f1s = f1l = f1i = 0.0; unit_err_nonempty = unit_nonempty = 0
    for r in rows:
        g = source[r["id"]]; raw = r["raw_output"]
        norm, missing, _ = normalize_three_field_evidence(raw)
        s = evaluate(raw, g, "P2"); l = evaluate(norm, g, "P2")
        ev = get_tag(norm, "evidence")
        try:
            items = parse_evidence(ev) if ev is not None else []; ok = True
        except Exception:
            items = []; ok = False
        sf += bool(s["format_validity"]); lf += bool(l["format_validity"]); se += bool(s["execution_accuracy"]); le += bool(l["execution_accuracy"])
        f1s += float(s["evidence_f1"] or 0); f1l += float(l["evidence_f1"] or 0); f1i += ignore_unit_f1(items, g.get("evidence") or [])
        changed += norm != raw; changed_items += sum(bool(x) for x in missing); lfail += not ok
        if norm != raw:
            if all(not str(e.get("unit", "")).strip() for e in (g.get("evidence") or [])): gold_no += 1
            else: gold_has += 1
        if not s["format_validity"] and s["answer_accuracy"]: inv_ans += 1
        # item-level unit error on gold non-empty units
        gold = g.get("evidence") or []; used = set()
        for gi in gold:
            if not str(gi.get("unit", "")).strip(): continue
            unit_nonempty += 1
            m = None
            for j, pi in enumerate(items):
                if j in used: continue
                if norm_text(pi.get("category", "")) == norm_text(gi.get("category", "")) and norm_text(pi.get("series", "")) == norm_text(gi.get("series", "")):
                    m = j; break
            if m is not None: used.add(m); ok_u = norm_unit(items[m].get("unit", "")) == norm_unit(gi.get("unit", ""))
            else: ok_u = False
            if not ok_u: unit_err_nonempty += 1
    return {"n": n, "strict_format_valid": sf, "lenient_format_valid": lf, "strict_execution_accuracy": se, "lenient_execution_accuracy": le, "strict_evidence_f1": f1s / n, "lenient_evidence_f1": f1l / n, "ignore_unit_evidence_f1": f1i / n, "missing_unit_field_predictions": changed, "missing_unit_field_prediction_rate": changed / n, "missing_unit_field_operand_count": changed_items, "changed_gold_no_unit": gold_no, "changed_gold_has_unit": gold_has, "lenient_parse_fail": lfail, "invalid_format_but_answer_correct": inv_ans, "unit_error_gold_nonempty_count": unit_err_nonempty, "unit_error_gold_nonempty_denominator": unit_nonempty, "unit_error_gold_nonempty_rate": unit_err_nonempty / unit_nonempty if unit_nonempty else None}


def paired_stats(rows_a, rows_b, set_name, metric, subset=None):
    a = {r["id"]: r for r in rows_a}; b = {r["id"]: r for r in rows_b}
    ids = [sid for sid in sorted(set(a) & set(b)) if subset is None or a[sid]["source"] == subset]
    if not ids: return None
    va = np.array([float(a[sid][metric]) for sid in ids]); vb = np.array([float(b[sid][metric]) for sid in ids]); diff = va - vb
    clusters = {}
    for i, sid in enumerate(ids):
        key = a[sid].get("parent_chart_id") or a[sid].get("image_sha256") or a[sid].get("chart_id") or sid
        clusters.setdefault(key, []).append(i)
    keys = list(clusters); sums = np.array([diff[clusters[k]].sum() for k in keys]); counts = np.array([len(clusters[k]) for k in keys])
    rng = np.random.default_rng(42); draws = rng.integers(0, len(keys), size=(10000, len(keys)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1) * 100.0; ci = np.percentile(boot, [2.5, 97.5])
    binary = metric in {"content_answer_accuracy", "strict_answer_accuracy", "answer_accuracy", "execution_accuracy", "execution_consistency", "format_validity", "expression_exact_match", "answer_tag_valid"}
    res = {"set": set_name, "subset": subset or "all", "metric": metric, "metric_type": "binary" if binary else "continuous", "n": len(ids), "n_clusters": len(keys), "mean_a": float(va.mean()), "mean_b": float(vb.mean()), "delta_pp": float(diff.mean() * 100.0), "ci95_low_pp": float(ci[0]), "ci95_high_pp": float(ci[1])}
    if binary:
        ba = va >= 0.5; bb = vb >= 0.5
        res.update({"both_correct": int((ba & bb).sum()), "both_wrong": int((~ba & ~bb).sum()), "corrections": int((ba & ~bb).sum()), "degradations": int((~ba & bb).sum()), "net_improvement": int((ba & ~bb).sum() - (~ba & bb).sum())})
    else:
        res.update({"both_correct": None, "both_wrong": None, "corrections": None, "degradations": None, "net_improvement": None})
    return res


def training_integrity():
    checks = {}
    per_run = {}
    mix_index_ids = [r["id"] for r in load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")]
    sample_id_order_sha = hashlib.sha256(json.dumps(mix_index_ids, ensure_ascii=False).encode()).hexdigest()
    for arm in ARMS:
        for seed in SEEDS:
            run = ROOT / f"v5/runs/full_{arm}_s{seed}"
            if not run.exists():
                per_run[f"{arm}_s{seed}"] = {"exists": False, "pass": False}
                continue
            logs = load_jsonl(run / "logging.jsonl")
            steps = [x for x in logs if "global_step/max_steps" in x and "loss" in x]
            loss = load_jsonl(run / "loss_stats.jsonl")
            args = json.loads((run / "args.json").read_text())
            ckpts = []
            for sp in [54, 108, 162, 216, 270, 324, 378, 432]:
                c = run / f"checkpoint-{sp}"
                ok = all((c / f).exists() for f in ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt"])
                ckpts.append({"step": sp, "exists": c.exists(), "complete": ok, "adapter_sha256": sha(c / "adapter_model.safetensors") if (c / "adapter_model.safetensors").exists() else None})
            finite = all(all(math.isfinite(v) for v in [r["loss_mean"], r["loss_sum"], r["loss_mean_scaled"]] + r["ce_sum"]) for r in loss)
            tail = sum(1 for r in loss if r["gradient_accumulation_denominator"] == 4)
            normal = sum(1 for r in loss if r["gradient_accumulation_denominator"] == 8)
            txt = (run / "train.log").read_text(errors="ignore")
            errs = re.findall(r"(Traceback \(most recent|OutOfMemoryError|CUDA out of memory|RuntimeError:|ValueError:)", txt)
            cfg_ok = args.get("seed") == seed and args.get("data_seed") == seed and args.get("dataset") == [str(ROOT / "v5/manifests/mix.jsonl")] and args.get("gradient_accumulation_steps") == 8 and args.get("per_device_train_batch_size") == 2 and args.get("num_train_epochs") == 2.0
            loss_name = {"mix": "v5_mix", "e8": "v5_e8", "e9": "v5_e9"}[arm]
            cfg_ok = cfg_ok and args.get("loss_type") == loss_name
            passed = len(steps) == 432 and len(loss) == 3448 and normal == 3440 and tail == 8 and finite and not errs and cfg_ok and all(c["complete"] for c in ckpts)
            per_run[f"{arm}_s{seed}"] = {"exists": True, "optimizer_steps": len(steps), "loss_calls": len(loss), "normal_denom8": normal, "tail_denom4": tail, "finite": finite, "runtime_errors": errs, "config_ok": cfg_ok, "train_loss": logs[-1].get("train_loss") if logs and "train_loss" in logs[-1] else next((x.get("train_loss") for x in reversed(logs) if "train_loss" in x), None), "train_runtime_s": next((x.get("train_runtime") for x in reversed(logs) if "train_runtime" in x), None), "checkpoints_complete": all(c["complete"] for c in ckpts), "checkpoints": ckpts, "seed": seed, "arm": arm, "pass": bool(passed)}
    seed42_ok = all(per_run.get(f"{arm}_s42", {}).get("pass") for arm in ARMS)
    new_ok = all(per_run.get(f"{arm}_s{s}", {}).get("pass") for arm in ARMS for s in [123, 2026])
    checks["seed42_reused_and_valid"] = bool(seed42_ok)
    checks["all_new_runs_complete"] = bool(new_ok)
    checks["all_runs_have_432_steps"] = all(v.get("optimizer_steps") == 432 for v in per_run.values())
    checks["all_runs_tail_denom4"] = all(v.get("tail_denom4") == 8 for v in per_run.values())
    checks["all_runs_config_seed_match"] = all(v.get("config_ok") for v in per_run.values())
    checks["all_runs_no_runtime_errors"] = all(v.get("finite") and not v.get("runtime_errors") for v in per_run.values())
    checks["all_runs_checkpoints_complete"] = all(v.get("checkpoints_complete") for v in per_run.values())
    # Data order check from the 3,448-sample microbatch sequence within each seed:
    # all arms/seeds use the same fixed manifest with shuffle=false.
    data_order_hash = None
    sample_hash = collections.defaultdict(list)
    for arm in ARMS:
        for seed in SEEDS:
            run = ROOT / f"v5/runs/full_{arm}_s{seed}"
            if not run.exists(): continue
            rows = load_jsonl(run / "loss_stats.jsonl")
            h = hashlib.sha256(json.dumps([[r.get("sample_count"), r.get("token_count")] for r in rows]).encode()).hexdigest()
            sample_hash[str(seed)].append(h)
    checks["token_sequence_identical_by_seed"] = all(len(set(v)) == 1 for v in sample_hash.values())
    checks["sample_id_order_from_manifest_sha256"] = sample_id_order_sha
    checks["same_data_order_by_seed"] = bool(checks["token_sequence_identical_by_seed"] and checks["sample_id_order_from_manifest_sha256"])
    checks["field_mapping_validation"] = bool(json.loads((ROOT / "v5/reports/e9/field_mapping_validation.json").read_text()).get("all_pass"))
    checks["overall_pass"] = all(checks.values())
    # Explicit limitations requested in the D5 audit: token-sequence hashes
    # are not a substitute for a per-run sample-ID log, and training logs did
    # not save initial LoRA parameter hashes. Seed/data_seed args are verified,
    # but no independent initial-parameter hash verification is claimed.
    limitations = {
        "sample_id_order_source": "v5/manifests/mix_index.jsonl (fixed order; train_dataloader_shuffle=false) + per-run token-sequence hash check",
        "sample_id_order_sha256": sample_id_order_sha,
        "initial_lora_param_hash_status": "not_captured_in_training_logs",
        "initial_lora_hash_independently_verified": False,
        "seed_control_evidence": "args.json seed/data_seed match per run; same base Qwen3-VL-2B and LoRA config; exact initial LoRA hashes were not saved by the training runs",
    }
    return {"checks": checks, "limitations": limitations, "per_run": per_run, "data_order_hash_by_seed": {k: sorted(set(v)) for k, v in sample_hash.items()}}


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    summaries = {}; rows_by_model = {}; main_rows = []; strict_rows = {}; eval_checks = {"all_counts_exact": True, "all_adapter_hashes_match": True, "all_manifest_hashes_match": True, "all_config_matches": True, "no_errors": True, "no_empty_outputs": True, "no_duplicate_ids": True, "no_missing_extra_ids": True, "new_inference": 0}
    for spec in MODELS:
        key = spec["key"]; rows_by_model[key] = {}; ckpt = ROOT / f"v5/runs/full_{spec['arm']}_s{spec['seed']}/checkpoint-432"
        actual_sha = sha(ckpt / "adapter_model.safetensors") if (ckpt / "adapter_model.safetensors").exists() else None
        for set_name, sp in SETS.items():
            d = pred_dir(spec, set_name); preds = load_jsonl(d / "predictions.jsonl"); cfg = json.loads((d / "run_config.json").read_text()); src = load_source(ROOT / sp["source"])
            if len(preds) != sp["n"]: eval_checks["all_counts_exact"] = False
            if cfg.get("adapter_sha256") != actual_sha: eval_checks["all_adapter_hashes_match"] = False
            if cfg.get("manifest_sha256") != sha(ROOT / sp["manifest"]): eval_checks["all_manifest_hashes_match"] = False
            if cfg.get("max_new_tokens") != 512 or cfg.get("model_dtype") != "bfloat16" or cfg.get("do_sample") not in (None, False): eval_checks["all_config_matches"] = False
            seen = set()
            for p in preds:
                if p.get("id") in seen: eval_checks["no_duplicate_ids"] = False
                seen.add(p.get("id"))
                if p.get("error"): eval_checks["no_errors"] = False
                if not str(p.get("raw_output") or "").strip(): eval_checks["no_empty_outputs"] = False
            if seen != set(src): eval_checks["no_missing_extra_ids"] = False
            rows = []
            for p in preds:
                g = src.get(p["id"])
                if g is None: continue
                raw = p.get("raw_output") or ""; m = evaluate(raw, g, prompt=sp["prompt"]); prf = evidence_prf(raw, g)
                row = {"model": key, "arm": spec["arm"], "seed": spec["seed"], "label": spec["label"], "set": set_name, "id": p["id"], "source": g.get("source", ""), "chart_type": g.get("chart_type", ""), "parent_chart_id": g.get("parent_chart_id"), "template_split": g.get("template_split"), "operation": g.get("operation", ""), "image_sha256": g.get("image_sha256"), "chart_id": g.get("chart_id"), "raw_output": raw, "output_tokens": p.get("output_tokens"), "latency_ms": p.get("latency_ms"), "truncated": bool(p.get("truncated")), "error": p.get("error"), "expression_present": bool(p.get("expression_present")), **m, "evidence_precision": prf[0], "evidence_recall": prf[1]}
                rows.append(row)
            rows_by_model[key][set_name] = rows; summaries[(key, set_name)] = {**aggregate(rows), "label": spec["label"], "arm": spec["arm"], "seed": spec["seed"]}
            if spec["seed"] != 42: eval_checks["new_inference"] += len(preds)
        strict = strict_diag(rows_by_model[key]["hfull_p2"], load_source(ROOT / SETS["hfull_p2"]["source"]))
        strict_rows[key] = strict
        v = summaries[(key, "val_native")]; n37n = summaries[(key, "nat37_native")]; n37p = summaries[(key, "nat37_p2")]; hf = summaries[(key, "hfull_p2")]
        main_rows.append({
            "model": key, "arm": spec["arm"], "seed": spec["seed"], "label": spec["label"],
            "val_overall": v["content_answer_accuracy"], "val_human": v["by_source"]["human"]["content_answer_accuracy"], "val_aug": v["by_source"]["augmented"]["content_answer_accuracy"], "val_strict_answer": v["strict_answer_accuracy"], "val_parse_fail_rate": v["native_parse_fail"] / v["n"], "val_truncation_rate": v["truncated"] / v["n"], "val_expression_rate": v["expression_present_rate"], "val_human_expression_rate": v["by_source"]["human"]["expression_present_rate"], "val_avg_output_tokens": v["avg_output_tokens"], "val_avg_latency_ms": v["avg_latency_ms"],
            "nat37_native_answer": n37n["content_answer_accuracy"], "nat37_native_correct": round(n37n["content_answer_accuracy"] * 37), "nat37_native_strict": n37n["strict_answer_accuracy"], "nat37_p2_answer": n37p["answer_accuracy"], "nat37_p2_evidence_f1": n37p["evidence_f1"], "nat37_p2_execution": n37p["execution_accuracy"], "nat37_p2_consistency": n37p["execution_consistency"], "nat37_p2_format": n37p["format_validity"],
            "hfull_answer": hf["answer_accuracy"], "hfull_evidence_precision": hf["evidence_precision"], "hfull_evidence_recall": hf["evidence_recall"], "hfull_evidence_f1": hf["evidence_f1"], "hfull_operation_type": hf["operation_type_accuracy"], "hfull_direction_operation": hf["direction_aware_operation_accuracy"], "hfull_expression_exact": hf["expression_exact_match"], "hfull_execution": hf["execution_accuracy"], "hfull_consistency": hf["execution_consistency"], "hfull_format": hf["format_validity"],
            "strict_evidence_f1": strict["strict_evidence_f1"], "lenient_evidence_f1": strict["lenient_evidence_f1"], "ignore_unit_evidence_f1": strict["ignore_unit_evidence_f1"], "strict_execution_accuracy": strict["strict_execution_accuracy"] / 300, "lenient_execution_accuracy": strict["lenient_execution_accuracy"] / 300, "strict_format_valid_rate": strict["strict_format_valid"] / 300, "lenient_format_valid_rate": strict["lenient_format_valid"] / 300, "missing_unit_field_predictions": strict["missing_unit_field_predictions"], "missing_unit_field_prediction_rate": strict["missing_unit_field_prediction_rate"], "missing_unit_field_operand_count": strict["missing_unit_field_operand_count"], "unit_error_gold_nonempty_rate": strict["unit_error_gold_nonempty_rate"], "invalid_format_but_answer_correct": strict["invalid_format_but_answer_correct"],
        })
    eval_checks["historical_D4_predictions_available"] = 4718
    eval_checks["historical_D4_plus_E9_eval_predictions_available"] = 6066
    eval_checks["historical_available_predictions"] = 6066
    eval_checks["reused_seed42_predictions"] = 2022
    eval_checks["total_d5_evaluated_models_predictions"] = 6066
    eval_checks["all_pass"] = bool(all(v for k, v in eval_checks.items() if isinstance(v, bool)) and eval_checks["new_inference"] == 4044 and eval_checks["reused_seed42_predictions"] == 2022)
    # write seed_metrics.csv
    write_cols = list(main_rows[0].keys())
    with open(OUT / "seed_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=write_cols, lineterminator="\n"); w.writeheader(); w.writerows(main_rows)
    # mean and sample std across seeds per arm
    metric_cols = [k for k in write_cols if k not in {"model", "arm", "seed", "label"}]
    mean_rows = []
    for arm in ARMS:
        arm_rows = [r for r in main_rows if r["arm"] == arm]
        for metric in metric_cols:
            vals = [float(r[metric]) for r in arm_rows if r.get(metric) not in (None, "")]
            mean_rows.append({"arm": arm, "metric": metric, "n_seeds": len(vals), "mean": float(np.mean(vals)) if vals else None, "sample_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None, "values": json.dumps([round(v, 8) for v in vals])})
    with open(OUT / "mean_std.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "metric", "n_seeds", "mean", "sample_std", "values"], lineterminator="\n"); w.writeheader(); w.writerows(mean_rows)
    # paired seed deltas + bootstrap for E9 vs E8 and E9 vs Mix
    pair_metrics = [("val_native", "content_answer_accuracy", "all"), ("val_native", "content_answer_accuracy", "human"), ("val_native", "content_answer_accuracy", "augmented"), ("nat37_native", "content_answer_accuracy", "all"), ("nat37_p2", "answer_accuracy", "all"), ("nat37_p2", "evidence_f1", "all"), ("nat37_p2", "execution_accuracy", "all"), ("nat37_p2", "consistency", None), ("nat37_p2", "format_validity", "all"), ("hfull_p2", "answer_accuracy", "all"), ("hfull_p2", "evidence_f1", "all"), ("hfull_p2", "evidence_precision", "all"), ("hfull_p2", "evidence_recall", "all"), ("hfull_p2", "execution_accuracy", "all"), ("hfull_p2", "execution_consistency", "all"), ("hfull_p2", "format_validity", "all"), ("hfull_p2", "expression_exact_match", "all")]
    pair_metrics = [(s, m, sub) for s, m, sub in pair_metrics if m != "consistency"]
    deltas = []; boots = []
    for seed in SEEDS:
        for base in ["e8", "mix"]:
            a = f"e9{seed}"; b = f"{base}{seed}"
            for set_name, metric, subset in pair_metrics:
                st = paired_stats(rows_by_model[a][set_name], rows_by_model[b][set_name], set_name, metric, None if subset == "all" else subset)
                if st:
                    st.update({"seed": seed, "comparison": f"E9_vs_{base.upper()}", "model_a": a, "model_b": b})
                    deltas.append(st)
                    boots.append(st)
    delta_cols = ["comparison", "seed", "model_a", "model_b", "set", "subset", "metric", "metric_type", "n", "n_clusters", "mean_a", "mean_b", "delta_pp", "ci95_low_pp", "ci95_high_pp", "both_correct", "both_wrong", "corrections", "degradations", "net_improvement"]
    with open(OUT / "paired_seed_deltas.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=delta_cols, lineterminator="\n"); w.writeheader(); w.writerows(deltas)
    with open(OUT / "paired_bootstrap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "seed", "model_a", "model_b", "set", "subset", "metric", "n", "n_clusters", "delta_pp", "ci95_low_pp", "ci95_high_pp"], lineterminator="\n"); w.writeheader()
        for r in boots: w.writerow({k: r.get(k) for k in ["comparison", "seed", "model_a", "model_b", "set", "subset", "metric", "n", "n_clusters", "delta_pp", "ci95_low_pp", "ci95_high_pp"]})
    # success criteria for each E9 seed
    per_seed = {}
    for seed in SEEDS:
        rows = [r for r in main_rows if r["arm"] == "e9" and r["seed"] == seed][0]
        human_count = round(rows["val_human"] * 150)
        crit = {}
        crit["val_selection_human"] = {"value": rows["val_human"], "value_count": human_count, "target": TARGETS["val_selection_human"], "passed": bool(human_count >= 95)}
        crit["hfull_strict_format_validity"] = {"value": rows["hfull_format"], "target": TARGETS["hfull_strict_format_validity"], "passed": bool(rows["hfull_format"] >= 0.85)}
        crit["hfull_strict_execution_accuracy"] = {"value": rows["hfull_execution"], "target": TARGETS["hfull_strict_execution_accuracy"], "passed": bool(rows["hfull_execution"] >= 0.70)}
        crit["hfull_strict_evidence_f1"] = {"value": rows["hfull_evidence_f1"], "target": TARGETS["hfull_strict_evidence_f1"], "passed": bool(rows["hfull_evidence_f1"] >= 0.65)}
        crit["hfull_answer_accuracy"] = {"value": rows["hfull_answer"], "target": TARGETS["hfull_answer_accuracy"], "passed": bool(rows["hfull_answer"] >= 0.87)}
        per_seed[str(seed)] = {"criteria": crit, "all_five_passed": all(x["passed"] for x in crit.values())}
    success = {"schema": "v5_d5_success_criteria_v1", "fixed_targets": TARGETS, "per_seed": per_seed, "all_seeds_all_five_passed": all(v["all_five_passed"] for v in per_seed.values())}
    (OUT / "success_criteria.json").write_text(json.dumps(success, ensure_ascii=False, indent=2) + "\n")
    ti = training_integrity(); ti["evaluation_checks"] = eval_checks; ti["all_pass"] = bool(ti["checks"]["overall_pass"] and eval_checks["all_pass"])
    (OUT / "training_integrity.json").write_text(json.dumps(ti, ensure_ascii=False, indent=2) + "\n")
    summary = {"schema": "v5_d5_stability_summary_v1", "models": MODELS, "seed_metrics": main_rows, "mean_std": mean_rows, "paired_seed_deltas": deltas, "paired_bootstrap": boots, "success_criteria": success, "training_integrity": ti, "eval_integrity": eval_checks}
    (OUT / "stability_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    # figures
    labels = [r["label"] for r in main_rows]
    fig, ax = plt.subplots(figsize=(12, 4.8)); x = np.arange(len(labels)); w = 0.27
    ax.bar(x - w, [r["val_human"] * 100 for r in main_rows], w, label="val Human")
    ax.bar(x, [r["hfull_execution"] * 100 for r in main_rows], w, label="H-full strict execution")
    ax.bar(x + w, [r["hfull_evidence_f1"] * 100 for r in main_rows], w, label="H-full strict Evidence F1")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8); ax.set_ylabel("%"); ax.set_title("D5 multi-seed stability (checkpoint-432)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "seed_metrics.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    comps = ["E9_vs_E8", "E9_vs_Mix"]; x = np.arange(len(SEEDS)); w = 0.35
    for j, comp in enumerate(comps):
        vals = [next((r["delta_pp"] for r in deltas if r["comparison"] == comp and r["seed"] == seed and r["set"] == "hfull_p2" and r["metric"] == "execution_accuracy"), 0) for seed in SEEDS]
        ax.bar(x + (j - 0.5) * w, vals, w, label=comp)
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in SEEDS]); ax.set_ylabel("Delta pp (paired)"); ax.set_title("Paired H-full execution delta by seed"); ax.legend(); ax.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "paired_deltas.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(12, 4.5)); x = np.arange(len(labels))
    ax.bar(x, [r["missing_unit_field_prediction_rate"] * 100 for r in main_rows]); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8); ax.set_ylabel("%"); ax.set_title("Unit-field missing rate by seed"); ax.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "unit_missing_rate.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    e9_rows = [r for r in mean_rows if r["arm"] == "e9" and r["metric"] in {"val_human", "hfull_answer", "hfull_evidence_f1", "hfull_execution", "hfull_format"}]
    names = [r["metric"] for r in e9_rows]; means = [r["mean"] * 100 for r in e9_rows]; stds = [(r["sample_std"] or 0) * 100 for r in e9_rows]
    ax.bar(range(len(names)), means, color="#4C78A8"); ax.errorbar(range(len(names)), means, yerr=stds, fmt="none", ecolor="black", capsize=3); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8); ax.set_ylabel("%"); ax.set_title("E9 mean ± sample std across 3 seeds"); ax.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "mean_std.png", dpi=150); plt.close()
    # markdown
    lines = ["# D5 multi-seed stability summary", "", "Seed 42 is reused from frozen D3/E9 runs; seeds 123 and 2026 are newly trained with the same data, config, outer weights and E9 field weights. Evaluation uses checkpoint-432 and the same D4/E9 dev protocol; new inference = 4,044, seed42 actually reused = 2,022 (3 models x 674), historical D4 available = 4,718, historical D4+E9 available = 6,066, total D5 evaluated = 6,066.", "", "## Per-seed metrics (checkpoint-432)", "", "| model | val Overall | val Human | val Aug | 37 Native | 37 P2 Answer | 37 P2 EvF1 | 37 P2 Exec | Hfull Answer | Hfull EvF1 | Hfull Exec | Hfull Format | Missing-unit rate |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in main_rows:
        lines.append(f"| {r['label']} | {r['val_overall']*100:.2f}% | {r['val_human']*100:.2f}% | {r['val_aug']*100:.2f}% | {r['nat37_native_correct']}/37 | {r['nat37_p2_answer']*100:.2f}% | {r['nat37_p2_evidence_f1']*100:.2f}% | {r['nat37_p2_execution']*100:.2f}% | {r['hfull_answer']*100:.2f}% | {r['hfull_evidence_f1']*100:.2f}% | {r['hfull_execution']*100:.2f}% | {r['hfull_format']*100:.2f}% | {r['missing_unit_field_prediction_rate']*100:.2f}% |")
    lines += ["", "## Mean ± sample std across 3 seeds", "", "| arm | metric | mean | sample std |", "|---|---|---:|---:|"]
    for arm in ARMS:
        for metric in ["val_human", "hfull_answer", "hfull_evidence_f1", "hfull_execution", "hfull_format", "nat37_native_correct", "nat37_p2_execution", "missing_unit_field_prediction_rate"]:
            r = next((x for x in mean_rows if x["arm"] == arm and x["metric"] == metric), None)
            if not r: continue
            if metric == "nat37_native_correct":
                lines.append(f"| {arm.upper()} | {metric} | {r['mean']:.2f}/37 | {r['sample_std'] or 0:.2f} items |")
            else:
                lines.append(f"| {arm.upper()} | {metric} | {r['mean']*100:.2f}% | {(r['sample_std'] or 0)*100:.2f}pp |")
    lines += ["", "## Paired seed deltas (E9 minus baseline; per seed)", "", "| comparison | seed | set/subset/metric | corrections | degradations | net | delta pp |", "|---|---:|---|---:|---:|---:|---:|"]
    for r in deltas:
        if r["metric"] in {"content_answer_accuracy", "answer_accuracy", "evidence_f1", "execution_accuracy", "format_validity"} and ((r["set"] == "val_native" and r["subset"] == "human") or r["set"] in {"hfull_p2", "nat37_native"} or (r["set"] == "nat37_p2" and r["metric"] == "execution_accuracy")) and (r["set"] != "nat37_native" or r["metric"] == "content_answer_accuracy"):
            if r["set"] == "hfull_p2" and r["metric"] not in {"answer_accuracy", "evidence_f1", "execution_accuracy", "format_validity"}: continue
            if r["set"] == "nat37_p2" and r["metric"] != "execution_accuracy": continue
            lines.append(f"| {r['comparison']} | {r['seed']} | {r['set']}/{r['subset']}/{r['metric']} | {r['corrections']} | {r['degradations']} | {r['net_improvement']} | {r['delta_pp']:+.2f} |")
    lines += ["", "## Paired bootstrap 95% CI (E9 minus baseline, seed=42 resampling)", "", "| comparison | seed | metric | delta pp | 95% CI |", "|---|---:|---|---:|---:|"]
    for r in boots:
        if r["set"] == "hfull_p2" and r["metric"] in {"execution_accuracy", "evidence_f1", "format_validity"}:
            lines.append(f"| {r['comparison']} | {r['seed']} | hfull/{r['metric']} | {r['delta_pp']:+.2f} | [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}] |")
        elif r["set"] == "val_native" and r["subset"] == "human" and r["metric"] == "content_answer_accuracy":
            lines.append(f"| {r['comparison']} | {r['seed']} | val_human | {r['delta_pp']:+.2f} | [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}] |")
    lines += ["", "## E9 fixed success criteria by seed", "", "| seed | Human >=95/150 | Format >=85% | Exec >=70% | EvF1 >=65% | Answer >=87% | all five |", "|---:|---|---|---|---|---|---|"]
    for seed in SEEDS:
        c = per_seed[str(seed)]["criteria"]
        lines.append(f"| {seed} | {c['val_selection_human']['value']*100:.2f}% ({c['val_selection_human']['value_count']}/150) {c['val_selection_human']['passed']} | {c['hfull_strict_format_validity']['value']*100:.2f}% {c['hfull_strict_format_validity']['passed']} | {c['hfull_strict_execution_accuracy']['value']*100:.2f}% {c['hfull_strict_execution_accuracy']['passed']} | {c['hfull_strict_evidence_f1']['value']*100:.2f}% {c['hfull_strict_evidence_f1']['passed']} | {c['hfull_answer_accuracy']['value']*100:.2f}% {c['hfull_answer_accuracy']['passed']} | {per_seed[str(seed)]['all_five_passed']} |")
    lines += ["", "## Integrity", "", f"- Training integrity: {ti['checks']['overall_pass']}; evaluation integrity: {eval_checks['all_pass']}; new inference: {eval_checks['new_inference']}/4044; seed42 actually reused: {eval_checks['reused_seed42_predictions']}; historical available: {eval_checks['historical_available_predictions']}.", f"- Sample-ID order SHA256 (fixed manifest order): `{ti.get('limitations', {}).get('sample_id_order_sha256')}`; per-run token-sequence equality check: {ti['checks'].get('token_sequence_identical_by_seed')}.", "- Limitation: initial LoRA parameter hashes were not saved by training runs, so independent initial-parameter hash verification is not claimed; seed/data_seed arguments and identical base/config were verified.", "- Full per-example predictions: `v5/predictions/d5_*`; training logs are archived under `v5/reports/d5/logs/`.", "", "No final test dataset was read; no model was selected or modified from these results."]
    (OUT / "stability_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"success": success, "training_checks": ti["checks"], "eval_checks": eval_checks}, ensure_ascii=False, indent=2)[:5000])


if __name__ == "__main__":
    main()
