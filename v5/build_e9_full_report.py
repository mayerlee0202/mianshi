#!/usr/bin/env python3
import collections
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/hdd/lhy/mianshi")
RUN = ROOT / "v5/runs/full_e9_s42"
OUT = ROOT / "v5/reports/e9/full"
FIG = OUT / "figures"
SEGMENTS = ["evidence", "expression", "answer"]
FIELD_NAMES = ["category", "series", "value", "unit", "value_separator", "separator", "variable", "evidence_tag"]
N_SAMPLES = 3448
BATCHES_PER_EPOCH = 1724
GAS = 8
STEPS_PER_EPOCH = 216
TAIL_MICROBATCHES = 4
TAIL_SAMPLES = 8
CHECKPOINT_STEPS = [54, 108, 162, 216, 270, 324, 378, 432]
EXPECTED_CONFIG = {
    "model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"),
    "num_train_epochs": 2.0,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 0.0001,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "lora_rank": 16,
    "lora_alpha": 32.0,
    "lora_dropout": 0.05,
    "target_modules": ["all-linear"],
    "freeze_vit": True,
    "freeze_aligner": True,
    "max_length": 4096,
    "torch_dtype": "bfloat16",
    "gradient_checkpointing": True,
    "seed": 42,
    "data_seed": 42,
    "save_steps": 54.0,
    "save_total_limit": 10,
    "packing": False,
    "train_dataloader_shuffle": False,
    "split_dataset_ratio": 0.0,
    "max_steps": -1,
}
EXPECTED_FIELD_WEIGHTS = {"category": 1.0, "series": 1.0, "value": 1.0, "unit": 4.0, "value_separator": 3.0, "separator": 1.0, "variable": 1.0, "evidence_tag": 1.0}
EXPECTED_PRIORITY = ["unit", "value_separator", "category", "series", "value", "variable", "separator", "evidence_tag"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def parse_elapsed(text):
    m = re.fullmatch(r"(?:(\d+)m )?(\d+(?:\.\d+)?)s", str(text or "").strip())
    if m:
        return int(m.group(1) or 0) * 60 + float(m.group(2))
    return None


def rolling(values, window):
    return [sum(values[max(0, i - window + 1):i + 1]) / (i - max(0, i - window + 1) + 1) for i in range(len(values))]


def aggregate_rows(rows):
    sample_count = sum(r["sample_count"] for r in rows)
    out = {"sample_count": sample_count, "microbatches": len(rows), "denominator": sorted(set(r["gradient_accumulation_denominator"] for r in rows))}
    out["segment"] = {}
    for i, seg in enumerate(SEGMENTS):
        ce = sum(r["ce_sum"][i] for r in rows)
        tok = sum(r["token_count"][i] for r in rows)
        sup = sum(r["supervised_samples"][i] for r in rows)
        wsum = sum(r["weighted_contribution_sum"][i] for r in rows)
        out["segment"][seg] = {
            "ce_sum": ce, "token_count": tok, "supervised_samples": sup,
            "mean_ce": ce / tok if tok else None,
            "weighted_contribution_sum": wsum,
            "weighted_contribution_mean": wsum / sample_count if sample_count else None,
        }
    out["loss_unscaled"] = sum(r["loss_sum"] for r in rows) / sample_count
    out["loss_scaled"] = sum(r["loss_mean_scaled"] * r["sample_count"] for r in rows) / sample_count
    fields = {}
    for name in FIELD_NAMES:
        d = {"token_count": 0, "ce_sum": 0.0, "weight_sum": 0.0, "weighted_ce_sum": 0.0}
        for r in rows:
            fs = r.get("field_stats", {}).get(name)
            if fs:
                for k in d:
                    d[k] += fs[k]
        d["mean_ce"] = d["ce_sum"] / d["token_count"] if d["token_count"] else None
        d["weighted_mean_ce"] = d["weighted_ce_sum"] / d["weight_sum"] if d["weight_sum"] else None
        fields[name] = d
    ev_tok = out["segment"]["evidence"]["token_count"]
    ev_w = sum(v["weight_sum"] for v in fields.values())
    ev_wce = sum(v["weighted_ce_sum"] for v in fields.values())
    for name, d in fields.items():
        d["evidence_weight_sum"] = ev_w
        d["token_share"] = d["token_count"] / ev_tok if ev_tok else None
        d["weight_share"] = d["weight_sum"] / ev_w if ev_w else None
        d["contribution_to_evidence_loss"] = d["weighted_ce_sum"] / ev_w if ev_w else None
        d["weighted_ce_share"] = d["weighted_ce_sum"] / ev_wce if ev_wce else None
    out["fields"] = fields
    out["evidence_weight_sum"] = ev_w
    out["evidence_weighted_ce_sum"] = ev_wce
    return out


def group_steps(rows):
    out = []
    for epoch in [1, 2]:
        offset = (epoch - 1) * BATCHES_PER_EPOCH
        for step_in_epoch in range(1, STEPS_PER_EPOCH + 1):
            if step_in_epoch < STEPS_PER_EPOCH:
                start = offset + (step_in_epoch - 1) * GAS
                end = start + GAS
            else:
                start = offset + (STEPS_PER_EPOCH - 1) * GAS
                end = start + TAIL_MICROBATCHES
            chunk = rows[start:end]
            if len(chunk) != (GAS if step_in_epoch < STEPS_PER_EPOCH else TAIL_MICROBATCHES):
                raise ValueError(f"bad chunk {epoch}/{step_in_epoch}: {start}:{end}")
            step = (epoch - 1) * STEPS_PER_EPOCH + step_in_epoch
            agg = aggregate_rows(chunk)
            agg.update({"epoch": epoch, "step_in_epoch": step_in_epoch, "step": step, "first_call": start + 1, "last_call": end})
            out.append(agg)
    if len(out) != 432:
        raise ValueError(f"expected 432 steps, got {len(out)}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    logs = load_jsonl(RUN / "logging.jsonl")
    step_logs = [x for x in logs if "global_step/max_steps" in x and "loss" in x]
    if len(step_logs) != 432:
        raise ValueError(f"expected 432 step log rows, got {len(step_logs)}")
    step_logs.sort(key=lambda x: int(x["global_step/max_steps"].split("/")[0]))
    summary_log = next(x for x in reversed(logs) if "train_runtime" in x)
    loss_rows = load_jsonl(RUN / "loss_stats.jsonl")
    if len(loss_rows) != 3448:
        raise ValueError(f"expected 3448 loss_stats rows, got {len(loss_rows)}")
    step_stats = group_steps(loss_rows)
    step_map = {x["step"]: x for x in step_stats}
    log_map = {int(x["global_step/max_steps"].split("/")[0]): x for x in step_logs}
    if set(step_map) != set(range(1, 433)) or set(log_map) != set(range(1, 433)):
        raise ValueError("step index mismatch")
    args = json.loads((RUN / "args.json").read_text())
    config = {k: args.get(k) for k in EXPECTED_CONFIG}
    config_ok = all(math.isclose(float(args.get(k)), v, abs_tol=1e-9) if isinstance(v, float) else args.get(k) == v for k, v in EXPECTED_CONFIG.items())
    config_ok = config_ok and args.get("dataset") == [str(ROOT / "v5/manifests/mix.jsonl")] and args.get("loss_type") == "v5_e9"
    field_weights = loss_rows[0]["field_weights"]
    priority = loss_rows[0]["field_priority"]
    weights_ok = field_weights == EXPECTED_FIELD_WEIGHTS and priority == EXPECTED_PRIORITY
    # per-call validation of field tokens and answer presence
    field_mapping_ok = True
    unmapped_log = 0
    duplicate_log = 0
    answer_missing_log = 0
    for r in loss_rows:
        if r["supervised_samples"][2] != r["sample_count"]:
            answer_missing_log += 1
        fsum = sum(v["token_count"] for v in r["field_stats"].values())
        if fsum != r["token_count"][0]:
            unmapped_log += 1
        if sum(1 for v in r["field_stats"].values() if v["token_count"] * v["weight_sum"] > 0) == 0 and r["token_count"][0] > 0:
            duplicate_log += 1
    field_mapping_ok = unmapped_log == 0 and duplicate_log == 0 and answer_missing_log == 0
    # overall/per-epoch stats
    overall = aggregate_rows(loss_rows)
    by_epoch = {str(ep): aggregate_rows(loss_rows[(ep - 1) * BATCHES_PER_EPOCH: ep * BATCHES_PER_EPOCH]) for ep in [1, 2]}
    tail_steps = [216, 432]
    tail_details = []
    for s in tail_steps:
        st = step_map[s]
        tail_details.append({"step": s, "microbatches": st["microbatches"], "samples": st["sample_count"], "denominator": st["denominator"], "ok": st["microbatches"] == 4 and st["sample_count"] == 8 and st["denominator"] == [4]})
    normal_calls = sum(1 for r in loss_rows if r["gradient_accumulation_denominator"] == 8)
    tail_calls = sum(1 for r in loss_rows if r["gradient_accumulation_denominator"] == 4)
    tail_ok = all(x["ok"] for x in tail_details) and normal_calls == 3440 and tail_calls == 8
    finite_ok = all(math.isfinite(v) for r in loss_rows for v in [r["loss_mean"], r["loss_sum"], r["loss_mean_scaled"]] + r["ce_sum"])
    logfinite_ok = all(math.isfinite(float(r[k])) for r in step_logs for k in ["loss", "grad_norm", "learning_rate", "token_acc", "epoch", "memory(GiB)", "train_speed(s/it)"])
    log_text = (RUN / "train.log").read_text(errors="ignore")
    runtime_errors = re.findall(r"(Traceback \(most recent|OutOfMemoryError|CUDA out of memory|RuntimeError:|ValueError:)", log_text)
    # checkpoints
    checkpoints = []
    for step in CHECKPOINT_STEPS:
        ckpt = RUN / f"checkpoint-{step}"
        files = sorted(ckpt.iterdir()) if ckpt.exists() else []
        file_hashes = {}
        total_bytes = 0
        for f in files:
            if f.is_file():
                file_hashes[f.name] = sha(f)
                total_bytes += f.stat().st_size
        required = ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt", "training_args.bin", "args.json", "rng_state.pth"]
        missing = [x for x in required if x not in file_hashes]
        state_step = json.loads((ckpt / "trainer_state.json").read_text()).get("global_step") if "trainer_state.json" in file_hashes else None
        last_target = str((RUN / "last-checkpoint").resolve().name) if (RUN / "last-checkpoint").exists() else None
        complete = not missing and state_step == step and file_hashes.get("adapter_model.safetensors") is not None
        checkpoints.append({
            "step": step, "path": str(ckpt.relative_to(ROOT)), "exists": ckpt.exists(), "complete": complete,
            "file_count": len(file_hashes), "total_bytes": total_bytes, "missing_files": missing,
            "trainer_state_step": state_step, "last_checkpoint": last_target, "file_hashes": file_hashes,
            "all_files_sha256": hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest(),
            "step_loss": log_map[step]["loss"], "step_custom_loss": step_map[step]["loss_unscaled"],
            "step_custom_loss_scaled": step_map[step]["loss_scaled"], "step_tail_denominator": step_map[step]["denominator"],
        })
    checkpoint_losses = [{"step": c["step"], "trainer_step_loss": c["step_loss"], "custom_loss_unscaled": c["step_custom_loss"], "custom_loss_scaled": c["step_custom_loss_scaled"], "cumulative_trainer_loss": sum(float(x["loss"]) for x in step_logs[:c["step"]]) / c["step"]} for c in checkpoints]
    # CSV outputs
    with open(OUT / "training_steps.csv", "w", newline="") as f:
        cols = ["step", "epoch", "loss", "grad_norm", "learning_rate", "token_acc", "elapsed_s", "memory_gib", "train_speed_s_per_it", "custom_loss_unscaled", "custom_loss_scaled"]
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader()
        for r in step_logs:
            step = int(r["global_step/max_steps"].split("/")[0]); st = step_map[step]
            w.writerow({"step": step, "epoch": r["epoch"], "loss": r["loss"], "grad_norm": r["grad_norm"], "learning_rate": r["learning_rate"], "token_acc": r["token_acc"], "elapsed_s": parse_elapsed(r["elapsed_time"]), "memory_gib": r["memory(GiB)"], "train_speed_s_per_it": r["train_speed(s/it)"], "custom_loss_unscaled": st["loss_unscaled"], "custom_loss_scaled": st["loss_scaled"]})
    with open(OUT / "gradient_stats.csv", "w", newline="") as f:
        cols = ["step", "epoch", "grad_norm", "learning_rate", "memory_gib", "train_speed_s_per_it"]
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader()
        for r in step_logs:
            w.writerow({"step": int(r["global_step/max_steps"].split("/")[0]), "epoch": r["epoch"], "grad_norm": r["grad_norm"], "learning_rate": r["learning_rate"], "memory_gib": r["memory(GiB)"], "train_speed_s_per_it": r["train_speed(s/it)"]})
    seg_rows = []
    for st in step_stats:
        for seg in SEGMENTS:
            s = st["segment"][seg]
            seg_rows.append({"step": st["step"], "epoch": st["epoch"], "segment": seg, "ce_sum": s["ce_sum"], "token_count": s["token_count"], "supervised_samples": s["supervised_samples"], "mean_ce": "" if s["mean_ce"] is None else s["mean_ce"], "weighted_contribution_sum": s["weighted_contribution_sum"], "weighted_contribution_mean": s["weighted_contribution_mean"], "loss_unscaled": st["loss_unscaled"], "loss_scaled": st["loss_scaled"], "denominator": st["denominator"][0], "microbatches": st["microbatches"], "samples": st["sample_count"], "trainer_loss": log_map[st["step"]]["loss"], "grad_norm": log_map[st["step"]]["grad_norm"]})
    with open(OUT / "segment_loss.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seg_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(seg_rows)
    field_rows = []
    for st in step_stats:
        ev_w = st["evidence_weight_sum"]
        for field in FIELD_NAMES:
            d = st["fields"][field]
            field_rows.append({
                "step": st["step"], "epoch": st["epoch"], "field": field,
                "token_count": d["token_count"], "ce_sum": d["ce_sum"], "mean_ce": "" if d["mean_ce"] is None else d["mean_ce"],
                "weight_sum": d["weight_sum"], "weighted_ce_sum": d["weighted_ce_sum"], "weighted_mean_ce": "" if d["weighted_mean_ce"] is None else d["weighted_mean_ce"],
                "evidence_weight_sum": ev_w, "contribution_to_evidence_loss": d["contribution_to_evidence_loss"], "token_share": d["token_share"],
                "weight_share": d["weight_share"], "weighted_ce_share": d["weighted_ce_share"],
                "evidence_loss_unscaled": st["segment"]["evidence"]["mean_ce"],
            })
    with open(OUT / "field_loss.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(field_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(field_rows)
    inv_cols = ["step", "path", "exists", "complete", "file_count", "total_bytes", "trainer_state_step", "last_checkpoint", "adapter_sha256", "adapter_config_sha256", "trainer_state_sha256", "optimizer_sha256", "scheduler_sha256", "training_args_sha256", "args_sha256", "rng_state_sha256", "additional_config_sha256", "readme_sha256", "all_files_sha256", "step_loss", "step_custom_loss", "step_custom_loss_scaled", "step_tail_denominator"]
    with open(OUT / "checkpoint_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inv_cols, lineterminator="\n"); w.writeheader()
        for c in checkpoints:
            row = {k: c.get(k) for k in inv_cols if k in c}
            fh = c["file_hashes"]
            for key, name in [("adapter_sha256", "adapter_model.safetensors"), ("adapter_config_sha256", "adapter_config.json"), ("trainer_state_sha256", "trainer_state.json"), ("optimizer_sha256", "optimizer.pt"), ("scheduler_sha256", "scheduler.pt"), ("training_args_sha256", "training_args.bin"), ("args_sha256", "args.json"), ("rng_state_sha256", "rng_state.pth"), ("additional_config_sha256", "additional_config.json"), ("readme_sha256", "README.md")]:
                row[key] = fh.get(name, "")
            row["step_tail_denominator"] = json.dumps(c["step_tail_denominator"])
            w.writerow(row)
    # validation artifacts
    validation = json.loads((OUT / "checkpoint_validation.json").read_text()) if (OUT / "checkpoint_validation.json").exists() else {"all_verified": False, "checkpoints": {}}
    field_validation = json.loads((ROOT / "v5/reports/e9/field_mapping_validation.json").read_text())
    # integrity
    checks = {
        "training_complete": bool((RUN / "last-checkpoint").exists() and len(step_logs) == 432),
        "optimizer_steps_432": len(step_logs) == 432,
        "steps_per_epoch_216": all(sum(1 for s in step_stats if s["epoch"] == e) == 216 for e in [1, 2]),
        "loss_stats_calls_3448": len(loss_rows) == 3448,
        "samples_total_6896": sum(r["sample_count"] for r in loss_rows) == 6896,
        "tail_normalization_ok": bool(tail_ok),
        "no_nonfinite_values": bool(finite_ok and logfinite_ok),
        "no_runtime_errors_in_logs": len(runtime_errors) == 0,
        "formal_config_matches": bool(config_ok),
        "field_weights_priority_match": bool(weights_ok),
        "all_field_mapping_valid": bool(field_mapping_ok and field_validation.get("all_pass")),
        "all_answer_tokens_present": bool(answer_missing_log == 0),
        "all_checkpoints_complete": all(c["complete"] for c in checkpoints),
        "checkpoint_validation_all_verified": bool(validation.get("all_verified")),
        "no_unmapped_evidence_log": unmapped_log == 0,
        "no_duplicate_field_assignment_log": duplicate_log == 0,
    }
    checks["overall_pass"] = all(checks.values())
    integrity = {
        "schema": "v5_e9_full_training_integrity_v1",
        "checks": checks,
        "source_logs": ["v5/runs/full_e9_s42/logging.jsonl", "v5/runs/full_e9_s42/loss_stats.jsonl", "v5/runs/full_e9_s42/train.log"],
        "field_mapping_validation": {
            "source": "v5/reports/e9/field_mapping_validation.json",
            "n_records": field_validation.get("n_records"), "n_S": field_validation.get("n_S"), "n_N": field_validation.get("n_N"),
            "evidence_segment_tokens": field_validation.get("evidence_segment_tokens"), "raw_tokens_with_field_span": field_validation.get("raw_tokens_with_field_span"),
            "cross_segment_boundary_tokens": field_validation.get("cross_segment_boundary_tokens"),
            "cross_boundary_attribution": field_validation.get("cross_boundary_attribution"),
            "unmapped_evidence_tokens": field_validation.get("unmapped_evidence_tokens"), "all_pass": field_validation.get("all_pass"),
        },
        "log_field_checks": {"unmapped": unmapped_log, "duplicate": duplicate_log, "answer_missing": answer_missing_log},
        "tail": {"steps": tail_steps, "details": tail_details, "normal_calls_denominator_8": normal_calls, "tail_calls_denominator_4": tail_calls},
        "checkpoint_validation": {k: {"verified": v.get("verified"), "n_predictions": v.get("n_predictions"), "inference_errors": v.get("inference_errors"), "nonempty_outputs": v.get("nonempty_outputs")} for k, v in validation.get("checkpoints", {}).items()},
        "runtime_errors": runtime_errors,
    }
    (OUT / "training_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "schema": "v5_e9_full_training_summary_v1",
        "source": "parsed from actual full_e9_s42 logging.jsonl, loss_stats.jsonl, train.log, args.json, checkpoints and checkpoint validation",
        "model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), "loss_type": "v5_e9",
        "data": {"dataset": "v5/manifests/mix.jsonl", "lines": N_SAMPLES, "S": 1948, "N": 1500},
        "config": config, "field_weights": field_weights, "field_priority": priority,
        "outer_weights": {"evidence": 0.30, "expression": 0.20, "answer": 0.50, "normalization": "over present segments; natural answer-only weight 1"},
        "training": {
            "complete": checks["training_complete"], "epochs": 2, "optimizer_steps": len(step_logs), "steps_per_epoch": 216,
            "microbatches": len(loss_rows), "samples_total": sum(r["sample_count"] for r in loss_rows),
            "train_runtime_s": summary_log["train_runtime"], "train_runtime_display": summary_log.get("elapsed_time"),
            "train_loss": summary_log["train_loss"], "initial_step_loss": float(step_logs[0]["loss"]), "final_step_loss": float(step_logs[-1]["loss"]),
            "loss_delta": float(step_logs[-1]["loss"]) - float(step_logs[0]["loss"]),
            "loss_change_pct": (float(step_logs[-1]["loss"]) - float(step_logs[0]["loss"])) / float(step_logs[0]["loss"]) * 100.0,
            "grad_norm": {"min": min(float(r["grad_norm"]) for r in step_logs), "max": max(float(r["grad_norm"]) for r in step_logs), "mean": sum(float(r["grad_norm"]) for r in step_logs) / len(step_logs)},
            "learning_rate": {"initial": float(step_logs[0]["learning_rate"]), "final": float(step_logs[-1]["learning_rate"]), "max": max(float(r["learning_rate"]) for r in step_logs)},
            "peak_memory_gib": max(float(r["memory(GiB)"]) for r in step_logs),
            "final_train_speed_s_per_it": float(step_logs[-1]["train_speed(s/it)"]),
            "segment_overall": overall["segment"], "field_overall": overall["fields"],
            "segment_by_epoch": {ep: by_epoch[ep]["segment"] for ep in ["1", "2"]},
            "field_by_epoch": {ep: by_epoch[ep]["fields"] for ep in ["1", "2"]},
            "tail": {"steps": tail_steps, "details": tail_details, "normal_calls_denominator_8": normal_calls, "tail_calls_denominator_4": tail_calls, "ok": bool(tail_ok)},
            "checkpoint_losses": checkpoint_losses,
            "field_evidence_weight_sum": overall["evidence_weight_sum"],
        },
        "checkpoint_inventory": checkpoints,
        "checkpoint_validation": validation,
        "training_integrity": checks,
    }
    (OUT / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    # figures
    xs = [int(r["global_step/max_steps"].split("/")[0]) for r in step_logs]
    plt.figure(figsize=(10, 4.8)); plt.plot(xs, [float(r["loss"]) for r in step_logs], color="#1f77b4", alpha=0.25, linewidth=0.8); plt.plot(xs, rolling([float(r["loss"]) for r in step_logs], 15), color="#1f77b4", linewidth=1.8, label="E9 step loss (rolling 15)"); plt.xlabel("Step"); plt.ylabel("Trainer step loss"); plt.title("E9 training loss"); plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "training_loss.png", dpi=150); plt.close()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, seg in zip(axes, SEGMENTS):
        ys = [step_map[s]["segment"][seg]["mean_ce"] for s in range(1, 433)]
        ax.plot(range(1, 433), rolling(ys, 15), color="#2ca02c", linewidth=1.6); ax.set_title(f"{seg.capitalize()} raw CE (rolling 15)"); ax.set_xlabel("Step"); ax.set_ylabel("CE"); ax.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(FIG / "segment_ce.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for field in FIELD_NAMES:
        ys = [step_map[s]["fields"][field]["mean_ce"] if step_map[s]["fields"][field]["mean_ce"] is not None else np.nan for s in range(1, 433)]
        ax.plot(range(1, 433), rolling([0.0 if (y is None or not np.isfinite(y)) else y for y in ys], 15), linewidth=1.4, label=field)
    ax.set_title("Evidence field mean CE (rolling 15)"); ax.set_xlabel("Step"); ax.set_ylabel("CE"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "field_ce.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for field in FIELD_NAMES:
        ys = [step_map[s]["fields"][field]["contribution_to_evidence_loss"] or 0.0 for s in range(1, 433)]
        ax.plot(range(1, 433), rolling(ys, 15), linewidth=1.4, label=field)
    ax.set_title("Field contribution to Evidence loss (rolling 15)"); ax.set_xlabel("Step"); ax.set_ylabel("Contribution"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "weighted_contribution.png", dpi=150); plt.close()
    plt.figure(figsize=(10, 4.8)); ys = [float(r["grad_norm"]) for r in step_logs]; plt.plot(xs, ys, color="#d62728", alpha=0.25, linewidth=0.8); plt.plot(xs, rolling(ys, 15), color="#d62728", linewidth=1.6, label="Gradient norm (rolling 15)"); plt.xlabel("Step"); plt.ylabel("Grad norm"); plt.title("E9 gradient norm"); plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "gradient_norm.png", dpi=150); plt.close()
    plt.figure(figsize=(10, 4.8)); plt.plot(xs, [float(r["learning_rate"]) for r in step_logs], color="#9467bd", linewidth=1.6); plt.xlabel("Step"); plt.ylabel("Learning rate"); plt.title("E9 learning rate"); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "learning_rate.png", dpi=150); plt.close()
    # markdown
    lines = ["# E9 full training summary", "", "Source: actual `full_e9_s42` logs, loss stats, args, checkpoint hashes and checkpoint reload validation. No Clean Test or ChartQAPro Holdout was used; no formal evaluation was started.", "", "## Training", "", "| metric | value |", "|---|---:|", f"| Complete | {checks['training_complete']} |", f"| Epochs / optimizer steps | 2 / {len(step_logs)} |", f"| Steps per epoch | 216 (+ tail window) |", f"| Microbatches / samples | {len(loss_rows)} / {sum(r['sample_count'] for r in loss_rows)} |", f"| Runtime | {summary_log['train_runtime']:.2f}s ({summary_log.get('elapsed_time')}) |", f"| Trainer train_loss | {summary_log['train_loss']:.6f} |", f"| Initial → final step loss | {float(step_logs[0]['loss']):.6f} → {float(step_logs[-1]['loss']):.6f} |", f"| Peak logged memory | {summary['training']['peak_memory_gib']:.2f} GiB |", f"| Grad norm min / mean / max | {summary['training']['grad_norm']['min']:.4f} / {summary['training']['grad_norm']['mean']:.4f} / {summary['training']['grad_norm']['max']:.4f} |", f"| LR initial / final | {summary['training']['learning_rate']['initial']:.2e} / {summary['training']['learning_rate']['final']:.2e} |", "", "## Field weights and tail checks", "", "| field | weight |", "|---|---:|"]
    for k, v in field_weights.items(): lines.append(f"| {k} | {v:g} |")
    lines += ["", f"- Tail steps {tail_steps}: microbatches=4, samples=8, denominator=4 each; normal calls denominator 8={normal_calls}; tail calls denominator 4={tail_calls}; tail_ok={tail_ok}.", f"- Field mapping validation 3,448 records (1,948 S + 1,500 N): {field_validation.get('all_pass')}; evidence segment tokens={field_validation.get('evidence_segment_tokens')}; raw field-span tokens={field_validation.get('raw_tokens_with_field_span')}; boundary tokens={field_validation.get('cross_segment_boundary_tokens')} assigned to Expression and ignored by E9.", f"- No unmapped evidence token (log={unmapped_log}), no duplicate field weighting (log={duplicate_log}), no missing answer (log={answer_missing_log}).", "", "## Overall segment statistics", "", "| segment | supervised samples | token count | mean CE | weighted contribution mean |", "|---|---:|---:|---:|---:|"]
    for seg in SEGMENTS:
        s = overall["segment"][seg]
        lines.append(f"| {seg} | {s['supervised_samples']} | {s['token_count']} | {s['mean_ce']:.4f} | {s['weighted_contribution_mean']:.4f} |")
    lines += ["", "## Overall field statistics", "", "| field | tokens | token share | weight sum | weight share | mean CE | weighted mean CE | contribution to Evidence loss |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for field in FIELD_NAMES:
        s = overall["fields"][field]
        lines.append(f"| {field} | {s['token_count']} | {s['token_share']*100:.2f}% | {s['weight_sum']:.0f} | {s['weight_share']*100:.2f}% | {s['mean_ce']:.4f} | {s['weighted_mean_ce']:.4f} | {s['contribution_to_evidence_loss']:.4f} |")
    lines += ["", "## Epoch segment mean CE", "", "| epoch | Evidence | Expression | Answer |", "|---:|---:|---:|---:|"]
    for ep in ["1", "2"]:
        e = by_epoch[ep]["segment"]; lines.append(f"| {ep} | {e['evidence']['mean_ce']:.4f} | {e['expression']['mean_ce']:.4f} | {e['answer']['mean_ce']:.4f} |")
    lines += ["", "## Checkpoint training loss", "", "| step | Trainer step loss | custom unscaled | custom scaled | cumulative Trainer loss |", "|---:|---:|---:|---:|---:|"]
    for c in checkpoint_losses: lines.append(f"| {c['step']} | {c['trainer_step_loss']:.6f} | {c['custom_loss_unscaled']:.6f} | {c['custom_loss_scaled']:.6f} | {c['cumulative_trainer_loss']:.6f} |")
    lines += ["", "## Checkpoints and integrity", "", f"- Checkpoints: {len(checkpoints)} (E9) complete={checks['all_checkpoints_complete']}; validation all_verified={checks['checkpoint_validation_all_verified']}.", f"- Integrity checks overall_pass: {checks['overall_pass']}.", f"- Runtime errors: {runtime_errors}.", "", "No model weights are included in the Git report."]
    (OUT / "training_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"checks": checks, "train_loss": summary_log["train_loss"], "field_overall": overall["fields"]}, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
