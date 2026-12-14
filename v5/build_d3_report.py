#!/usr/bin/env python3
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
RUNS = ROOT / "v5/runs"
OUT = ROOT / "v5/reports/d3"
FIG = OUT / "figures"
ARMS = ["mix", "e8"]
SEGMENTS = ["evidence", "expression", "answer"]
N_SAMPLES = 3448
BATCH_SIZE = 2
GAS = 8
EPOCHS = 2
BATCHES_PER_EPOCH = 1724
STEPS_PER_EPOCH = 216
TAIL_MICROBATCHES = 4
TAIL_SAMPLES = 8
CHECKPOINT_STEPS = [54, 108, 162, 216, 270, 324, 378, 432]
EXPECTED_CONFIG = {
    "model": "/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct",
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


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def parse_elapsed(text):
    if not isinstance(text, str):
        return None
    m = re.fullmatch(r"(?:(\d+)m )?(\d+(?:\.\d+)?)s", text.strip())
    if m:
        return int(m.group(1) or 0) * 60 + float(m.group(2))
    if text.endswith("s"):
        return float(text[:-1])
    return None


def rolling(values, window):
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(sum(values[lo:i + 1]) / (i - lo + 1))
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def aggregate_rows(rows):
    sample_count = sum(r["sample_count"] for r in rows)
    out = {"sample_count": sample_count, "microbatches": len(rows)}
    for i, seg in enumerate(SEGMENTS):
        ce = sum(r["ce_sum"][i] for r in rows)
        tok = sum(r["token_count"][i] for r in rows)
        sup = sum(r["supervised_samples"][i] for r in rows)
        wsum = sum(r["weighted_contribution_sum"][i] for r in rows)
        out[seg] = {
            "ce_sum": ce,
            "token_count": tok,
            "supervised_samples": sup,
            "mean_ce": ce / tok if tok else None,
            "weighted_contribution_sum": wsum,
            "weighted_contribution_mean": wsum / sample_count if sample_count else None,
        }
    out["loss_unscaled"] = sum(r["loss_sum"] for r in rows) / sample_count
    out["loss_scaled"] = sum(r["loss_mean_scaled"] * r["sample_count"] for r in rows) / sample_count
    out["denominator"] = sorted(set(r["gradient_accumulation_denominator"] for r in rows))
    return out


def group_arm_steps(loss_rows):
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
            chunk = loss_rows[start:end]
            if len(chunk) != (GAS if step_in_epoch < STEPS_PER_EPOCH else TAIL_MICROBATCHES):
                raise ValueError(f"bad chunk at epoch {epoch} step {step_in_epoch}: {start}:{end}")
            step = (epoch - 1) * STEPS_PER_EPOCH + step_in_epoch
            agg = aggregate_rows(chunk)
            agg.update({"epoch": epoch, "step_in_epoch": step_in_epoch, "step": step, "first_call": start + 1, "last_call": end})
            out.append(agg)
    if len(out) != EPOCHS * STEPS_PER_EPOCH:
        raise ValueError(f"unexpected steps: {len(out)}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    mix_json = read_jsonl(ROOT / "v5/manifests/mix.jsonl")
    mix_index = read_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    dataset_sha = sha(ROOT / "v5/manifests/mix.jsonl")
    validation = json.loads((OUT / "checkpoint_validation.json").read_text())
    all_data = {}
    step_rows = {}
    segment_csv_rows = []
    for arm in ARMS:
        run = RUNS / f"full_{arm}_s42"
        logs = read_jsonl(run / "logging.jsonl")
        step_logs = [x for x in logs if "global_step/max_steps" in x and "loss" in x]
        if len(step_logs) != 432:
            raise ValueError(f"{arm}: expected 432 step log rows, got {len(step_logs)}")
        step_logs.sort(key=lambda x: int(x["global_step/max_steps"].split("/")[0]))
        summary_log = next(x for x in reversed(logs) if "train_runtime" in x)
        loss_rows = read_jsonl(run / "loss_stats.jsonl")
        if len(loss_rows) != 3448:
            raise ValueError(f"{arm}: expected 3448 loss_stats rows, got {len(loss_rows)}")
        step_stats = group_arm_steps(loss_rows)
        step_map = {x["step"]: x for x in step_stats}
        log_map = {int(x["global_step/max_steps"].split("/")[0]): x for x in step_logs}
        if set(step_map) != set(range(1, 433)) or set(log_map) != set(range(1, 433)):
            raise ValueError(f"{arm}: step index mismatch")
        args = json.loads((run / "args.json").read_text())
        config = {k: args.get(k) for k in EXPECTED_CONFIG}
        if str(config["model"]) != EXPECTED_CONFIG["model"] or args.get("dataset") != [str(ROOT / "v5/manifests/mix.jsonl")] or args.get("loss_type") != ("v5_mix" if arm == "mix" else "v5_e8"):
            raise ValueError(f"{arm}: unexpected model/dataset/loss_type")
        for k, v in EXPECTED_CONFIG.items():
            if isinstance(v, float):
                if not math.isclose(float(args.get(k)), v, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{arm}: config mismatch {k}: {args.get(k)} != {v}")
            elif args.get(k) != v:
                raise ValueError(f"{arm}: config mismatch {k}: {args.get(k)} != {v}")
        overall = aggregate_rows(loss_rows)
        by_epoch = {}
        for epoch in [1, 2]:
            epoch_rows = loss_rows[(epoch - 1) * BATCHES_PER_EPOCH: epoch * BATCHES_PER_EPOCH]
            by_epoch[str(epoch)] = aggregate_rows(epoch_rows)
        tail_steps = [216, 432]
        tail_details = []
        for s in tail_steps:
            st = step_map[s]
            tail_details.append({
                "step": s, "microbatches": st["microbatches"], "samples": st["sample_count"],
                "denominator": st["denominator"], "ok": st["microbatches"] == TAIL_MICROBATCHES and st["sample_count"] == TAIL_SAMPLES and st["denominator"] == [4],
            })
        normal_calls = sum(1 for r in loss_rows if r["gradient_accumulation_denominator"] == 8)
        tail_calls = sum(1 for r in loss_rows if r["gradient_accumulation_denominator"] == 4)
        tail_ok = all(x["ok"] for x in tail_details) and normal_calls == 3440 and tail_calls == 8
        finite_ok = all(
            all(math.isfinite(v) for v in [r["loss_mean"], r["loss_sum"], r["loss_mean_scaled"]] + r["ce_sum"])
            for r in loss_rows
        )
        logfinite_ok = all(all(math.isfinite(float(r[k])) for k in ["loss", "grad_norm", "learning_rate", "token_acc", "epoch", "memory(GiB)", "train_speed(s/it)"]) for r in step_logs)
        log_text = (run / "train.log").read_text(errors="ignore")
        runtime_errors = re.findall(r"(Traceback \(most recent|OutOfMemoryError|CUDA out of memory|RuntimeError:|ValueError:)", log_text)
        grad_values = [float(r["grad_norm"]) for r in step_logs]
        lr_values = [float(r["learning_rate"]) for r in step_logs]
        step_losses = [float(r["loss"]) for r in step_logs]
        checkpoints = []
        for step in CHECKPOINT_STEPS:
            ckpt = run / f"checkpoint-{step}"
            files = sorted(ckpt.iterdir()) if ckpt.exists() else []
            file_hashes = {}
            total_bytes = 0
            for f in files:
                if f.is_file():
                    file_hashes[f.name] = sha(f)
                    total_bytes += f.stat().st_size
            required = ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt", "training_args.bin", "args.json", "rng_state.pth"]
            missing = [x for x in required if x not in file_hashes]
            state_step = None
            if "trainer_state.json" in file_hashes:
                state_step = json.loads((ckpt / "trainer_state.json").read_text()).get("global_step")
            last_link = run / "last-checkpoint"
            last_target = str(last_link.resolve().name) if last_link.exists() else None
            complete = not missing and state_step == step and file_hashes.get("adapter_model.safetensors") is not None
            all_files_hash = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()
            checkpoints.append({
                "arm": arm, "step": step, "path": str(ckpt.relative_to(ROOT)), "exists": ckpt.exists(), "complete": complete,
                "file_count": len(file_hashes), "total_bytes": total_bytes, "missing_files": missing,
                "trainer_state_step": state_step, "last_checkpoint": last_target,
                "file_hashes": file_hashes, "all_files_sha256": all_files_hash,
                "step_loss": log_map[step]["loss"], "step_custom_loss": step_map[step]["loss_unscaled"],
                "step_custom_loss_scaled": step_map[step]["loss_scaled"], "step_tail_denominator": step_map[step]["denominator"],
            })
        checkpoint_losses = [{
            "step": c["step"], "trainer_step_loss": c["step_loss"], "custom_loss_unscaled": c["step_custom_loss"],
            "custom_loss_scaled": c["step_custom_loss_scaled"],
            "cumulative_trainer_loss": mean(step_losses[:c["step"]]),
        } for c in checkpoints]
        step_rows[arm] = {"step_logs": step_logs, "step_stats": step_stats, "step_map": step_map, "log_map": log_map, "summary_log": summary_log}
        for st in step_stats:
            lg = log_map[st["step"]]
            for seg in SEGMENTS:
                s = st[seg]
                segment_csv_rows.append({
                    "arm": arm, "step": st["step"], "epoch": st["epoch"], "segment": seg,
                    "ce_sum": s["ce_sum"], "token_count": s["token_count"], "supervised_samples": s["supervised_samples"],
                    "mean_ce": "" if s["mean_ce"] is None else s["mean_ce"],
                    "weighted_contribution_sum": s["weighted_contribution_sum"],
                    "weighted_contribution_mean": s["weighted_contribution_mean"],
                    "loss_unscaled": st["loss_unscaled"], "loss_scaled": st["loss_scaled"],
                    "denominator": st["denominator"][0], "microbatches": st["microbatches"], "samples": st["sample_count"],
                    "trainer_loss": lg["loss"], "grad_norm": lg["grad_norm"],
                })
        all_data[arm] = {
            "complete": (run / "last-checkpoint").exists() and len(step_logs) == 432 and len(loss_rows) == 3448,
            "trainer_class": "Seq2SeqTrainer",
            "dataset": "v5/manifests/mix.jsonl", "dataset_lines": len(mix_json), "dataset_sha256": dataset_sha, "dataset_index_lines": len(mix_index),
            "epochs": EPOCHS, "optimizer_steps": len(step_logs), "steps_per_epoch": STEPS_PER_EPOCH,
            "microbatches": len(loss_rows), "samples_per_epoch": 6896 // 2, "samples_total": sum(r["sample_count"] for r in loss_rows),
            "train_runtime_s": summary_log["train_runtime"], "train_runtime_display": summary_log.get("elapsed_time"),
            "train_loss": summary_log["train_loss"], "initial_step_loss": step_losses[0], "final_step_loss": step_losses[-1],
            "loss_delta": step_losses[-1] - step_losses[0], "loss_change_pct": (step_losses[-1] - step_losses[0]) / step_losses[0] * 100.0,
            "grad_norm": {"min": min(grad_values), "max": max(grad_values), "mean": mean(grad_values)},
            "learning_rate": {"initial": lr_values[0], "final": lr_values[-1], "max": max(lr_values)},
            "peak_memory_gib": max(float(r["memory(GiB)"]) for r in step_logs),
            "final_train_speed_s_per_it": float(step_logs[-1]["train_speed(s/it)"]),
            "segment_overall": {seg: overall[seg] for seg in SEGMENTS},
            "segment_loss_overall_unscaled": overall["loss_unscaled"],
            "segment_loss_overall_scaled": overall["loss_scaled"],
            "segment_by_epoch": {ep: {seg: by_epoch[ep][seg] for seg in SEGMENTS} for ep in ["1", "2"]},
            "tail": {"steps": tail_steps, "details": tail_details, "normal_calls_denominator_8": normal_calls, "tail_calls_denominator_4": tail_calls, "ok": bool(tail_ok)},
            "checkpoint_losses": checkpoint_losses,
            "checkpoint_inventory": checkpoints,
            "config": config,
            "runtime_errors": runtime_errors, "finite_ok": bool(finite_ok and logfinite_ok),
            "data_order_hash": hashlib.sha256(json.dumps([[r["token_count"], r["supervised_samples"], r["sample_count"]] for r in loss_rows]).encode()).hexdigest(),
        }
    order_same = all(
        (all_data["mix"]["checkpoint_inventory"][i]["step"] == all_data["e8"]["checkpoint_inventory"][i]["step"])
        for i in range(len(CHECKPOINT_STEPS))
    ) and all(
        a["token_count"] == b["token_count"] and a["supervised_samples"] == b["supervised_samples"] and a["sample_count"] == b["sample_count"]
        for a, b in zip(read_jsonl(RUNS / "full_mix_s42/loss_stats.jsonl"), read_jsonl(RUNS / "full_e8_s42/loss_stats.jsonl"))
    )
    # Write CSVs
    training_cols = ["arm", "step", "epoch", "loss", "grad_norm", "learning_rate", "token_acc", "elapsed_s", "memory_gib", "train_speed_s_per_it", "custom_loss_unscaled", "custom_loss_scaled"]
    with open(OUT / "training_steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=training_cols, lineterminator="\n")
        w.writeheader()
        for arm in ARMS:
            for r in step_rows[arm]["step_logs"]:
                step = int(r["global_step/max_steps"].split("/")[0])
                st = step_rows[arm]["step_map"][step]
                w.writerow({"arm": arm, "step": step, "epoch": r["epoch"], "loss": r["loss"], "grad_norm": r["grad_norm"], "learning_rate": r["learning_rate"], "token_acc": r["token_acc"], "elapsed_s": parse_elapsed(r["elapsed_time"]), "memory_gib": r["memory(GiB)"], "train_speed_s_per_it": r["train_speed(s/it)"], "custom_loss_unscaled": st["loss_unscaled"], "custom_loss_scaled": st["loss_scaled"]})
    with open(OUT / "gradient_stats.csv", "w", newline="") as f:
        cols = ["arm", "step", "epoch", "grad_norm", "learning_rate", "memory_gib", "train_speed_s_per_it"]
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for arm in ARMS:
            for r in step_rows[arm]["step_logs"]:
                w.writerow({"arm": arm, "step": int(r["global_step/max_steps"].split("/")[0]), "epoch": r["epoch"], "grad_norm": r["grad_norm"], "learning_rate": r["learning_rate"], "memory_gib": r["memory(GiB)"], "train_speed_s_per_it": r["train_speed(s/it)"]})
    seg_cols = ["arm", "step", "epoch", "segment", "ce_sum", "token_count", "supervised_samples", "mean_ce", "weighted_contribution_sum", "weighted_contribution_mean", "loss_unscaled", "loss_scaled", "denominator", "microbatches", "samples", "trainer_loss", "grad_norm"]
    with open(OUT / "segment_loss.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=seg_cols, lineterminator="\n")
        w.writeheader(); w.writerows(segment_csv_rows)
    inv_cols = ["arm", "step", "path", "exists", "complete", "file_count", "total_bytes", "trainer_state_step", "last_checkpoint", "adapter_sha256", "adapter_config_sha256", "trainer_state_sha256", "optimizer_sha256", "scheduler_sha256", "training_args_sha256", "args_sha256", "rng_state_sha256", "additional_config_sha256", "readme_sha256", "all_files_sha256", "step_loss", "step_custom_loss", "step_custom_loss_scaled", "step_tail_denominator"]
    with open(OUT / "checkpoint_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inv_cols, lineterminator="\n")
        w.writeheader()
        for arm in ARMS:
            for c in all_data[arm]["checkpoint_inventory"]:
                row = {k: c.get(k) for k in inv_cols if k in c}
                row["adapter_sha256"] = c["file_hashes"].get("adapter_model.safetensors", "")
                row["adapter_config_sha256"] = c["file_hashes"].get("adapter_config.json", "")
                row["trainer_state_sha256"] = c["file_hashes"].get("trainer_state.json", "")
                row["optimizer_sha256"] = c["file_hashes"].get("optimizer.pt", "")
                row["scheduler_sha256"] = c["file_hashes"].get("scheduler.pt", "")
                row["training_args_sha256"] = c["file_hashes"].get("training_args.bin", "")
                row["args_sha256"] = c["file_hashes"].get("args.json", "")
                row["rng_state_sha256"] = c["file_hashes"].get("rng_state.pth", "")
                row["additional_config_sha256"] = c["file_hashes"].get("additional_config.json", "")
                row["readme_sha256"] = c["file_hashes"].get("README.md", "")
                row["step_loss"] = c["step_loss"]; row["step_custom_loss"] = c["step_custom_loss"]
                row["step_custom_loss_scaled"] = c["step_custom_loss_scaled"]; row["step_tail_denominator"] = json.dumps(c["step_tail_denominator"])
                w.writerow(row)
    # Integrity checks
    checks = {}
    checks["both_training_complete"] = all(all_data[a]["complete"] for a in ARMS)
    checks["optimizer_steps_432_each"] = all(all_data[a]["optimizer_steps"] == 432 for a in ARMS)
    checks["steps_per_epoch_216_each"] = all(all_data[a]["steps_per_epoch"] == 216 for a in ARMS)
    checks["loss_stats_calls_3448_each"] = all(all_data[a]["microbatches"] == 3448 for a in ARMS)
    checks["samples_total_6896_each"] = all(all_data[a]["samples_total"] == 6896 for a in ARMS)
    checks["tail_normalization_ok"] = all(all_data[a]["tail"]["ok"] for a in ARMS)
    checks["no_nonfinite_values"] = all(all_data[a]["finite_ok"] for a in ARMS)
    checks["no_runtime_errors_in_logs"] = all(len(all_data[a]["runtime_errors"]) == 0 for a in ARMS)
    checks["data_order_mix_e8_identical"] = bool(order_same and all_data["mix"]["data_order_hash"] == all_data["e8"]["data_order_hash"])
    checks["all_checkpoints_complete"] = all(c["complete"] for a in ARMS for c in all_data[a]["checkpoint_inventory"])
    checks["checkpoint_validation_all_verified"] = bool(validation.get("all_verified"))
    checks["formal_config_matches"] = all(all_data[a]["config"] == EXPECTED_CONFIG for a in ARMS)
    checks["only_mix_dataset_used"] = all(all_data[a]["dataset_lines"] == 3448 for a in ARMS)
    checks["overall_pass"] = all(checks.values())
    integrity = {
        "schema": "v5_d3_training_integrity_v1",
        "checks": checks,
        "source_logs": {a: [f"v5/runs/full_{a}_s42/logging.jsonl", f"v5/runs/full_{a}_s42/loss_stats.jsonl", f"v5/runs/full_{a}_s42/train.log"] for a in ARMS},
        "per_arm": {a: {"optimizer_steps": all_data[a]["optimizer_steps"], "microbatches": all_data[a]["microbatches"], "samples_total": all_data[a]["samples_total"], "denominator_counts": {"8": all_data[a]["tail"]["normal_calls_denominator_8"], "4": all_data[a]["tail"]["tail_calls_denominator_4"]}, "tail": all_data[a]["tail"], "data_order_hash": all_data[a]["data_order_hash"], "runtime_errors": all_data[a]["runtime_errors"], "finite_ok": all_data[a]["finite_ok"]} for a in ARMS},
        "checkpoint_validation": {k: {"verified": v["verified"], "n_predictions": v["n_predictions"], "inference_errors": v["inference_errors"], "nonempty_outputs": v["nonempty_outputs"]} for k, v in validation["checkpoints"].items()},
    }
    (OUT / "training_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "schema": "v5_d3_training_summary_v1",
        "source": "parsed from actual full_mix_s42 / full_e8_s42 logging.jsonl, loss_stats.jsonl, train.log, args.json, checkpoints, and validation predictions",
        "objective_note": "Mix and E8 optimize different objectives; total train loss should not be used to rank algorithms.",
        "data": {"dataset": "v5/manifests/mix.jsonl", "lines": len(mix_json), "sha256": dataset_sha, "index_lines": len(mix_index), "S": sum(x["source_group"] == "S" for x in mix_index), "N": sum(x["source_group"] == "N" for x in mix_index)},
        "training": {a: {k: v for k, v in all_data[a].items() if k != "checkpoint_inventory"} for a in ARMS},
        "checkpoint_inventory": {a: all_data[a]["checkpoint_inventory"] for a in ARMS},
        "checkpoint_validation": validation,
        "training_integrity": integrity["checks"],
    }
    (OUT / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    # Figures
    fig_steps = {}
    for arm in ARMS:
        tl = step_rows[arm]["step_logs"]
        fig_steps[arm] = {
            "step": [int(r["global_step/max_steps"].split("/")[0]) for r in tl],
            "loss": [float(r["loss"]) for r in tl],
            "grad_norm": [float(r["grad_norm"]) for r in tl],
            "lr": [float(r["learning_rate"]) for r in tl],
            "segment": {seg: [step_rows[arm]["step_map"][s][seg]["mean_ce"] for s in range(1, 433)] for seg in SEGMENTS},
            "weighted": {seg: [step_rows[arm]["step_map"][s][seg]["weighted_contribution_mean"] for s in range(1, 433)] for seg in SEGMENTS},
        }
    plt.figure(figsize=(10, 4.8))
    for arm, color in [("mix", "#1f77b4"), ("e8", "#d62728")]:
        x = fig_steps[arm]["step"]; y = fig_steps[arm]["loss"]
        plt.plot(x, y, color=color, alpha=0.25, linewidth=0.8)
        plt.plot(x, rolling(y, 15), color=color, linewidth=1.8, label=f"{arm.upper()} (rolling mean 15)")
    plt.xlabel("Optimizer step"); plt.ylabel("Training loss (Trainer step loss)"); plt.title("D3 training loss (objectives differ)")
    plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "training_loss.png", dpi=150); plt.close()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, seg in zip(axes, SEGMENTS):
        for arm, color in [("mix", "#1f77b4"), ("e8", "#d62728")]:
            y = fig_steps[arm]["segment"][seg]
            ax.plot(fig_steps[arm]["step"], rolling(y, 15), color=color, linewidth=1.5, label=arm.upper())
        ax.set_title(f"{seg.capitalize()} raw CE (rolling 15)"); ax.set_xlabel("Step"); ax.set_ylabel("CE"); ax.grid(alpha=0.25); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "segment_ce.png", dpi=150); plt.close()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, seg in zip(axes, SEGMENTS):
        for arm, color in [("mix", "#1f77b4"), ("e8", "#d62728")]:
            y = fig_steps[arm]["weighted"][seg]
            ax.plot(fig_steps[arm]["step"], rolling(y, 15), color=color, linewidth=1.5, label=arm.upper())
        ax.set_title(f"{seg.capitalize()} weighted contribution (rolling 15)"); ax.set_xlabel("Step"); ax.set_ylabel("Contribution"); ax.grid(alpha=0.25); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "weighted_contribution.png", dpi=150); plt.close()
    plt.figure(figsize=(10, 4.8))
    for arm, color in [("mix", "#1f77b4"), ("e8", "#d62728")]:
        x = fig_steps[arm]["step"]; y = fig_steps[arm]["grad_norm"]
        plt.plot(x, y, color=color, alpha=0.25, linewidth=0.8)
        plt.plot(x, rolling(y, 15), color=color, linewidth=1.5, label=f"{arm.upper()} (rolling mean 15)")
    plt.xlabel("Optimizer step"); plt.ylabel("Gradient norm (logged)"); plt.title("D3 gradient norm"); plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "gradient_norm.png", dpi=150); plt.close()
    plt.figure(figsize=(10, 4.8))
    for arm, color in [("mix", "#1f77b4"), ("e8", "#d62728")]:
        plt.plot(fig_steps[arm]["step"], fig_steps[arm]["lr"], color=color, linewidth=1.6, label=arm.upper())
    plt.xlabel("Optimizer step"); plt.ylabel("Learning rate"); plt.title("D3 learning rate"); plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "learning_rate.png", dpi=150); plt.close()
    # Markdown
    lines = ["# D3 formal training summary", "", "Source: actual `logging.jsonl`, `loss_stats.jsonl`, `train.log`, `args.json`, checkpoint hashes, and adapter validation predictions.", "", "Note: Mix and E8 optimize different objectives (equal token CE vs 0.3/0.2/0.5 segment weights); total loss is not comparable as an algorithm ranking.", "", "## Training completion and optimization", "", "| arm | complete | epochs | optimizer steps | microbatches | samples | runtime | initial step loss | final step loss | train_loss | peak memory |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        a = all_data[arm]
        lines.append(f"| {arm} | {a['complete']} | {a['epochs']} | {a['optimizer_steps']} | {a['microbatches']} | {a['samples_total']} | {a['train_runtime_s']:.2f}s ({a['train_runtime_display']}) | {a['initial_step_loss']:.6f} | {a['final_step_loss']:.6f} | {a['train_loss']:.6f} | {a['peak_memory_gib']:.2f} GiB |")
    lines += ["", "## Gradient and tail checks", "", "| arm | grad norm min / mean / max | lr initial / final | tail steps | tail microbatches | tail samples | tail denominator | denominators |", "|---|---:|---:|---|---:|---:|---:|---|"]
    for arm in ARMS:
        a = all_data[arm]
        lines.append(f"| {arm} | {a['grad_norm']['min']:.4f} / {a['grad_norm']['mean']:.4f} / {a['grad_norm']['max']:.4f} | {a['learning_rate']['initial']:.2e} / {a['learning_rate']['final']:.2e} | {a['tail']['steps']} | {a['tail']['details'][0]['microbatches']} | {a['tail']['details'][0]['samples']} | {a['tail']['details'][0]['denominator']} | 8 calls={a['tail']['normal_calls_denominator_8']}, 4 calls={a['tail']['tail_calls_denominator_4']} |")
    lines += ["", "## Segment CE (token-weighted, absent segments excluded) and weighted contribution", "", "| arm | segment | supervised samples | token count | mean CE | weighted contribution mean |", "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for seg in SEGMENTS:
            s = all_data[arm]["segment_overall"][seg]
            lines.append(f"| {arm} | {seg} | {s['supervised_samples']} | {s['token_count']} | {s['mean_ce']:.4f} | {s['weighted_contribution_mean']:.4f} |")
    lines += ["", "## Per-epoch segment mean CE", "", "| arm | epoch | Evidence | Expression | Answer |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for ep in ["1", "2"]:
            e = all_data[arm]["segment_by_epoch"][ep]
            lines.append(f"| {arm} | {ep} | {e['evidence']['mean_ce']:.4f} | {e['expression']['mean_ce']:.4f} | {e['answer']['mean_ce']:.4f} |")
    lines += ["", "## Checkpoint training loss", "", "| arm | step | Trainer step loss | custom unscaled | custom scaled | cumulative Trainer loss |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for c in all_data[arm]["checkpoint_losses"]:
            lines.append(f"| {arm} | {c['step']} | {c['trainer_step_loss']:.6f} | {c['custom_loss_unscaled']:.6f} | {c['custom_loss_scaled']:.6f} | {c['cumulative_trainer_loss']:.6f} |")
    lines += ["", "## Checkpoint inventory and validation", "", f"- Inventory: {sum(len(all_data[a]['checkpoint_inventory']) for a in ARMS)} checkpoints, all complete={checks['all_checkpoints_complete']}.", f"- Adapter validation on 4 training samples for checkpoint-216/432: all_verified={validation['all_verified']}.", f"- Data order identical (Mix vs E8, 3,448 microbatch sequence): {checks['data_order_mix_e8_identical']}.", f"- Integrity overall_pass: {checks['overall_pass']}.", "", "No Clean Test or ChartQAPro Holdout was used; no D4 evaluation was started."]
    (OUT / "training_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"checks": checks, "mix": {k: all_data["mix"][k] for k in ["optimizer_steps", "train_runtime_s", "peak_memory_gib", "segment_overall"]}, "e8": {k: all_data["e8"][k] for k in ["optimizer_steps", "train_runtime_s", "peak_memory_gib", "segment_overall"]}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
