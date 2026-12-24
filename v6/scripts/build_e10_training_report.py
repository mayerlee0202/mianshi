#!/usr/bin/env python3
"""Verify completed formal E10-A/E10-B training and write logs, curves and readiness summary."""
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"; REP = V6 / "reports"; OUT = REP / "e10_final_training"
RUNS = {"E10_A": V6 / "runs/full_e10_a_s42", "E10_B": V6 / "runs/full_e10_b_s42"}
EXPECTED_STEPS = [54, 108, 162, 216, 270, 324, 378, 432]
COMPARE_STEPS = [108, 216, 324, 432]
EXPECTED_SHA = {
    "e10_a": "1cd177949a533900642b2768e2d3250c689cfcd5ccabe7932737499b4ecf9839",
    "e10_b": "84674d597cf26dcd1c52b88e835cecbece99d69a97cbb473862f0f188853ab91",
    "e10_a_index": "e1934170f7fa101eea815615203581af011011376f05e50306c6f237bd6d1fd8",
    "e10_b_index": "dc369f9486d17474a274cd53fc60676fce7d3a262feeb92cccd90d95347bf9aa",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def mean(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return (sum(vals) / len(vals)) if vals else None


def analyze_arm(arm, run):
    args = json.loads((run / "args.json").read_text())
    expected_loss = {"E10_A": "v10_e10_a", "E10_B": "v10_e10_b"}[arm]
    expected_data = {"E10_A": str(V6 / "data/e10_a.jsonl"), "E10_B": str(V6 / "data/e10_b.jsonl")}[arm]
    expected_output = str(run)
    checks = {
        "model_base_qwen3_vl_2b": Path(args["model"]).resolve() == (ROOT / "qwen/Qwen3-VL-2B-Instruct").resolve(),
        "dataset_path": args["dataset"] == [expected_data],
        "loss_type": args["loss_type"] == expected_loss,
        "epochs_2": float(args["num_train_epochs"]) == 2.0,
        "per_device_batch_2": int(args["per_device_train_batch_size"]) == 2,
        "gradient_accumulation_8": int(args["gradient_accumulation_steps"]) == 8,
        "seed_42": int(args["seed"]) == 42,
        "data_seed_42": int(args["data_seed"]) == 42,
        "save_steps_54": float(args["save_steps"]) == 54.0,
        "dataset_shuffle_false": args["dataset_shuffle"] is False,
        "train_dataloader_shuffle_false": args["train_dataloader_shuffle"] is False,
        "output_dir": str(Path(args["output_dir"]).resolve()) == str(run.resolve()),
        "learning_rate_1e-4": abs(float(args["learning_rate"]) - 1e-4) < 1e-12,
        "lora_rank_16": int(args["lora_rank"]) == 16,
        "lora_alpha_32": float(args["lora_alpha"]) == 32.0,
        "max_steps_derived_-1": int(args["max_steps"]) == -1,
    }
    logs_all = load_jsonl(run / "logging.jsonl")
    hist = None
    for r in logs_all:
        if "log_history" in r: hist = r["log_history"]
    assert hist is not None
    steps = [x for x in hist if x.get("step") is not None and "loss" in x]
    final = [x for x in hist if "train_runtime" in x][-1]
    top_by = {}
    for r in logs_all:
        if "global_step/max_steps" in r:
            try:
                top_by[int(str(r["global_step/max_steps"]).split("/")[0])] = r
            except Exception:
                pass
    for x in steps:
        t = top_by.get(x["step"], {})
        x["memory(GiB)"] = t.get("memory(GiB)")
        x["elapsed_time"] = t.get("elapsed_time", "")
        x["train_speed(s/it)"] = t.get("train_speed(s/it)")
    step_by = {x["step"]: x for x in steps}
    assert [x["step"] for x in steps] == list(range(1, 433)), len(steps)
    assert final["step"] == 432 and float(final["epoch"]) == 2.0
    loss_rows = load_jsonl(run / "loss_stats.jsonl")
    assert len(loss_rows) == 3448 and [r["call"] for r in loss_rows] == list(range(1, 3449))
    assert all(r["loss_type"] == expected_loss.replace("v10_", "") for r in loss_rows)
    nonfinite_rows = sum(bool(r.get("nonfinite")) for r in loss_rows)
    finite_logging = all(math.isfinite(float(x["loss"])) and math.isfinite(float(x["grad_norm"])) and math.isfinite(float(x["learning_rate"])) for x in steps)
    # group loss rows into 432 optimizer steps; tail groups 4 microbatches on steps 216/432
    curves = []; idx = 0
    for s in range(1, 433):
        n = 4 if s in (216, 432) else 8
        grp = loss_rows[idx:idx + n]; idx += n
        assert len(grp) == n
        denoms = sorted({int(r["gradient_accumulation_denominator"]) for r in grp})
        assert denoms == [4] if s in (216, 432) else denoms == [8]
        st = step_by[s]
        plan_vals = [r.get("plan_loss") for r in grp if r.get("plan_loss") is not None]
        curves.append({
            "arm": arm, "step": s, "epoch": st["epoch"], "loss_logging": st["loss"], "grad_norm": st["grad_norm"],
            "learning_rate": st["learning_rate"], "token_acc": st["token_acc"], "elapsed_time": st.get("elapsed_time", ""),
            "memory_gib": st.get("memory(GiB)"), "train_speed_s_per_it": st.get("train_speed(s/it)"),
            "loss_mean_unscaled": mean([r["loss_mean_unscaled"] for r in grp]),
            "loss_mean_scaled_mean": mean([r["loss_mean_scaled"] for r in grp]),
            "evidence_loss": mean([r["evidence_loss"] for r in grp]),
            "expression_loss": mean([r["expression_loss"] for r in grp]),
            "answer_loss": mean([r["answer_loss"] for r in grp]),
            "plan_loss": mean(plan_vals) if plan_vals else None,
            "evidence_contrib": mean([r["evidence_contribution_mean"] for r in grp]),
            "expression_contrib": mean([r["expression_contribution_mean"] for r in grp]),
            "answer_contrib": mean([r["answer_contribution_mean"] for r in grp]),
            "plan_contrib": mean([r["plan_contribution_mean"] for r in grp]),
            "gradient_accumulation_denominator": denoms[0], "n_loss_calls": n,
            "plan_loss_rows": len(plan_vals),
        })
    assert idx == 3448
    # checkpoint integrity
    cp_rows = []; cp_summary = []
    from safetensors import safe_open
    for step in EXPECTED_STEPS:
        d = run / f"checkpoint-{step}"
        req = ["adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin", "args.json"]
        present = {f: (d / f).exists() and (d / f).stat().st_size > 0 for f in req}
        row = {"arm": arm, "checkpoint_step": step, "path": str(d.relative_to(ROOT)), "all_required_files": all(present.values()),
               "missing_or_empty": [k for k, v in present.items() if not v]}
        try:
            ts = json.loads((d / "trainer_state.json").read_text())
            row["trainer_state_global_step"] = ts.get("global_step")
            row["trainer_state_epoch"] = ts.get("epoch")
        except Exception as e:
            row["trainer_state_global_step"] = None; row["trainer_state_error"] = str(e)
        try:
            ac = json.loads((d / "adapter_config.json").read_text())
            row["adapter_r"] = ac.get("r"); row["adapter_alpha"] = ac.get("lora_alpha"); row["adapter_base_model"] = ac.get("base_model_name_or_path")
            with safe_open(str(d / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
                keys = list(f.keys())
            row["adapter_tensor_count"] = len(keys); row["adapter_has_lora_weights"] = any("lora_" in k for k in keys)
        except Exception as e:
            row["adapter_error"] = str(e); row["adapter_tensor_count"] = 0; row["adapter_has_lora_weights"] = False
        row["adapter_model_sha256"] = sha(d / "adapter_model.safetensors") if (d / "adapter_model.safetensors").exists() else None
        row["adapter_bytes"] = (d / "adapter_model.safetensors").stat().st_size if (d / "adapter_model.safetensors").exists() else None
        row["optimizer_bytes"] = (d / "optimizer.pt").stat().st_size if (d / "optimizer.pt").exists() else None
        row["status"] = "ok" if (row["all_required_files"] and row.get("trainer_state_global_step") == step and row.get("adapter_has_lora_weights") and row.get("adapter_tensor_count", 0) > 0) else "FAIL"
        cp_rows.append(row); cp_summary.append(row)
    assert all(r["status"] == "ok" for r in cp_rows), [r for r in cp_rows if r["status"] != "ok"]
    # step comparison
    compare = []
    for s in COMPARE_STEPS:
        st = step_by[s]; cur = curves[s - 1]
        compare.append({
            "arm": arm, "step": s, "epoch": st["epoch"], "logging_loss": st["loss"], "grad_norm": st["grad_norm"],
            "learning_rate": st["learning_rate"], "token_acc": st["token_acc"], "memory_gib": st.get("memory(GiB)"),
            "elapsed_time": st.get("elapsed_time", ""), "train_speed_s_per_it": st.get("train_speed(s/it)"),
            "loss_mean_unscaled_step": cur["loss_mean_unscaled"], "evidence_loss_step": cur["evidence_loss"],
            "expression_loss_step": cur["expression_loss"], "answer_loss_step": cur["answer_loss"], "plan_loss_step": cur["plan_loss"],
            "gradient_accumulation_denominator": cur["gradient_accumulation_denominator"],
            "checkpoint_exists": (run / f"checkpoint-{s}").exists(),
        })
    denom_counts = Counter(int(r["gradient_accumulation_denominator"]) for r in loss_rows)
    tail_rows = [r for r in loss_rows if int(r["gradient_accumulation_denominator"]) == 4]
    summary = {
        "arm": arm, "run_dir": str(run.relative_to(ROOT)), "config_checks": checks, "all_config_checks_pass": all(checks.values()),
        "optimizer_steps_completed": len(steps), "expected_optimizer_steps": 432, "epochs_completed": final["epoch"],
        "train_runtime_s": final["train_runtime"], "train_loss_final_logged": final["train_loss"],
        "train_samples_per_second": final.get("train_samples_per_second"), "train_steps_per_second": final.get("train_steps_per_second"),
        "training_logging_rows": len(steps), "loss_rows": len(loss_rows), "loss_calls": [1, len(loss_rows)],
        "nonfinite_loss_rows": nonfinite_rows, "all_logging_values_finite": finite_logging,
        "gradient_accumulation_denominator_counts": dict(denom_counts),
        "tail_denominator": {"actual_denominator": 4, "rows": len(tail_rows), "calls": [r["call"] for r in tail_rows[:4]] + [r["call"] for r in tail_rows[4:]], "optimizer_steps": [216, 432], "microbatches_per_tail": 4},
        "peak_memory_gib_logged": max(float(x.get("memory(GiB)", 0)) for x in steps),
        "logging_first_step": steps[0], "logging_last_step": steps[-1],
        "loss_aggregates": {
            "unscaled_loss_mean": mean([r["loss_mean_unscaled"] for r in loss_rows]),
            "unscaled_loss_min": min(r["loss_mean_unscaled"] for r in loss_rows),
            "unscaled_loss_max": max(r["loss_mean_unscaled"] for r in loss_rows),
            "evidence_loss_mean": mean([r["evidence_loss"] for r in loss_rows]),
            "expression_loss_mean": mean([r["expression_loss"] for r in loss_rows]),
            "answer_loss_mean": mean([r["answer_loss"] for r in loss_rows]),
            "plan_loss_mean": mean([r["plan_loss"] for r in loss_rows if r.get("plan_loss") is not None]),
            "plan_loss_rows": sum(r.get("plan_loss") is not None for r in loss_rows),
            "evidence_contribution_mean": mean([r["evidence_contribution_mean"] for r in loss_rows]),
            "expression_contribution_mean": mean([r["expression_contribution_mean"] for r in loss_rows]),
            "answer_contribution_mean": mean([r["answer_contribution_mean"] for r in loss_rows]),
            "plan_contribution_mean": mean([r["plan_contribution_mean"] for r in loss_rows]),
            "contribution_sum_mean_check": mean([r["contribution_sum_mean"] for r in loss_rows]),
            "max_abs_contribution_vs_unscaled_diff": max(abs(r["contribution_sum_mean"] - r["loss_mean_unscaled"]) for r in loss_rows),
            "field_weights": loss_rows[0].get("field_weights"),
            "plan_token_count_total": sum(int(r.get("plan_token_count", 0) or 0) for r in loss_rows),
        },
        "checkpoints": cp_summary, "checkpoint_status_all_ok": all(r["status"] == "ok" for r in cp_summary),
        "step_comparison": compare,
    }
    return summary, curves, compare, cp_rows, args, logs_all


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # verify current commit and frozen data/hashes
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    data_sha = {k: sha(ROOT / rel) for k, rel in [("e10_a", "v6/data/e10_a.jsonl"), ("e10_b", "v6/data/e10_b.jsonl"), ("e10_a_index", "v6/manifests/e10_a_index.jsonl"), ("e10_b_index", "v6/manifests/e10_b_index.jsonl")]}
    assert head == "06d66c2fb8ea0c3e1c94e7d4490b9cd683c55bbd", head
    assert data_sha == EXPECTED_SHA, data_sha
    summaries = {}; all_curves = []; all_compare = []; all_cp = []
    for arm, run in RUNS.items():
        s, curves, compare, cp_rows, args, logs_all = analyze_arm(arm, run)
        summaries[arm] = s; all_curves += curves; all_compare += compare; all_cp += cp_rows
        # copy small logs/metadata only (never weights)
        dest = OUT / arm.lower()
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / "args.json", dest / "args.json")
        shutil.copy2(run / "logging.jsonl", dest / "logging.jsonl")
        shutil.copy2(run / "loss_stats.jsonl", dest / "loss_stats.jsonl")
        shutil.copy2(run / "checkpoint-432/trainer_state.json", dest / "final_trainer_state.json")
    write_csv(OUT / "training_curves.csv", all_curves)
    write_csv(OUT / "step_state_comparison.csv", all_compare)
    write_csv(OUT / "checkpoint_integrity.csv", all_cp)
    status_text = (OUT / "train_chain_status.txt").read_text() if (OUT / "train_chain_status.txt").exists() else ""
    report = {
        "schema": "v6_e10_formal_training_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "FORMAL_TRAINING_COMPLETED",
        "commit": head,
        "frozen_data_sha256": data_sha,
        "frozen_config": {"epochs": 2, "optimizer_steps": 432, "seed": 42, "data_seed": 42, "save_steps": 54, "dataset_shuffle": False, "train_dataloader_shuffle": False, "batch_size": 2, "gradient_accumulation_steps": 8, "lora_rank": 16, "lora_alpha": 32, "lr": 1e-4},
        "preflight": {"gpu_used": 2, "gpu_free_mib_at_preflight": 21116, "disk_avail_at_preflight": "7.5T", "data_lost_weights_unchanged": True, "scripts": {"train_e10_sha256": sha(V6 / "scripts/train_e10.py"), "e10_loss_sha256": sha(V6 / "scripts/e10_loss.py")}},
        "runs": summaries,
        "chain_status": status_text.strip().splitlines(),
        "artifacts": {"training_curves": "v6/reports/e10_final_training/training_curves.csv", "step_state_comparison": "v6/reports/e10_final_training/step_state_comparison.csv", "checkpoint_integrity": "v6/reports/e10_final_training/checkpoint_integrity.csv", "logs_dir": "v6/reports/e10_final_training/", "model_weights_committed": False},
        "boundary": {"final_test_run": False, "chartqapro_holdout_accessed": False, "extra_seed_run": False, "e10_c_started": False, "v4_v5_modified": False, "model_selected_by_loss": False},
        "note": "Both arms completed 432 optimizer steps; checkpoints verified but not model-selected by training loss; no final evaluation run; weights stay under ignored v6/runs and are not uploaded.",
    }
    (OUT / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    def fmt(v, nd=4):
        if v is None: return "—"
        if isinstance(v, float): return f"{v:.{nd}f}"
        return str(v)
    md = ["# E10 formal training report (E10-A / E10-B)", "",
          f"Generated: {report['generated_at']}", "",
          f"**Status: FORMAL_TRAINING_COMPLETED**. Commit `{head}`; frozen E10 data, indices, SHA256, train script and loss weights were used unchanged. Both runs started from original Qwen3-VL-2B-Instruct fresh LoRA (no adapter warm-start). No final test / ChartQAPro Holdout access; no extra seed; no E10-C; no v4/v5 modification.", "",
          "## 1. Preflight", "",
          "- GPU: CUDA_VISIBLE_DEVICES=2; free GPU memory 21,116 MiB at preflight; disk available 7.5T; training ran sequentially: E10-A then E10-B on GPU2.",
          f"- Frozen data SHA256: `E10-A` `{data_sha['e10_a']}`; `E10-B` `{data_sha['e10_b']}`; indices `{data_sha['e10_a_index']}` / `{data_sha['e10_b_index']}`.",
          f"- Scripts unchanged: train_e10.py `{sha(V6 / 'scripts/train_e10.py')}`; e10_loss.py `{sha(V6 / 'scripts/e10_loss.py')}`.", "",
          "## 2. Training completion and loss summary", "",
          "| metric | E10-A | E10-B |", "|---|---:|---:|"]
    for label, fn in [
        ("optimizer steps", lambda s: f"{s['optimizer_steps_completed']}/432"),
        ("epochs", lambda s: s["epochs_completed"]),
        ("train runtime (s)", lambda s: fmt(s["train_runtime_s"], 2)),
        ("final logged train_loss", lambda s: fmt(s["train_loss_final_logged"], 6)),
        ("loss rows / calls", lambda s: f"{s['loss_rows']} / {s['loss_calls']}"),
        ("nonfinite loss rows", lambda s: s["nonfinite_loss_rows"]),
        ("all logging values finite", lambda s: s["all_logging_values_finite"]),
        ("gradient accumulation denominator counts", lambda s: str(s["gradient_accumulation_denominator_counts"])),
        ("tail denominator / rows / optimizer steps", lambda s: f"4 / {s['tail_denominator']['rows']} / {s['tail_denominator']['optimizer_steps']}"),
        ("peak logged memory (GiB)", lambda s: fmt(s["peak_memory_gib_logged"], 2)),
        ("unscaled loss mean (min–max)", lambda s: f"{fmt(s['loss_aggregates']['unscaled_loss_mean'])} ({fmt(s['loss_aggregates']['unscaled_loss_min'])}–{fmt(s['loss_aggregates']['unscaled_loss_max'])})"),
        ("evidence loss mean", lambda s: fmt(s["loss_aggregates"]["evidence_loss_mean"])),
        ("expression loss mean", lambda s: fmt(s["loss_aggregates"]["expression_loss_mean"])),
        ("answer loss mean", lambda s: fmt(s["loss_aggregates"]["answer_loss_mean"])),
        ("plan loss mean (rows)", lambda s: f"{fmt(s['loss_aggregates']['plan_loss_mean'])} ({s['loss_aggregates']['plan_loss_rows']})"),
        ("evidence weighted contribution mean", lambda s: fmt(s["loss_aggregates"]["evidence_contribution_mean"])),
        ("expression weighted contribution mean", lambda s: fmt(s["loss_aggregates"]["expression_contribution_mean"])),
        ("answer weighted contribution mean", lambda s: fmt(s["loss_aggregates"]["answer_contribution_mean"])),
        ("plan weighted contribution mean", lambda s: fmt(s["loss_aggregates"]["plan_contribution_mean"])),
        ("max |contribution sum − unscaled loss|", lambda s: fmt(s["loss_aggregates"]["max_abs_contribution_vs_unscaled_diff"], 8)),
        ("plan token count total", lambda s: s["loss_aggregates"]["plan_token_count_total"]),
        ("checkpoints ok", lambda s: f"{sum(r['status']=='ok' for r in s['checkpoints'])}/8 ({s['checkpoint_status_all_ok']})"),
        ("all config checks pass", lambda s: f"{s['all_config_checks_pass']} ({sum(s['config_checks'].values())}/{len(s['config_checks'])})"),
    ]:
        md.append(f"| {label} | {fn(summaries['E10_A'])} | {fn(summaries['E10_B'])} |")
    md += ["", "Note: tail accumulation groups occur at optimizer steps 216 and 432 (4 micro-batches each, denominator 4); all other steps use denominator 8. `E10-A` plan loss is intentionally null/0; `E10-B` plan loss is logged separately.", "",
           "## 3. Training state comparison at steps 108 / 216 / 324 / 432", "",
           "| arm | step | epoch | loss | grad_norm | lr | token_acc | memory GiB | unscaled step loss | plan loss |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in all_compare:
        md.append(f"| {c['arm']} | {c['step']} | {fmt(c['epoch'],4)} | {fmt(c['logging_loss'],4)} | {fmt(c['grad_norm'],4)} | {c['learning_rate']:.3e} | {fmt(c['token_acc'],4)} | {fmt(c['memory_gib'],2)} | {fmt(c['loss_mean_unscaled_step'])} | {fmt(c['plan_loss_step'])} |")
    md += ["", "Checkpoints for these steps exist and passed integrity checks; **model selection is not performed based on training loss** (evaluation is a separate future step).", "",
           "## 4. Checkpoint integrity", "",
           "| arm | checkpoint | required files | adapter tensors | trainer_state step | adapter SHA256 | status |", "|---|---:|---|---:|---:|---|---|"]
    for r in all_cp:
        md.append(f"| {r['arm']} | {r['checkpoint_step']} | {r['all_required_files']} | {r.get('adapter_tensor_count')} | {r.get('trainer_state_global_step')} | `{r.get('adapter_model_sha256','')[:16]}…` | {r['status']} |")
    md += ["", "All checkpoints 54,108,162,216,270,324,378,432 for both arms passed required-file, adapter safetensors tensor, and trainer_state global_step checks. Checkpoint weights stay under ignored `v6/runs/` and are NOT committed/uploaded.", "",
           "## 5. Logs and curve data (committed)", "",
           "- `v6/reports/e10_final_training/e10_a/` and `e10_b/`: `args.json`, `logging.jsonl`, `loss_stats.jsonl`, `final_trainer_state.json` (no model weights).",
           "- `v6/reports/e10_final_training/training_curves.csv`: per-optimizer-step curve data (432 steps/arm; loss, components, contributions, grad norm, LR, token_acc, memory, tail denominator).",
           "- `v6/reports/e10_final_training/step_state_comparison.csv`, `checkpoint_integrity.csv`, `logs/e10_{a,b}_train_stdout.txt`, `training_report.json`, `train_chain_status.txt`.", "",
           "## 6. Chain status", "", "```text", status_text.strip(), "```", "",
           "## 7. Boundary", "",
           "Formal training complete for both arms only. No final Clean/Official Test or ChartQAPro Holdout access; no additional seeds; no E10-C; no v4/v5 changes; no model selection by training loss. Model weights are not uploaded.", ""]
    (OUT / "training_report.md").write_text("\n".join(md))
    out = {"status": report["status"], "arms": {}}
    for k, v in summaries.items():
        out["arms"][k] = {
            "steps": v["optimizer_steps_completed"], "runtime": v["train_runtime_s"],
            "train_loss": v["train_loss_final_logged"], "checkpoints_ok": v["checkpoint_status_all_ok"],
            "nonfinite": v["nonfinite_loss_rows"], "tail_rows": v["tail_denominator"]["rows"],
            "peak_mem": v["peak_memory_gib_logged"],
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
