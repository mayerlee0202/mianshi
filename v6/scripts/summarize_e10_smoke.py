#!/usr/bin/env python3
"""Summarize the 5-optimizer-step E10-A/B smoke runs (no formal training)."""
import json
import shutil
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
OUT = V6 / "reports/e10_smoke"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def ordered_unique(rows, key):
    out = []
    for r in rows:
        if r.get(key) not in out:
            out.append(r.get(key))
    return out


def summarize(arm):
    run = V6 / f"runs/smoke_e10_{arm}_s42"
    rows = load_jsonl(run / "loss_stats.jsonl")
    logs = load_jsonl(run / "logging.jsonl")
    args = json.loads((run / "args.json").read_text())
    trainer_log = [r for r in logs if "log_history" in r][-1]
    hist = trainer_log["log_history"]
    steps = [r for r in hist if "loss" in r and r.get("step") is not None]
    final = [r for r in hist if "train_runtime" in r][-1]
    diffs = [abs(r["contribution_sum_mean"] - r["loss_mean_unscaled"]) for r in rows]
    summary = {
        "schema": "v6_e10_smoke_v1",
        "arm": arm,
        "loss_type": args.get("loss_type"),
        "dataset": args.get("dataset")[0] if isinstance(args.get("dataset"), list) else args.get("dataset"),
        "dataset_shuffle": args.get("dataset_shuffle"),
        "train_dataloader_shuffle": args.get("train_dataloader_shuffle"),
        "num_train_epochs": args.get("num_train_epochs"),
        "max_steps": args.get("max_steps"),
        "per_device_train_batch_size": args.get("per_device_train_batch_size"),
        "gradient_accumulation_steps": args.get("gradient_accumulation_steps"),
        "seed": args.get("seed"),
        "data_seed": args.get("data_seed"),
        "optimizer_steps_completed": len(steps),
        "loss_call_rows": len(rows),
        "calls": [rows[0]["call"], rows[-1]["call"]] if rows else None,
        "gradient_accumulation_denominators": ordered_unique(rows, "gradient_accumulation_denominator"),
        "nonfinite_rows": sum(bool(r.get("nonfinite")) for r in rows),
        "loss_mean_unscaled": {"mean": sum(r["loss_mean_unscaled"] for r in rows) / len(rows), "min": min(r["loss_mean_unscaled"] for r in rows), "max": max(r["loss_mean_unscaled"] for r in rows)},
        "loss_mean_scaled": {"mean": sum(r["loss_mean_scaled"] for r in rows) / len(rows)},
        "max_contribution_vs_loss_abs_diff": max(diffs) if diffs else None,
        "plan_token_count_total": sum(r.get("plan_token_count", 0) for r in rows),
        "plan_loss_rows": sum(r.get("plan_loss") is not None for r in rows),
        "plan_contribution_mean_rows_positive": sum((r.get("plan_contribution_mean") or 0) > 0 for r in rows),
        "token_totals": {k: sum(r.get(k, 0) for r in rows) for k in ["evidence_token_count", "expression_token_count", "answer_only_token_count", "plan_token_count"]},
        "trainer_steps": steps,
        "trainer_final": final,
        "peak_memory_gib": trainer_log.get("memory"),
        "saved_checkpoint": trainer_log.get("last_model_checkpoint"),
        "saved_checkpoint_committed": False,
        "note": "5-step smoke only; not an experiment result; checkpoint under ignored v6/runs is not committed.",
    }
    return summary, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for arm in ["a", "b"]:
        s, rows = summarize(arm)
        summaries[arm] = s
        (OUT / f"smoke_e10_{arm}.json").write_text(json.dumps(s, ensure_ascii=False, indent=2) + "\n")
        with open(OUT / f"e10_{arm}_loss_stats.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = ["# E10-A / E10-B 5-step smoke test", "",
          "Status: smoke only; **no formal E10 training was started**. Both arms ran 5 optimizer steps on a real Qwen3-VL-2B LoRA model with the production E10 loss wrappers.", "",
          "| check | E10-A | E10-B |", "|---|---:|---:|"]
    def row(name, fn):
        return f"| {name} | {fn(summaries['a'])} | {fn(summaries['b'])} |"
    md += [
        row("loss_type", lambda s: f"`{s['loss_type']}`"),
        row("optimizer steps completed", lambda s: s["optimizer_steps_completed"]),
        row("loss calls (micro-batches)", lambda s: s["loss_call_rows"]),
        row("dataset_shuffle / train_dataloader_shuffle", lambda s: f"{s['dataset_shuffle']} / {s['train_dataloader_shuffle']}"),
        row("gradient accumulation denominator", lambda s: s["gradient_accumulation_denominators"]),
        row("nonfinite loss rows", lambda s: s["nonfinite_rows"]),
        row("max |contribution_sum - unscaled loss|", lambda s: f"{s['max_contribution_vs_loss_abs_diff']:.3e}"),
        row("plan token count total", lambda s: s["plan_token_count_total"]),
        row("plan loss rows", lambda s: s["plan_loss_rows"]),
        row("train_loss", lambda s: s["trainer_final"].get("train_loss")),
        row("train_runtime (s)", lambda s: s["trainer_final"].get("train_runtime")),
        row("peak memory (GiB)", lambda s: f"{s['peak_memory_gib']:.2f}" if s.get("peak_memory_gib") else "n/a"),
        row("saved checkpoint", lambda s: "checkpoint-5 (ignored, not committed)"),
        "", "Per-step trainer log (A/B):", "",
    ]
    for arm in ["a", "b"]:
        md.append(f"- E10-{arm.upper()}: " + "; ".join(f"step {x['step']} loss={x['loss']:.4f} grad_norm={x['grad_norm']:.4f}" for x in summaries[arm]["trainer_steps"]))
    md += ["", "Smoke artifacts: `v6/reports/e10_smoke/smoke_e10_{a,b}.json` and `v6/reports/e10_smoke/e10_{a,b}_loss_stats.jsonl`. Checkpoints stay under ignored `v6/runs/`.", ""]
    (OUT / "smoke_report.md").write_text("\n".join(md))
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
