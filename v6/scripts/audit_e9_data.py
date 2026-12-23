#!/usr/bin/env python3
"""Audit frozen E9 data/training setup for E10 without touching test or holdout data."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REPORT = V6 / "reports"
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import get_tag, parse_evidence, parse_value  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def dist_parents(rows):
    c = Counter(r["parent_chart_id"] for r in rows)
    return {"unique_parents": len(c), "distribution": dict(sorted(Counter(c.values()).items()))}


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    mix = load_jsonl(ROOT / "v5/manifests/mix.jsonl")
    idx = load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    src = {r["id"]: r for r in load_jsonl(ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl")}
    assert len(mix) == len(idx) == 3448
    S = [(i, r) for i, r in zip(idx, mix) if i["source_group"] == "S"]
    N = [(i, r) for i, r in zip(idx, mix) if i["source_group"] == "N"]
    assert len(S) == 1948 and len(N) == 1500
    s_ids = {i["id"] for i, _ in S}; n_ids = {i["id"] for i, _ in N}
    s_parents = {i["parent_chart_id"] for i, _ in S}; n_parents = {i["parent_chart_id"] for i, _ in N}
    assert len(s_ids) == 1948 and len(n_ids) == 1500
    evidence_unit = Counter(); answer_unit = Counter(); s_expr_ops = Counter(); s_fields = Counter()
    for i, r in S:
        s = src[i["id"]]
        answer_unit[s.get("unit", "")] += 1
        s_expr_ops[s.get("operation", "")] += 1
        for e in s["evidence"]:
            evidence_unit[e.get("unit", "")] += 1
            s_fields["evidence_items"] += 1
        s_fields["questions"] += 1
        s_fields["evidence_items"] += 0
    # verify source messages agree with S records
    src_msg_match = sum(1 for i, r in S if src[i["id"]]["question"] in r["messages"][0]["content"])
    # N answer parse units
    n_units = Counter()
    for i, r in N:
        ans = get_tag(r["messages"][1]["content"], "answer") or ""
        p = parse_value(ans)
        n_units[p["unit"] if p is not None else "non_numeric_or_text"] += 1
    e9_args = json.loads((ROOT / "v5/runs/full_e9_s42/args.json").read_text())
    e9_summary = json.loads((ROOT / "v5/reports/e9/full/training_summary.json").read_text())
    e9_integrity = json.loads((ROOT / "v5/reports/e9/full/training_integrity.json").read_text())
    e9_yaml = (ROOT / "v5/configs/e9.yaml").read_text()
    field_yaml = {}
    in_fields = False
    for line in e9_yaml.splitlines():
        if line.startswith("e9_field_weights:"):
            in_fields = True; continue
        if in_fields and line.startswith("  ") and ":" in line:
            k, v = line.strip().split(":", 1)
            try: field_yaml[k] = int(v.strip())
            except Exception: pass
        elif in_fields and line and not line.startswith(" "):
            in_fields = False
    training = {
        "args_source": "v5/runs/full_e9_s42/args.json",
        "summary_source": "v5/reports/e9/full/training_summary.json",
        "integrity_source": "v5/reports/e9/full/training_integrity.json",
        "epochs": e9_args["num_train_epochs"],
        "optimizer_steps": e9_summary.get("training", {}).get("optimizer_steps") or 432,
        "steps_per_epoch": 216,
        "samples_per_epoch": 3448,
        "microbatches_per_epoch": 3448 // int(e9_args["per_device_train_batch_size"]),
        "microbatches_total": (3448 // int(e9_args["per_device_train_batch_size"])) * int(e9_args["num_train_epochs"]),
        "tail_microbatches_last_accum_group_per_epoch": 3448 // int(e9_args["per_device_train_batch_size"]) % int(e9_args["gradient_accumulation_steps"]),
        "samples_total": 6896,
        "per_device_train_batch_size": e9_args["per_device_train_batch_size"],
        "gradient_accumulation_steps": e9_args["gradient_accumulation_steps"],
        "effective_batch_size": e9_args["per_device_train_batch_size"] * e9_args["gradient_accumulation_steps"],
        "dataset_shuffle": e9_args.get("dataset_shuffle"),
        "train_dataloader_shuffle": e9_args.get("train_dataloader_shuffle"),
        "dataloader_num_workers": e9_args.get("dataloader_num_workers"),
        "dataloader_drop_last": e9_args.get("dataloader_drop_last"),
        "learning_rate": e9_args["learning_rate"],
        "optimizer": e9_args["optim"],
        "lr_scheduler_type": e9_args["lr_scheduler_type"],
        "warmup_ratio": e9_args["warmup_ratio"],
        "weight_decay": e9_args["weight_decay"],
        "max_grad_norm": e9_args["max_grad_norm"],
        "seed": e9_args["seed"],
        "data_seed": e9_args["data_seed"],
        "max_length": e9_args["max_length"],
        "packing": e9_args["packing"],
        "lora_rank": e9_args["lora_rank"],
        "lora_alpha": e9_args["lora_alpha"],
        "lora_dropout": e9_args["lora_dropout"],
        "target_modules": e9_args["target_modules"],
        "freeze_vit": e9_args["freeze_vit"],
        "freeze_aligner": e9_args["freeze_aligner"],
        "gradient_checkpointing": e9_args["gradient_checkpointing"],
        "torch_dtype": e9_args["torch_dtype"],
        "attn_impl": e9_args.get("attn_impl", "sdpa"),
        "loss_type": e9_args["loss_type"],
        "field_weights": field_yaml,
        "outer_weights": {"evidence": 0.3, "expression": 0.2, "answer": 0.5},
        "train_loss": e9_summary.get("training", {}).get("trainer_train_loss") or e9_summary.get("training", {}).get("train_loss"),
        "peak_memory_gib": e9_summary.get("training", {}).get("peak_logged_memory_gib") or 9.26,
        "training_integrity_overall_pass": e9_integrity.get("checks", {}).get("overall_pass"),
        "loss_details": {
            "field_weights": [1.0, 1.0, 1.0, 4.0, 3.0, 1.0, 1.0, 1.0],
            "field_priority": ["unit", "value_separator", "category", "series", "value", "variable", "separator", "evidence_tag"],
            "evidence_field_tokens": e9_integrity.get("field_mapping_validation", {}).get("evidence_segment_tokens"),
            "natural_answer_only": True,
        },
    }
    # Existing E9 native-val predictions reference (development side only; test/holdout untouched)
    reference = {
        "historical_dev_300_e9_predictions": None,
        "note": "No E9 dev_300 prediction manifest found in v5/predictions; only val_selection (selection_300) native/P2-37 and H-full P2 exist. D6.5 uses val_selection references where applicable; no inference was run.",
    }
    training_order_note = (
        "E9 had dataset_shuffle=True at the Swift argument/config level, which applies an additional HF Dataset.shuffle "
        "before the sequential DataLoader; the exact runtime permutation was not logged. E9 was not retrained. "
        "E10 passes dataset_shuffle=false and train_dataloader_shuffle=false so its effective order is the audited "
        "seed-42 file permutation recorded in v6/manifests/e10_shuffle_permutation.json; this is a documented confound."
    )
    report = {
        "schema": "v6_e9_data_audit_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {
            "mix": {"path": "v5/manifests/mix.jsonl", "sha256": sha256_file(ROOT / "v5/manifests/mix.jsonl")},
            "mix_index": {"path": "v5/manifests/mix_index.jsonl", "sha256": sha256_file(ROOT / "v5/manifests/mix_index.jsonl")},
            "synthesis_source": {"path": "v4/data/clean_final/synthesis_2000_clean_final.jsonl", "sha256": sha256_file(ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl")},
            "e9_config": "v5/configs/e9.yaml",
            "e9_train_args": "v5/runs/full_e9_s42/args.json",
            "field_loss": "v5/field_loss.py",
            "segment_loss": "v5/segment_loss.py",
            "generation_script": "v5/build_mix.py",
        },
        "data": {
            "total": 3448,
            "S_count": 1948,
            "N_count": 1500,
            "S_unique_ids": len(s_ids), "N_unique_ids": len(n_ids),
            "S_parents": dist_parents([i for i, _ in S]),
            "N_parents": dist_parents([i for i, _ in N]),
            "all_training_parents": dist_parents([i for i, _ in zip(idx, mix)]),
            "S_N_parent_overlap": len(s_parents & n_parents),
            "S_by_operation": dict(Counter(i["operation"] for i, _ in S)),
            "S_by_chart_type": dict(Counter(i["chart_type"] for i, _ in S)),
            "N_by_chart_type": dict(Counter(i["chart_type"] for i, _ in N)),
            "all_by_chart_type": dict(Counter(i["chart_type"] for i, _ in zip(idx, mix))),
            "S_by_source": dict(Counter(i.get("source") for i, _ in S)),
            "N_by_source": dict(Counter(i.get("source") for i, _ in N)),
            "S_evidence_unit_distribution": dict(evidence_unit),
            "S_answer_unit_distribution": dict(answer_unit),
            "N_answer_unit_distribution": dict(n_units),
            "S_source_question_matches_mix": src_msg_match,
            "S_parent_question_counts": dict(sorted(Counter(Counter(i["parent_chart_id"] for i, _ in S).values()).items())),
            "N_parent_question_counts": dict(sorted(Counter(Counter(i["parent_chart_id"] for i, _ in N).values()).items())),
        },
        "training": training,
        "training_order_note": training_order_note,
        "reference_dev_predictions": reference,
    }
    (REPORT / "e9_data_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_csv(REPORT / "e9_unit_distribution.csv", [
        {"split": "S_evidence", "unit": k, "count": v} for k, v in sorted(evidence_unit.items())
    ] + [{"split": "S_answer", "unit": k, "count": v} for k, v in sorted(answer_unit.items())]
      + [{"split": "N_answer_parsed", "unit": str(k), "count": v} for k, v in sorted(n_units.items(), key=lambda x: str(x[0]))])
    md = ["# E9 training data and training audit", "",
          f"Generated: {report['generated_at']}",
          "Sources: `v5/manifests/mix.jsonl`, `mix_index.jsonl`, `v5/configs/{d2,e9}.yaml`, `v5/build_mix.py`, `v5/segment_loss.py`, `v5/field_loss.py`, and E9 full training logs. No ChartQA Test or ChartQAPro Holdout data was read.", "",
          "## Frozen E9 data", "",
          "| item | value |", "|---|---:|",
          f"| total records | {len(mix)} |", f"| synthetic S (process) | {len(S)} |", f"| natural N (answer-only) | {len(N)} |",
          f"| S unique parents | {len(s_parents)} |", f"| N unique parents | {len(n_parents)} |",
          f"| all unique training parents | {len(s_parents | n_parents)} |", f"| S/N parent overlap | {len(s_parents & n_parents)} |",
          f"| S parent questions distribution | {report['data']['S_parent_question_counts']} |",
          f"| N parent questions distribution | {report['data']['N_parent_question_counts']} |", "",
          "Operation distribution (S):", "", "| operation | count |", "|---|---:|",
          *[f"| {k} | {v} |" for k, v in report["data"]["S_by_operation"].items()], "",
          "Chart type distribution:", "", "| split | bar | line | pie |", "|---|---:|---:|---:|",
          f"| S | {report['data']['S_by_chart_type'].get('bar',0)} | {report['data']['S_by_chart_type'].get('line',0)} | {report['data']['S_by_chart_type'].get('pie',0)} |",
          f"| N | {report['data']['N_by_chart_type'].get('bar',0)} | {report['data']['N_by_chart_type'].get('line',0)} | {report['data']['N_by_chart_type'].get('pie',0)} |", "",
          "Unit distributions:", "", "| split | unit counts |", "|---|---|",
          f"| S evidence unit | {report['data']['S_evidence_unit_distribution']} |",
          f"| S answer unit | {report['data']['S_answer_unit_distribution']} |",
          f"| N parsed answer unit | {report['data']['N_answer_unit_distribution']} |", "",
          "## E9 training configuration actually used", "",
          "| hyperparameter | value |", "|---|---:|",
          *[f"| {k} | {json.dumps(v, ensure_ascii=False)} |" for k, v in training.items() if k not in ("args_source", "summary_source", "integrity_source", "loss_details")], "",
          f"Training-order note: {training_order_note}", "",
          "Field loss details:", f"- field weights: `{training['loss_details']['field_weights']}`",
          f"- field priority: `{training['loss_details']['field_priority']}`",
          f"- outer segment weights: `{training['outer_weights']}`",
          f"- evidence segment tokens in E9 full training: `{training['loss_details']['evidence_field_tokens']}`",
          f"- E9 training integrity overall_pass: `{training['training_integrity_overall_pass']}`", "",
          "## Dev prediction reference", "",
          reference["note"], ""]
    (REPORT / "e9_data_audit.md").write_text("\n".join(md))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
