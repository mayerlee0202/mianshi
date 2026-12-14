#!/usr/bin/env python3
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
R = ROOT / "v5/reports"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_tests():
    text = (R / "loss_tests.txt").read_text(errors="ignore")
    m = re.search(r"Ran (\d+) tests?", text)
    ok = bool(re.search(r"^OK$", text, flags=re.M)) and not re.search(r"^FAILED", text, flags=re.M)
    n = int(m.group(1)) if m else 0
    return {"tests_run": n, "status": "OK" if ok else "FAILED", "passed": ok and n > 0}


def main():
    checks = {}
    grad = json.loads((R / "gradient_equivalence.json").read_text())
    smoke = json.loads((R / "smoke_report.json").read_text())
    integrity = json.loads((R / "mix_integrity.json").read_text())
    cfg_text = (ROOT / "v5/configs/d2.yaml").read_text()
    cfg = {}
    for line in cfg_text.splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            cfg[k.strip()] = v.strip().strip("[]")

    tests = parse_tests()
    checks["unit_tests"] = {"pass": tests["passed"], **tests, "source": "v5/reports/loss_tests.txt"}

    mix_rows = [json.loads(l) for l in open(ROOT / "v5/manifests/mix.jsonl") if l.strip()]
    mix_idx = [json.loads(l) for l in open(ROOT / "v5/manifests/mix_index.jsonl") if l.strip()]
    mix_hash = sha(ROOT / "v5/manifests/mix.jsonl")
    idx_hash = sha(ROOT / "v5/manifests/mix_index.jsonl")
    checks["formal_dataset"] = {
        "pass": len(mix_rows) == 3448 == len(mix_idx) == integrity["n"] and mix_hash == integrity["hashes"]["mix_sha256"] and idx_hash == integrity["hashes"]["index_sha256"],
        "dataset_lines": len(mix_rows),
        "index_lines": len(mix_idx),
        "mix_sha256": mix_hash,
        "index_sha256": idx_hash,
        "declared_mix_sha256": integrity["hashes"]["mix_sha256"],
        "S": sum(x["source_group"] == "S" for x in mix_idx),
        "N": sum(x["source_group"] == "N" for x in mix_idx),
    }

    bs = int(cfg["per_device_train_batch_size"])
    ga = int(cfg["gradient_accumulation_steps"])
    epochs = int(cfg["num_train_epochs"])
    n = len(mix_rows)
    batches_per_epoch = math.ceil(n / bs)
    full_windows = batches_per_epoch // ga
    tail_microbatches = batches_per_epoch % ga
    updates_per_epoch = full_windows + (1 if tail_microbatches else 0)
    total_updates = updates_per_epoch * epochs
    tail_samples = tail_microbatches * bs
    checks["formal_training_steps"] = {
        "pass": n == 3448 and bs == 2 and ga == 8 and epochs == 2 and total_updates == 432 and tail_microbatches == 4 and tail_samples == 8,
        "dataset": "v5/manifests/mix.jsonl",
        "samples": n,
        "batch_size": bs,
        "gradient_accumulation_steps": ga,
        "epochs": epochs,
        "batches_per_epoch": batches_per_epoch,
        "full_updates_per_epoch": full_windows,
        "tail_microbatches_per_epoch": tail_microbatches,
        "tail_samples_per_epoch": tail_samples,
        "updates_per_epoch": updates_per_epoch,
        "total_updates": total_updates,
        "tail_normalization_denominator": tail_microbatches,
        "tail_note": "final update has 4 micro-batches x 2 samples = 8 samples; SegmentLoss divides by current_gradient_accumulation_steps=4",
    }

    checks["gradient_equivalence"] = {"pass": bool(grad["checks"]["overall_pass"]), **grad["checks"]}
    checks["initial_weights_and_data_order"] = {
        "pass": grad["checks"]["initial_adapter_hash_match_bf16"] and grad["checks"]["initial_adapter_hash_match_fp32"] and grad["checks"]["same_data_order"],
        "initial_adapter_sha256": {
            "bfloat16": {"mix": grad["production_bf16"]["mix"]["initial_adapter_sha256"], "e8": grad["production_bf16"]["e8"]["initial_adapter_sha256"]},
            "float32": {"mix": grad["fp32_control"]["mix"]["initial_adapter_sha256"], "e8": grad["fp32_control"]["e8"]["initial_adapter_sha256"]},
        },
        "main_ids": grad["data"]["main_ids"],
        "main_groups": grad["data"]["main_groups"],
        "tail_ids": grad["data"]["tail_ids"],
        "dataset_sha256": grad["data"]["dataset_sha256"],
        "dataset_order": "same fixed 8-sample file for A/B/C and both modes; mix training uses train_dataloader_shuffle=false",
    }

    reload_ok = True
    reload_detail = {}
    for mode in ["mix", "e8"]:
        d = ROOT / f"v5/predictions/adapter_{mode}"
        r = json.loads((d / "reload_check.json").read_text())
        ckpt = ROOT / f"v5/runs/smoke_{mode}_s42/checkpoint-8"
        actual_sha = sha(ckpt / "adapter_model.safetensors") if (ckpt / "adapter_model.safetensors").exists() else None
        ok = r.get("verified") is True and r.get("n_predictions") == 1 and r.get("inference_errors") == 0 and r.get("exit_code") == 0 and actual_sha == r.get("adapter_sha256")
        reload_ok = reload_ok and ok
        reload_detail[mode] = {"pass": ok, "checkpoint": str(ckpt.relative_to(ROOT)), "n_predictions": r.get("n_predictions"), "inference_errors": r.get("inference_errors"), "exit_code": r.get("exit_code"), "adapter_sha256": actual_sha, "matches_reload_record": actual_sha == r.get("adapter_sha256")}
    checks["adapter_reload"] = {"pass": reload_ok, "modes": reload_detail}

    smoke_ok = tests["passed"] and smoke["unit_tests"]["passed"]
    smoke_detail = {}
    for mode in ["mix", "e8"]:
        m = smoke["modes"][mode]
        st = m["segment_stats"]
        ratio = m["train_loss_to_custom_loss_ratio"]
        contrib = sum(st[s]["weighted_contribution_mean"] for s in ["evidence", "expression", "answer"])
        ok = (
            m["gradient_accumulation_denominators"] == [8]
            and abs(ratio - 1.0) <= 0.01
            and m["adapter_reload"].get("verified") is True
            and st["evidence"]["supervised_samples"] == 64
            and st["expression"]["supervised_samples"] == 64
            and st["answer"]["supervised_samples"] == 128
            and st["evidence"]["mean_ce"] is not None
            and st["expression"]["mean_ce"] is not None
            and st["answer"]["mean_ce"] is not None
            and abs(contrib - m["mean_loss_stats"]) <= 1e-5
        )
        smoke_ok = smoke_ok and ok
        smoke_detail[mode] = {"pass": ok, "custom_loss": m["mean_loss_stats"], "trainer_loss": m["train_loss"], "ratio": ratio, "denominators": m["gradient_accumulation_denominators"], "supervised_samples": m["segment_supervised_samples"], "weighted_contribution_sum": round(contrib, 8), "reload_verified": m["adapter_reload"].get("verified")}
    checks["smoke_after_fix"] = {"pass": smoke_ok, "modes": smoke_detail}

    full_dirs = [str(ROOT / f"v5/runs/full_{m}_s42") for m in ["mix", "e8"]]
    checks["no_formal_training_started"] = {"pass": not any(Path(p).exists() for p in full_dirs), "full_run_dirs": full_dirs}
    checks["config_matches_preflight"] = {"pass": Path(ROOT / cfg["dataset_full"]).resolve() == (ROOT / "v5/manifests/mix.jsonl").resolve() and bs == 2 and ga == 8 and epochs == 2}
    checks["overall_pass"] = {"pass": all(v["pass"] for k, v in checks.items() if k != "overall_pass")}
    (R / "preflight_check.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
