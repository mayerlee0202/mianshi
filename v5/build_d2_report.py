#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import segment_from_labels

OUT = ROOT / "v5/reports"
SEGMENTS = ["evidence", "expression", "answer"]


def parse_train(mode):
    log = (ROOT / f"v5/runs/smoke_{mode}_s42/train.log").read_text(errors="ignore")
    mem = [float(x) for x in re.findall(r"memory\(GiB\)': ([0-9.]+)", log)]
    grad = [float(x) for x in re.findall(r"'grad_norm': ([0-9.]+)", log)]
    final = re.findall(r"'train_loss': ([0-9.]+)", log)
    runtime = re.findall(r"'train_runtime': ([0-9.]+)", log)
    m = re.search(r"V5_TRAINER (\S+)", log)
    return {
        "trainer_class": m.group(1) if m else None,
        "train_loss": float(final[-1]) if final else None,
        "peak_memory_gib": max(mem) if mem else None,
        "final_grad_norm": grad[-1] if grad else None,
        "max_grad_norm": max(grad) if grad else None,
        "runtime_s": float(runtime[-1]) if runtime else None,
    }


def parse_tests():
    text = (OUT / "loss_tests.txt").read_text(errors="ignore")
    m = re.search(r"Ran (\d+) tests?", text)
    ok = re.search(r"^OK$", text, flags=re.M)
    failed = re.search(r"^FAILED", text, flags=re.M)
    n = int(m.group(1)) if m else None
    return {
        "source": "v5/reports/loss_tests.txt",
        "tests_run": n,
        "ok_count": len(re.findall(r"\.\.\. ok$", text, flags=re.M)),
        "status": "OK" if ok and not failed else "FAILED",
        "passed": bool(ok and not failed and n is not None and n > 0),
    }


def read_reload(mode):
    path = ROOT / f"v5/predictions/adapter_{mode}/reload_check.json"
    if not path.exists():
        return {"source": str(path.relative_to(ROOT)), "verified": False, "error": "missing reload_check.json"}
    return json.loads(path.read_text())


def segment_report(rows, field_sum, field_mean, sample_count):
    token_count = [sum(r["token_count"][i] for r in rows) for i in range(3)]
    supervised_samples = [sum(r["supervised_samples"][i] for r in rows) for i in range(3)]
    ce_sum = [sum(r["ce_sum"][i] for r in rows) for i in range(3)]
    weighted_sum = [sum(r["weighted_contribution_sum"][i] for r in rows) for i in range(3)]
    result = {}
    for i, name in enumerate(SEGMENTS):
        result[name] = {
            "ce_sum": ce_sum[i],
            "token_count": token_count[i],
            "supervised_samples": supervised_samples[i],
            "mean_ce": ce_sum[i] / token_count[i] if token_count[i] else None,
            "weighted_contribution_sum": weighted_sum[i],
            "weighted_contribution_mean": weighted_sum[i] / sample_count if sample_count else None,
        }
    return result, token_count, supervised_samples, ce_sum, weighted_sum


def main():
    smoke_ids = [json.loads(l) for l in open(ROOT / "v5/manifests/mix_smoke_index.jsonl") if l.strip()]
    first_batch = [x["id"] for x in smoke_ids[:16]]
    tests = parse_tests()
    report = {"first_batch_ids": first_batch, "unit_tests": tests, "modes": {}}
    for mode in ["mix", "e8"]:
        rows = [json.loads(l) for l in open(ROOT / f"v5/runs/smoke_{mode}_s42/loss_stats.jsonl") if l.strip()]
        required = {"sample_count", "ce_sum", "token_count", "supervised_samples", "segment_mean_ce",
                    "weighted_contribution_sum", "loss_sum", "loss_mean", "loss_mean_scaled",
                    "gradient_accumulation_denominator"}
        missing = [k for k in required if k not in rows[0]]
        if missing:
            raise RuntimeError(f"{mode}: loss_stats missing fields {missing}; rerun smoke with updated segment_loss")
        sample_count = sum(r["sample_count"] for r in rows)
        seg, token_count, supervised_samples, ce_sum, weighted_sum = segment_report(rows, "ce_sum", "weighted_contribution_sum", sample_count)
        total_tokens = sum(token_count)
        loss_sum = sum(r["loss_sum"] for r in rows)
        scaled_mean = sum(r["loss_mean_scaled"] * r["sample_count"] for r in rows) / sample_count
        train = parse_train(mode)
        report["modes"][mode] = {
            "calls": len(rows),
            "sample_count": sample_count,
            "segment_token_counts": {name: token_count[i] for i, name in enumerate(SEGMENTS)},
            "segment_token_shares": {name: token_count[i] / total_tokens for i, name in enumerate(SEGMENTS)},
            "segment_supervised_samples": {name: supervised_samples[i] for i, name in enumerate(SEGMENTS)},
            "segment_ce_sum": {name: ce_sum[i] for i, name in enumerate(SEGMENTS)},
            "segment_mean_ce": {name: seg[name]["mean_ce"] for name in SEGMENTS},
            "segment_weighted_contribution_sum": {name: weighted_sum[i] for i, name in enumerate(SEGMENTS)},
            "segment_weighted_contribution_mean": {name: seg[name]["weighted_contribution_mean"] for name in SEGMENTS},
            "segment_stats": seg,
            "mean_loss_stats": loss_sum / sample_count,
            "mean_loss_stats_scaled": scaled_mean,
            "gradient_accumulation_denominators": sorted(set(r["gradient_accumulation_denominator"] for r in rows)),
            **train,
            "train_loss_to_custom_loss_ratio": train["train_loss"] / (loss_sum / sample_count) if train["train_loss"] is not None else None,
            "adapter_checkpoint": f"v5/runs/smoke_{mode}_s42/checkpoint-8",
            "adapter_reload": read_reload(mode),
        }

    # Segment alignment examples: 5 S + 5 N from smoke.
    from swift.model import get_model_processor
    from swift.template import get_template
    model, processor = get_model_processor(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), load_model=False)
    template = get_template(processor, max_length=4096)
    template.set_mode("train")
    tokenizer = processor.tokenizer
    smoke_records = [json.loads(l) for l in open(ROOT / "v5/manifests/mix_smoke.jsonl") if l.strip()]
    examples = []
    for group in ["S", "N"]:
        for x in [x for x in smoke_ids if x["source_group"] == group][:5]:
            rec = smoke_records[x["line_no"] - 1]
            enc = template.encode(rec)
            seg = segment_from_labels(__import__("torch").tensor([enc["labels"]]), tokenizer, require_all=(group == "S"))[0].tolist()
            examples.append({"id": x["id"], "source_group": group, "input_ids": enc["input_ids"], "labels": enc["labels"], "segment_ids": seg, "segment_names": SEGMENTS})
    with open(OUT / "segment_alignment.jsonl", "w") as f:
        for x in examples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    report["segment_alignment"] = {
        "n": len(examples),
        "groups": {g: sum(x["source_group"] == g for x in examples) for g in ["S", "N"]},
        "natural_answer_only": all(
            all(sid == 2 for sid, lab in zip(x["segment_ids"], x["labels"]) if lab != -100)
            for x in examples if x["source_group"] == "N"
        ),
    }
    (OUT / "smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    dist = json.load(open(OUT / "token_distribution.json"))
    integrity = json.load(open(OUT / "mix_integrity.json"))
    lines = ["# D1/D2 summary", "", "## D1 mix", "", f"- total: {integrity['n']} (S={integrity['by_source_group']['S']}, N={integrity['by_source_group']['N']})", f"- overlaps: {integrity['overlaps']}", f"- max input tokens: {integrity['max_input_tokens']}; truncated: {integrity['truncated']}", f"- S segment shares: {dist['S_segment_shares']}", f"- S segment totals: {dist['S_segment_totals']}", "", "## D2 loss and smoke", "", f"- unit tests: {tests['ok_count']}/{tests['tests_run']} status={tests['status']} (auto-read from {tests['source']})", f"- trainer_class: {report['modes']['mix']['trainer_class']}; Mix/E8 share the same Swift Trainer and data order; only loss_type differs (v5_mix vs v5_e8).", f"- segment alignment examples: {report['segment_alignment']['n']} (S={report['segment_alignment']['groups']['S']}, N={report['segment_alignment']['groups']['N']}); natural samples answer-only={report['segment_alignment']['natural_answer_only']}.", "", "| mode | custom loss (unscaled) | scaled loss | trainer train_loss | grad_norm | peak memory | evidence tokens | expression tokens | answer tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in ["mix", "e8"]:
        m = report["modes"][mode]
        c = m["segment_token_counts"]
        lines.append(f"| {mode} | {m['mean_loss_stats']:.4f} | {m['mean_loss_stats_scaled']:.4f} | {m['train_loss']:.4f} | {m['final_grad_norm']:.4f} | {m['peak_memory_gib']:.2f}GB | {c['evidence']} | {c['expression']} | {c['answer']} |")
    lines += ["", "Segment CE means exclude absent segments from the denominator; N samples contribute only answer tokens.", "No formal training was started; Clean Test and ChartQAPro Holdout were not used."]
    (OUT / "d1_d2_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
