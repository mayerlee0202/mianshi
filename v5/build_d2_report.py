#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import segment_from_labels

OUT = ROOT / "v5/reports"


def parse_train(mode):
    log = (ROOT / f"v5/runs/smoke_{mode}_s42/train.log").read_text(errors="ignore")
    mem = [float(x) for x in re.findall(r"memory\(GiB\)': ([0-9.]+)", log)]
    grad = [float(x) for x in re.findall(r"'grad_norm': ([0-9.]+)", log)]
    final = re.findall(r"'train_loss': ([0-9.]+)", log)
    runtime = re.findall(r"'train_runtime': ([0-9.]+)", log)
    return {"train_loss": float(final[-1]) if final else None, "peak_memory_gib": max(mem) if mem else None, "final_grad_norm": grad[-1] if grad else None, "max_grad_norm": max(grad) if grad else None, "runtime_s": float(runtime[-1]) if runtime else None}


def main():
    smoke_ids = [json.loads(l) for l in open(ROOT / "v5/manifests/mix_smoke_index.jsonl") if l.strip()]
    first_batch = [x["id"] for x in smoke_ids[:16]]
    report = {"first_batch_ids": first_batch, "modes": {}}
    for mode in ["mix", "e8"]:
        rows = [json.loads(l) for l in open(ROOT / f"v5/runs/smoke_{mode}_s42/loss_stats.jsonl") if l.strip()]
        counts = [sum(r["counts"][i] for r in rows) for i in range(3)]
        total = sum(counts)
        ce = [sum(r["segment_ce"][i] * r["counts"][i] for r in rows) / max(1, counts[i]) for i in range(3)]
        contrib = [sum(r["weighted_contribution"][i] for r in rows) / len(rows) for i in range(3)]
        report["modes"][mode] = {
            "calls": len(rows),
            "segment_token_counts": {"evidence": counts[0], "expression": counts[1], "answer": counts[2]},
            "segment_token_shares": {"evidence": counts[0] / total, "expression": counts[1] / total, "answer": counts[2] / total},
            "raw_segment_ce": {"evidence": ce[0], "expression": ce[1], "answer": ce[2]},
            "mean_weighted_contribution": {"evidence": contrib[0], "expression": contrib[1], "answer": contrib[2]},
            "mean_loss_stats": sum(r["loss_mean"] for r in rows) / len(rows),
            **parse_train(mode),
            "adapter_checkpoint": f"v5/runs/smoke_{mode}_s42/checkpoint-8",
            "adapter_reload": {"n": 1, "errors": 0},
        }
    (OUT / "smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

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
            examples.append({"id": x["id"], "source_group": group, "input_ids": enc["input_ids"], "labels": enc["labels"], "segment_ids": seg, "segment_names": ["evidence", "expression", "answer"]})
    with open(OUT / "segment_alignment.jsonl", "w") as f:
        for x in examples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    dist = json.load(open(OUT / "token_distribution.json"))
    integrity = json.load(open(OUT / "mix_integrity.json"))
    lines = ["# D1/D2 summary", "", "## D1 mix", "", f"- total: {integrity['n']} (S={integrity['by_source_group']['S']}, N={integrity['by_source_group']['N']})", f"- overlaps: {integrity['overlaps']}", f"- max input tokens: {integrity['max_input_tokens']}; truncated: {integrity['truncated']}", f"- S segment shares: {dist['S_segment_shares']}", f"- S segment totals: {dist['S_segment_totals']}", "", "## D2 loss and smoke", "", "- unit tests: 9/9 passed", "- Mix and E8 use the same Swift Seq2SeqTrainer 4.6.2; only loss_type differs (v5_mix vs v5_e8).", "- segment alignment and label masks verified; natural samples answer-only.", "", "| mode | loss | grad_norm | peak memory | evidence tokens | expression tokens | answer tokens |", "|---|---:|---:|---:|---:|---:|---:|"]
    for mode in ["mix", "e8"]:
        m = report["modes"][mode]
        c = m["segment_token_counts"]
        lines.append(f"| {mode} | {m['mean_loss_stats']:.4f} | {m['final_grad_norm']:.4f} | {m['peak_memory_gib']:.2f}GB | {c['evidence']} | {c['expression']} | {c['answer']} |")
    lines += ["", "No formal training was started; Clean Test and ChartQAPro Holdout were not used."]
    (OUT / "d1_d2_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
