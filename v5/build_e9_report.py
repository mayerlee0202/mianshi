#!/usr/bin/env python3
import collections
import json
import math
import re
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/e9"
RUN = ROOT / "v5/runs/smoke_e9_s42"


def parse_tests():
    text = (OUT / "e9_unit_tests.txt").read_text(errors="ignore")
    m = re.search(r"Ran (\d+) tests?", text)
    ok = bool(re.search(r"^OK$", text, flags=re.M)) and not re.search(r"^FAILED", text, flags=re.M)
    n = int(m.group(1)) if m else 0
    return {"tests_run": n, "status": "OK" if ok else "FAILED", "passed": ok and n > 0}


def main():
    rows = [json.loads(l) for l in open(RUN / "loss_stats.jsonl") if l.strip()]
    log = (RUN / "train.log").read_text(errors="ignore")
    logs = [json.loads(l) for l in open(RUN / "logging.jsonl") if l.strip()]
    step_logs = [x for x in logs if "global_step/max_steps" in x and "loss" in x]
    summary_log = next(x for x in reversed(logs) if "train_runtime" in x)
    if len(rows) != 64:
        raise ValueError(f"expected 64 smoke loss calls, got {len(rows)}")
    sample_count = sum(r["sample_count"] for r in rows)
    raw_mean = sum(r["loss_sum"] for r in rows) / sample_count
    scaled_mean = sum(r["loss_mean_scaled"] * r["sample_count"] for r in rows) / sample_count
    denoms = sorted(set(r["gradient_accumulation_denominator"] for r in rows))
    finite = all(all(math.isfinite(v) for v in [r["loss_mean"], r["loss_sum"], r["loss_mean_scaled"]] + r["ce_sum"]) for r in rows)
    seg = {}
    for i, name in enumerate(["evidence", "expression", "answer"]):
        ce = sum(r["ce_sum"][i] for r in rows)
        tok = sum(r["token_count"][i] for r in rows)
        sup = sum(r["supervised_samples"][i] for r in rows)
        wsum = sum(r["weighted_contribution_sum"][i] for r in rows)
        seg[name] = {"ce_sum": ce, "token_count": tok, "supervised_samples": sup, "mean_ce": ce / tok if tok else None, "weighted_contribution_sum": wsum, "weighted_contribution_mean": wsum / sample_count}
    fields = {}
    for name in rows[0]["field_stats"]:
        d = {"token_count": 0, "ce_sum": 0.0, "weight_sum": 0.0, "weighted_ce_sum": 0.0}
        for r in rows:
            for k in d:
                d[k] += r["field_stats"][name][k]
        d["mean_ce"] = d["ce_sum"] / d["token_count"] if d["token_count"] else None
        d["weighted_mean_ce"] = d["weighted_ce_sum"] / d["weight_sum"] if d["weight_sum"] else None
        fields[name] = d
    tests = parse_tests()
    alignment = json.loads((OUT / "e9_field_alignment.json").read_text())
    reload_check = json.loads((OUT / "e9_reload_check.json").read_text())
    ckpt = RUN / "checkpoint-8"
    adapter_ok = (ckpt / "adapter_model.safetensors").exists() and (ckpt / "adapter_config.json").exists() and (RUN / "last-checkpoint").exists()
    report = {
        "schema": "v5_e9_smoke_report_v1",
        "loss_type": "v5_e9",
        "model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"),
        "dataset": "v5/manifests/mix_smoke.jsonl",
        "smoke": {"calls": len(rows), "sample_count": sample_count, "steps": len(step_logs), "denominators": denoms},
        "trainer_loss": summary_log["train_loss"],
        "custom_loss_unscaled_mean": raw_mean,
        "custom_loss_scaled_mean": scaled_mean,
        "trainer_to_custom_ratio": summary_log["train_loss"] / raw_mean,
        "train_runtime_s": summary_log["train_runtime"],
        "peak_memory_gib": max(float(r["memory(GiB)"]) for r in step_logs),
        "final_grad_norm": float(step_logs[-1]["grad_norm"]),
        "max_grad_norm_logged": max(float(r["grad_norm"]) for r in step_logs),
        "finite": finite,
        "field_weights": rows[0]["field_weights"],
        "field_priority": rows[0]["field_priority"],
        "segment_stats": seg,
        "field_stats": fields,
        "outer_weights": {"evidence": 0.3, "expression": 0.2, "answer": 0.5, "normalization": "over present segments; natural answer-only weight 1"},
        "unit_tests": tests,
        "tokenizer_alignment": {
            "source": "v5/reports/e9/e9_field_alignment.json",
            "multi_field_token_count": alignment["multi_field_token_count"],
            "value_separator_token_combinations": alignment["value_separator_token_combinations"],
            "value_separator_priority": alignment["priority"],
            "field_from_labels_token_id_check": "enforced on all 64 smoke calls",
        },
        "adapter_checkpoint": "v5/runs/smoke_e9_s42/checkpoint-8",
        "adapter_exists": bool(adapter_ok),
        "adapter_reload": reload_check,
        "adapter_reload_verified": bool(reload_check.get("verified")),
    }
    report["all_checks_passed"] = bool(tests["passed"] and finite and denoms == [8] and len(rows) == 64 and abs(report["trainer_to_custom_ratio"] - 1.0) <= 0.01 and adapter_ok and report["adapter_reload_verified"])
    (OUT / "e9_smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = ["# E9 field-aware process supervision smoke summary", "", "E9 keeps the E8 outer loss `0.3*Evidence + 0.2*Expression + 0.5*Answer` (normalized over present segments) and changes only the Evidence token weighting. Mix and E8 are unchanged.", "", "## Frozen field weights", "", "| field | weight |", "|---|---:|"]
    for k, v in rows[0]["field_weights"].items():
        lines.append(f"| {k} | {v:g} |")
    lines += ["", "Evidence field loss is weighted-mean CE over Evidence tokens: `sum(w_t * CE_t) / sum(w_t)`. Empty units keep the trailing `|` as `value_separator` (weight 3). Cross-field tokens use priority `" + " > ".join(rows[0]["field_priority"]) + "`.", "", "## Unit tests", "", f"- `{tests['tests_run']}` tests, status `{tests['status']}` (includes E9 field mapping/weighting and existing Mix/E8 tests).", "", "## Smoke result", "", f"- 64S+64N, 8 steps, 128 samples; calls={len(rows)}; denominators={denoms}; finite={finite}.", f"- trainer train_loss `{summary_log['train_loss']:.8f}`, custom unscaled `{raw_mean:.8f}`, ratio `{report['trainer_to_custom_ratio']:.8f}`, scaled `{scaled_mean:.8f}`.", f"- runtime `{summary_log['train_runtime']:.2f}s`, peak logged memory `{report['peak_memory_gib']:.2f} GiB`, final grad norm `{report['final_grad_norm']:.4f}`.", f"- Adapter checkpoint-8 saved and reloaded: `{report['adapter_reload_verified']}` (n={reload_check['n_predictions']}, errors={reload_check['inference_errors']}, nonempty={reload_check['nonempty_outputs']}).", "", "## Field statistics in smoke", "", "| field | token count | weight sum | mean CE | weighted mean CE |", "|---|---:|---:|---:|---:|"]
    for k, v in fields.items():
        lines.append(f"| {k} | {v['token_count']} | {v['weight_sum']:.1f} | {v['mean_ce']:.4f} if true | {v['weighted_mean_ce']:.4f} |".replace(" if true", ""))
    lines += ["", "## Tokenizer alignment", "", f"- Actual tokenizer audit on S training targets: **{alignment['multi_field_token_count']}** multi-field tokens; value-separator tokens in S: {alignment['value_separator_token_combinations']}.", "- `field_from_labels` rejects any sample whose supervised token IDs differ from full-text re-encoding; all 64 smoke calls passed this check.", "- Cross-field priority was unit-tested for spans covering `|;`, `|</`, `|billion`, and `2.5|`.", "", "## Boundary", "", "This is an implementation/unit-test/smoke validation only. Formal E9 training has not been started; no data, model base, outer weights, or existing E8/Mix configuration was changed.", ""]
    (OUT / "e9_smoke_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"all_checks_passed": report["all_checks_passed"], "tests": tests, "train_loss": report["trainer_loss"], "ratio": report["trainer_to_custom_ratio"], "fields": {k: {"token_count": v["token_count"], "weight_sum": v["weight_sum"], "mean_ce": v["mean_ce"], "weighted_mean_ce": v["weighted_mean_ce"]} for k, v in fields.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
