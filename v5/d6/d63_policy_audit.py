#!/usr/bin/env python3
"""Validate the D6.3 execution/fallback policy on existing frozen D6.2 predictions."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
OUT = ROOT / "v5/reports/d6/d63"
sys.path.insert(0, str(D6))
from execution_policy import POLICY_SCHEMA, resolve_final_answer  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((D6 / "d62_protocol.json").read_text())
    manifest = {r["pair_id"]: r for r in load_jsonl(D6 / "counterfactual_manifest.jsonl")}
    records = []
    by_model = {}
    mismatches = []
    for model in protocol["models"]:
        key = model["key"]
        name = model["name"]
        preds = load_jsonl(ROOT / f"v5/predictions/d62_{key}/predictions.jsonl")
        counts = Counter()
        reasons = Counter()
        for p in preds:
            raw = p.get("raw_output") or ""
            pair_id, variant = p["id"].rsplit("__", 1)
            res = resolve_final_answer(raw)
            counts[res["mode"]] += 1
            if res["fallback_reason"]:
                reasons[str(res["fallback_reason"]).split(";")[0]] += 1
            row = {
                "model": name, "model_key": key, "prediction_id": p["id"], "pair_id": pair_id,
                "variant": variant, "mode": res["mode"], "answer": res["answer"],
                "direct_answer": res["direct_answer"], "value": res["value"],
                "fallback_used": res["fallback_used"], "fallback_reason": res["fallback_reason"],
                "execution_error": res["execution_error"], "evidence_count": res["evidence_count"],
                "expression": res["expression"],
            }
            records.append(row)
        by_model[key] = {
            "name": name, "n": len(preds), "mode_counts": dict(counts),
            "fallback_reason_counts": dict(reasons),
            "structured_execution_rate": counts.get("structured_execution", 0) / len(preds),
            "direct_fallback_rate": counts.get("direct_fallback", 0) / len(preds),
            "no_answer_rate": counts.get("no_answer", 0) / len(preds),
        }
    # Cross-check execution coverage against frozen D6.2 supplemental executable flags.
    sup = {r["model_key"] + "|" + r["pair_id"] + "|" + r["variant"]: r for r in csv.DictReader(open(ROOT / "v5/reports/d6/d62_supplement/supplement_per_output.csv"))}
    for r in records:
        key = r["model_key"] + "|" + r["pair_id"] + "|" + r["variant"]
        old = sup.get(key)
        if old is None:
            mismatches.append({"type": "missing_supplement_row", "key": key})
            continue
        old_exec = old["executable"] == "True"
        new_exec = r["mode"] == "structured_execution"
        if old_exec != new_exec:
            mismatches.append({"type": "executable_mismatch", "key": key, "old": old_exec, "new": new_exec})
    audit = {
        "schema": "v5_d63_policy_audit_v1",
        "policy_schema": POLICY_SCHEMA,
        "source_predictions": "existing 320 D6.2 predictions; no new inference",
        "input_sha256": {
            "execution_policy.py": sha256_file(D6 / "execution_policy.py"),
            "d62_protocol.json": sha256_file(D6 / "d62_protocol.json"),
            "d62_predictions": {m["key"]: sha256_file(ROOT / f"v5/predictions/d62_{m['key']}/predictions.jsonl") for m in protocol["models"]},
        },
        "n_outputs": len(records),
        "models": by_model,
        "cross_check_with_d62_supplement_executable_mismatches": mismatches,
        "all_execution_flags_match_d62_supplement": len(mismatches) == 0,
    }
    (OUT / "policy_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    with open(OUT / "policy_per_output.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(records)
    lines = [
        "# D6.3 Deterministic Execution and Failure-Fallback Policy", "",
        f"Policy module: `v5/d6/execution_policy.py` (`{POLICY_SCHEMA}`). It consumes only model raw output; no gold, table, or external inference context is accepted.", "",
        "## Frozen policy",
        "",
        "1. Parse model-generated `<evidence>` with `chart_eval.parse_evidence` (non-empty, complete, valid variables).",
        "2. Parse model-generated `<expression>` with a safe AST whitelist: `+`, `-`, `*`, `/`, parentheses, unary signs, finite numeric constants, and `abs` only; max 512 chars / 128 AST nodes; no Python eval or arbitrary calls.",
        "3. Evaluate using only model-generated evidence numeric values; reject undefined variables, division by zero, non-finite results.",
        "4. If execution succeeds, answer = deterministic executed numeric result (`mode=structured_execution`).",
        "5. If execution fails, fallback = model direct `<answer>` text verbatim (`mode=direct_fallback`); if no direct answer exists, return empty answer (`mode=no_answer`). No gold fallback or retry.",
        "",
        "## Unit tests",
        "",
        "`v5/tests/test_d63_execution_policy.py`: 12 tests pass (whitelist arithmetic, unsafe syntax rejection, malformed evidence, unknown vars, division by zero, non-finite, fallback modes, precision formatting, no-gold API).",
        "",
        "## Integration validation on existing frozen 320 D6.2 outputs (no re-inference)",
        "",
        "| model | outputs | structured_execution | direct_fallback | no_answer | fallback reasons |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for key, m in by_model.items():
        lines.append(f"| {m['name']} | {m['n']} | {m['mode_counts'].get('structured_execution', 0)} | {m['mode_counts'].get('direct_fallback', 0)} | {m['mode_counts'].get('no_answer', 0)} | {m['fallback_reason_counts']} |")
    lines += ["", f"All 320 policy execution-vs-fallback decisions match frozen D6.2 supplemental executable flags: `{len(mismatches) == 0}`.", "",
              "Outputs: `v5/reports/d6/d63/policy_audit.json`, `v5/reports/d6/d63/policy_per_output.csv`, `v5/reports/d6/d63/policy_report.md`, `v5/reports/d6/d63/unit_tests.txt`.", ""]
    (OUT / "policy_report.md").write_text("\n".join(lines))
    print(json.dumps({"models": by_model, "mismatches": len(mismatches), "all_match": len(mismatches) == 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
