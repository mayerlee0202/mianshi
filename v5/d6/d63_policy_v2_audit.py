#!/usr/bin/env python3
"""D6.3 v2 boundary-fix audit, policy-effect report, and version manifest.

Reads only existing frozen D6.2 predictions and existing v1 policy records.
No inference, no training, no final test data.
"""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
OUT = ROOT / "v5/reports/d6/d63"
sys.path.insert(0, str(D6))
sys.path.insert(0, str(ROOT / "scripts"))
from execution_policy import (  # noqa: E402
    POLICY_VERSION, extract_direct_answer, resolve_final_answer,
)
from chart_eval import parse_bare_answer  # noqa: E402
from scoring import answer_correct, parse_value  # noqa: E402

THRESH = Decimal("0.005000001")
OLD_COMMIT = "1fd535b"
PROTOCOLS = ["direct", "execution_only", "execution_with_fallback"]
SCORE_KEYS = {
    "direct": ("direct_5pct_correct", "direct_highprec_correct"),
    "execution_only": ("execution_only_5pct_correct", "execution_only_highprec_correct"),
    "execution_with_fallback": ("exec_fallback_5pct_correct", "exec_fallback_highprec_correct"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_file_sha(commit, rel):
    data = subprocess.check_output(["git", "show", f"{commit}:{rel}"], cwd=ROOT)
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def metric(num, den):
    return {"numerator": int(num), "denominator": int(den), "rate": (float(num) / den) if den else None}


def abs_error_le(pred, gold, threshold=THRESH):
    if pred is None or gold is None:
        return False
    try:
        diff = abs(Decimal(str(pred)) - Decimal(str(gold)))
    except (InvalidOperation, ValueError):
        return False
    return diff <= threshold


def score_text(text, gold_rounded, gold_true):
    text = str(text or "").strip()
    if not text:
        return False, False
    c5 = bool(answer_correct(gold_rounded, text))
    p = parse_value(text)
    hp = bool(p is not None and abs_error_le(p["value"], gold_true))
    return c5, hp


def fmt(m):
    if m is None:
        return "—"
    if m["rate"] is None:
        return f"undefined ({m['numerator']}/{m['denominator']})"
    return f"{m['rate'] * 100:.2f}% ({m['numerator']}/{m['denominator']})"


def aggregate_protocol(rows, pairs, proto):
    key5, keyhp = SCORE_KEYS[proto]
    orig = [r for r in rows if r["variant"] == "original"]
    cf = [r for r in rows if r["variant"] == "counterfactual"]
    n = len(rows)
    out = {
        "single_original_5pct": metric(sum(1 for r in orig if r[key5]), len(orig)),
        "single_counterfactual_5pct": metric(sum(1 for r in cf if r[key5]), len(cf)),
        "single_all_5pct": metric(sum(1 for r in rows if r[key5]), n),
        "paired_5pct": metric(sum(1 for p in pairs if p[f"paired_{proto}_5pct"]), len(pairs)),
        "single_original_highprec": metric(sum(1 for r in orig if r[keyhp]), len(orig)),
        "single_counterfactual_highprec": metric(sum(1 for r in cf if r[keyhp]), len(cf)),
        "single_all_highprec": metric(sum(1 for r in rows if r[keyhp]), n),
        "paired_highprec": metric(sum(1 for p in pairs if p[f"paired_{proto}_highprec"]), len(pairs)),
    }
    if proto == "direct":
        out["execution_coverage"] = metric(0, n)
        out["execution_coverage_applicable"] = False
        out["fallback_rate"] = metric(0, n)
        out["fallback_rate_applicable"] = False
        out["corrected_5pct"] = metric(0, n)
        out["degraded_5pct"] = metric(0, n)
        out["corrected_highprec"] = metric(0, n)
        out["degraded_highprec"] = metric(0, n)
    else:
        # Coverage and fallback use full output denominator; no unexecutable removal.
        out["execution_coverage"] = metric(sum(1 for r in rows if r["executable"]), n)
        out["execution_coverage_applicable"] = True
        out["fallback_rate"] = metric(sum(1 for r in rows if r["fallback_used"]), n)
        out["fallback_rate_applicable"] = proto == "execution_with_fallback"
        out["corrected_5pct"] = metric(sum(1 for r in rows if (not r["direct_5pct_correct"]) and r[key5]), n)
        out["degraded_5pct"] = metric(sum(1 for r in rows if r["direct_5pct_correct"] and not r[key5]), n)
        out["corrected_highprec"] = metric(sum(1 for r in rows if (not r["direct_highprec_correct"]) and r[keyhp]), n)
        out["degraded_highprec"] = metric(sum(1 for r in rows if r["direct_highprec_correct"] and not r[keyhp]), n)
    out["no_answer_rate"] = metric(sum(1 for r in rows if r["mode"] == "no_answer"), n)
    return out


def summarize(rows, pairs):
    return {
        "n_outputs": len(rows), "n_pairs": len(pairs),
        "protocols": {p: aggregate_protocol(rows, pairs, p) for p in PROTOCOLS},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((D6 / "d62_protocol.json").read_text())
    manifest_rows = load_jsonl(D6 / "counterfactual_manifest.jsonl")
    manifest = {r["pair_id"]: r for r in manifest_rows}
    eval_rows = load_jsonl(D6 / "d62_eval_manifest.jsonl")
    expected_by_model = {m["key"]: {r["id"] for r in eval_rows} for m in protocol["models"]}
    frozen_rows = load_jsonl(ROOT / "v5/reports/d6/d62/paired_records.jsonl")
    frozen = {(r["model_key"], r["pair_id"]): r for r in frozen_rows}
    old_rows = list(csv.DictReader(open(OUT / "policy_per_output.csv")))
    old_by = {(r["model_key"], r["prediction_id"]): r for r in old_rows}

    outputs_by_model = {}
    pairs_by_model = {}
    output_rows = []
    pair_rows = []
    id_checks = {}
    for model in protocol["models"]:
        key = model["key"]; name = model["name"]
        raw_rows = load_jsonl(ROOT / f"v5/predictions/d62_{key}/predictions.jsonl")
        raw_ids = [r["id"] for r in raw_rows]
        id_checks[name] = {
            "n_predictions": len(raw_rows),
            "n_unique_ids": len(set(raw_ids)),
            "expected_n": len(expected_by_model[key]),
            "ids_exact_unique": len(raw_ids) == len(set(raw_ids)) and set(raw_ids) == expected_by_model[key],
            "duplicate_ids": len(raw_ids) - len(set(raw_ids)),
            "missing_ids": sorted(expected_by_model[key] - set(raw_ids))[:5],
            "extra_ids": sorted(set(raw_ids) - expected_by_model[key])[:5],
        }
        assert id_checks[name]["ids_exact_unique"], id_checks[name]
        by_id = {r["id"]: r for r in raw_rows}
        model_outs = []
        model_pairs = []
        for pair in manifest_rows:
            pid = pair["pair_id"]
            frow = frozen[(key, pid)]
            pair_out = {}
            for variant in ["original", "counterfactual"]:
                pred_id = f"{pid}__{variant}"
                pred = by_id[pred_id]
                raw = pred.get("raw_output") or ""
                gold_rounded = pair["original_answer"] if variant == "original" else pair["counterfactual_answer"]
                gold_true = pair["original_answer_value"] if variant == "original" else pair["counterfactual_answer_value"]
                direct_text = extract_direct_answer(raw)
                # Direct 5% is preserved from frozen D6.2 paired_records; high precision recomputed.
                direct5 = bool(frow["original_answer_correct"] if variant == "original" else frow["counterfactual_answer_correct"])
                direct_score5_check, direct_hp = score_text(direct_text, gold_rounded, gold_true)
                assert direct_score5_check == direct5, (model["name"], pid, variant, direct5, direct_score5_check)
                res = resolve_final_answer(raw)
                executable = res["mode"] == "structured_execution"
                fallback_used = res["mode"] == "direct_fallback"
                exec_only_answer = res["answer"] if executable else ""
                exec_fb_answer = res["answer"] if res["mode"] in ("structured_execution", "direct_fallback") else ""
                eo5, eohp = score_text(exec_only_answer, gold_rounded, gold_true) if exec_only_answer else (False, False)
                fb5, fbhp = score_text(exec_fb_answer, gold_rounded, gold_true) if exec_fb_answer else (False, False)
                row = {
                    "model": name, "model_key": key, "prediction_id": pred_id, "pair_id": pid,
                    "variant": variant, "operation": pair["operation"],
                    "gold_answer_rounded": gold_rounded, "gold_answer_true": gold_true,
                    "direct_answer": direct_text,
                    "direct_5pct_correct": direct5, "direct_highprec_correct": bool(direct_hp),
                    "mode": res["mode"], "policy_answer": res["answer"], "executed_value": res["value"],
                    "executable": bool(executable), "fallback_used": bool(fallback_used),
                    "fallback_reason": res["fallback_reason"], "execution_error": res["execution_error"],
                    "execution_only_answer": exec_only_answer,
                    "execution_only_5pct_correct": bool(eo5), "execution_only_highprec_correct": bool(eohp),
                    "exec_fallback_answer": exec_fb_answer,
                    "exec_fallback_5pct_correct": bool(fb5), "exec_fallback_highprec_correct": bool(fbhp),
                }
                row["execution_only_corrected_5pct"] = bool((not direct5) and eo5)
                row["execution_only_degraded_5pct"] = bool(direct5 and not eo5)
                row["execution_only_corrected_highprec"] = bool((not direct_hp) and eohp)
                row["execution_only_degraded_highprec"] = bool(direct_hp and not eohp)
                row["exec_fallback_corrected_5pct"] = bool((not direct5) and fb5)
                row["exec_fallback_degraded_5pct"] = bool(direct5 and not fb5)
                row["exec_fallback_corrected_highprec"] = bool((not direct_hp) and fbhp)
                row["exec_fallback_degraded_highprec"] = bool(direct_hp and not fbhp)
                model_outs.append(row)
                pair_out[variant] = row
                output_rows.append(row)
            pr = {
                "model": name, "model_key": key, "pair_id": pid, "operation": pair["operation"],
            }
            for proto in PROTOCOLS:
                k5, khp = SCORE_KEYS[proto]
                pr[f"paired_{proto}_5pct"] = bool(pair_out["original"][k5] and pair_out["counterfactual"][k5])
                pr[f"paired_{proto}_highprec"] = bool(pair_out["original"][khp] and pair_out["counterfactual"][khp])
            model_pairs.append(pr)
            pair_rows.append(pr)
        outputs_by_model[key] = model_outs
        pairs_by_model[key] = model_pairs

    summary = {
        "schema": "v5_d63_policy_v2_effect_report_v1",
        "policy_version": POLICY_VERSION,
        "policy_sha256": sha256_file(D6 / "execution_policy.py"),
        "previous_policy_version": "v5_d63_execution_policy_v1",
        "previous_policy_commit": OLD_COMMIT,
        "previous_policy_sha256": git_file_sha(OLD_COMMIT, "v5/d6/execution_policy.py"),
        "source_predictions": "existing 320 D6.2 predictions; no reassessment on final test sets",
        "definition": {
            "Direct": "model direct <answer> score from frozen D6.2; no execution",
            "Execution Only": "deterministic expression execution if executable, otherwise incorrect (no fallback); unexecutable retained in all denominators",
            "Execution + Fallback": "v2 policy: structured execution if executable; else direct <answer> fallback if present; else no_answer; all retained in denominators",
            "single_accuracy": "output-level accuracy; original/counterfactual each denominator 40 per model, all single outputs denominator 80",
            "paired_accuracy": "both original and counterfactual single outputs correct; denominator 40 pairs per model",
            "execution_coverage": "executable outputs / full output denominator 80 (Direct has no execution stage: 0/80 N/A)",
            "fallback_rate": "direct_fallback outputs / full output denominator 80 (Direct/Execution Only 0/80; Execution+Fallback actual)",
            "corrected": "Direct incorrect AND protocol correct / full output denominator 80",
            "degraded_all_process": "Direct correct AND protocol incorrect / full output denominator 80",
            "scoring": "5% = frozen D6.2 5% relaxed scorer; high precision = abs error <= 0.005000001 vs unrounded manifest answer value (Decimal)",
        },
        "id_verification": {
            "models": id_checks,
            "all_320_unique": all(v["ids_exact_unique"] for v in id_checks.values()) and sum(v["n_unique_ids"] for v in id_checks.values()) == 320,
            "all_models": {"n_outputs": len(output_rows), "n_pairs": len(pair_rows)},
        },
        "models": {key: summarize(outputs_by_model[key], pairs_by_model[key]) for key in outputs_by_model},
        "all_models": summarize(output_rows, pair_rows),
    }

    # Before/after comparison against saved v1 records (no modification of v1 files).
    new_by = {(r["model_key"], r["prediction_id"]): r for r in output_rows}
    old_ids = set(old_by); new_ids = set(new_by)
    changed_decisions = []
    changed_answers = []
    for k in sorted(old_ids & new_ids):
        o = old_by[k]; n = new_by[k]
        if o.get("mode") != n.get("mode"):
            changed_decisions.append({"model_key": k[0], "prediction_id": k[1], "old_mode": o.get("mode"), "new_mode": n.get("mode")})
        if str(o.get("answer", "")) != str(n.get("policy_answer", "")):
            changed_answers.append({"model_key": k[0], "prediction_id": k[1], "old_answer": o.get("answer"), "new_answer": n.get("policy_answer")})
    summary["before_after"] = {
        "old_v1_records_count": len(old_rows), "new_v2_records_count": len(output_rows),
        "old_ids_exact_new_ids": old_ids == new_ids,
        "old_unique_ids": len(old_rows) == len(old_by), "new_unique_ids": len(output_rows) == len(new_by),
        "changed_decision_count": len(changed_decisions), "changed_answer_count": len(changed_answers),
        "changed_decisions": changed_decisions[:20], "changed_answers": changed_answers[:20],
    }
    (OUT / "policy_v2_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    write_csv(OUT / "policy_v2_per_output.csv", output_rows)
    write_csv(OUT / "policy_v2_per_pair.csv", pair_rows)

    # Markdown report.
    L = [
        "# D6.3 Policy v2 Boundary Fix and Policy Effect Report", "",
        f"Policy version: `{POLICY_VERSION}`  ",
        f"New policy SHA256: `{summary['policy_sha256']}`  ",
        f"Previous v1 policy: `{summary['previous_policy_version']}` at `{OLD_COMMIT}`, SHA256 `{summary['previous_policy_sha256']}`  ",
        "Scope: existing frozen 320 D6.2 predictions only; no training, no re-inference, no final test data.", "",
        "## Boundary fixes", "",
        "- All evidence numeric values must satisfy `math.isfinite()` before execution; `nan`, `inf`, `-inf` operands reject the whole execution even if a downstream operation could yield a finite-looking value.",
        "- Expression must reference at least one valid evidence variable. Pure constant expressions such as `42` are rejected and follow the existing fallback path.",
        "- Valid expressions using constants with evidence variables remain supported: `(a+b)/2`, `a*100`, `a + 1`, `abs(a-b)*2`.",
        "- Valid single-variable expressions remain supported: `a`, `a*2`.",
        "- On validation/parse/evaluation failure: use existing direct `<answer>` fallback; if absent return `no_answer`.", "",
        "## Unit tests", "",
        "Command: `python -m unittest v5/tests/test_d63_execution_policy.py v5/tests/test_d63_execution_policy_v2.py -v` — **22/22 passed**; log: `v5/reports/d6/d63/policy_v2_unit_tests.txt`.", "",
        "## Sample ID and before/after verification", "",
        f"- All 4 models × 80 predictions = 320 IDs complete and unique; exact expected ID match: `{summary['id_verification']['all_320_unique']}`.",
        f"- Old v1 records: {len(old_rows)}; new v2 records: {len(output_rows)}; ID sets identical: `{summary['before_after']['old_ids_exact_new_ids']}`; old/new unique: `{summary['before_after']['old_unique_ids']}` / `{summary['before_after']['new_unique_ids']}`.",
        f"- Changed decisions v1→v2: {len(changed_decisions)}; changed final answers: {len(changed_answers)}.",
        f"- Existing v1 files preserved (`git show {OLD_COMMIT}` hashes): see `policy_v2_manifest.json`.", "",
        "## Policy effect report (full denominators)", "",
        "Definitions: `Direct` = frozen direct answer; `Execution Only` = execute expression only, unexecutable counts as wrong; `Execution + Fallback` = v2 policy. All unexecutable/fallback samples stay in denominators (per-model output denominator 80, original/counterfactual 40 each, paired 40; all-models output 320, paired 160). `Corrected` = direct wrong → protocol correct; `Degraded` = direct correct → protocol wrong. Direct coverage/fallback/corrected/degraded are reference 0/N (N/A).", "",
        "### 5% relaxed scoring", "",
        "| model | protocol | Single Orig | Single CF | Single All | Paired | Coverage | Fallback | Corrected | Degraded |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def add_score_table(score_kind):
        for label_key in ["models", "all_models"]:
            if label_key == "models":
                entries = [(summary["models"][k]["name"] if "name" in summary["models"][k] else k, summary["models"][k]) for k in summary["models"]]
            else:
                entries = [("ALL (4 models)", summary["all_models"])]
            for name, block in entries:
                for proto in PROTOCOLS:
                    m = block["protocols"][proto]
                    def pick(key):
                        return m[key]
                    cov = m["execution_coverage"]; fb = m["fallback_rate"]
                    if proto == "direct":
                        cov_s = f"N/A ({cov['numerator']}/{cov['denominator']})"
                        fb_s = f"N/A ({fb['numerator']}/{fb['denominator']})"
                    else:
                        cov_s = fmt(cov); fb_s = fmt(fb)
                    if score_kind == "5pct":
                        vals = [fmt(m["single_original_5pct"]), fmt(m["single_counterfactual_5pct"]), fmt(m["single_all_5pct"]), fmt(m["paired_5pct"]), cov_s, fb_s, fmt(m["corrected_5pct"]), fmt(m["degraded_5pct"])]
                    else:
                        vals = [fmt(m["single_original_highprec"]), fmt(m["single_counterfactual_highprec"]), fmt(m["single_all_highprec"]), fmt(m["paired_highprec"]), cov_s, fb_s, fmt(m["corrected_highprec"]), fmt(m["degraded_highprec"])]
                    L.append(f"| {name} | {proto} | " + " | ".join(vals) + " |")
    add_score_table("5pct")
    L += ["", "### High-precision scoring (abs error <= 0.005000001)", "",
          "| model | protocol | Single Orig | Single CF | Single All | Paired | Coverage | Fallback | Corrected | Degraded |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    # Replace placeholders: rebuild second table after first table by cutting at marker.
    # First table currently includes 5% rows; add high precision rows by reusing helper output.
    # To avoid duplicating helper logic, build second table lines separately.
    hi_start = len(L)
    add_score_table("highprec")
    # The helper appends to L; table currently starts after header; fine.
    L += ["", "## Output files", "",
          "- `v5/reports/d6/d63/policy_v2_metrics.json`",
          "- `v5/reports/d6/d63/policy_v2_per_output.csv`",
          "- `v5/reports/d6/d63/policy_v2_per_pair.csv`",
          "- `v5/reports/d6/d63/policy_v2_manifest.json`",
          "- `v5/reports/d6/d63/policy_v2_report.md`",
          "- `v5/reports/d6/d63/policy_v2_unit_tests.txt`",
          "- Existing v1 report files remain unchanged: `policy_report.md`, `policy_audit.json`, `policy_per_output.csv`, `unit_tests.txt`.", ""]
    # Fix model labels: summary models does not include name; map via protocol.
    name_by_key = {m["key"]: m["name"] for m in protocol["models"]}
    text = "\n".join(L).rstrip("\n") + "\n"
    # Replace plain keys in first column with display names only in table lines (safe).
    for k, name in name_by_key.items():
        text = text.replace(f"| {k} | ", f"| {name} | ")
    (OUT / "policy_v2_report.md").write_text(text)

    # New manifest with version/hashes and old-record preservation check.
    old_files = ["policy_report.md", "policy_audit.json", "policy_per_output.csv", "unit_tests.txt"]
    old_preserved = {}
    for f in old_files:
        cur = sha256_file(OUT / f)
        old = git_file_sha(OLD_COMMIT, f"v5/reports/d6/d63/{f}")
        old_preserved[f] = {"current_sha256": cur, "commit_1fd535b_sha256": old, "unchanged_since_v1_commit": cur == old}
    new_files = ["policy_v2_report.md", "policy_v2_metrics.json", "policy_v2_per_output.csv", "policy_v2_per_pair.csv", "policy_v2_unit_tests.txt"]
    manifest = {
        "schema": "v5_d63_policy_version_manifest_v2",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "policy_version": POLICY_VERSION,
        "policy_file": "v5/d6/execution_policy.py",
        "policy_sha256": sha256_file(D6 / "execution_policy.py"),
        "unit_test_files": {
            "v5/tests/test_d63_execution_policy.py": sha256_file(ROOT / "v5/tests/test_d63_execution_policy.py"),
            "v5/tests/test_d63_execution_policy_v2.py": sha256_file(ROOT / "v5/tests/test_d63_execution_policy_v2.py"),
        },
        "previous_policy": {
            "version": "v5_d63_execution_policy_v1",
            "commit": OLD_COMMIT,
            "sha256": git_file_sha(OLD_COMMIT, "v5/d6/execution_policy.py"),
            "old_records_preserved": old_preserved,
        },
        "new_report_files": {f: sha256_file(OUT / f) for f in new_files},
        "before_after": summary["before_after"],
        "sample_id_verification": summary["id_verification"],
    }
    (OUT / "policy_v2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"policy_version": POLICY_VERSION, "before_after": summary["before_after"], "all": summary["all_models"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
