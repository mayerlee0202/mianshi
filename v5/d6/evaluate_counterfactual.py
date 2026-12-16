#!/usr/bin/env python3
"""Evaluate paired visual-counterfactual predictions. No model inference is run here."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate, get_tag, parse_evidence, norm_text, norm_unit  # noqa: E402


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load_predictions_checked(path, expected_ids):
    rows = load_jsonl(path)
    ids = [(r.get("pair_id") or r.get("id")) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate prediction IDs in {path}")
    if set(ids) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(ids))
        extra = sorted(set(ids) - set(expected_ids))
        raise ValueError(f"prediction IDs mismatch in {path}: missing={missing[:5]} extra={extra[:5]}")
    return {(r.get("pair_id") or r.get("id")): r for r in rows}


def answer_ok(raw, answer):
    return bool(evaluate(raw or "", {"answer": answer}, prompt="P0")["content_answer_accuracy"])


def evidence_value_matches(raw, category, series, value, tol=1e-9):
    try:
        items = parse_evidence(get_tag(raw or "", "evidence")) if get_tag(raw or "", "evidence") is not None else []
    except Exception:
        return False, False
    found = False
    match = False
    for it in items:
        if norm_text(it.get("category", "")) == norm_text(category) and norm_text(it.get("series", "")) == norm_text(series):
            found = True
            if abs(float(it.get("value", 0)) - float(value)) <= tol * max(1.0, abs(float(value))):
                match = True
                break
    return found, match


def evaluate_pair(row, orig, cf):
    orig_raw = orig.get("raw_output") or ""
    cf_raw = cf.get("raw_output") or ""
    o_ans = answer_ok(orig_raw, row["original_answer"])
    c_ans = answer_ok(cf_raw, row["counterfactual_answer"])
    o_t_found, o_t_ok = evidence_value_matches(orig_raw, row["target_category"], row["series"], row["original_value"])
    c_t_found, c_t_ok = evidence_value_matches(cf_raw, row["target_category"], row["series"], row["counterfactual_value"])
    o_n_found, o_n_ok = evidence_value_matches(orig_raw, row["non_target_category"], row["series"], row["non_target_value"])
    c_n_found, c_n_ok = evidence_value_matches(cf_raw, row["non_target_category"], row["series"], row["non_target_value"])
    return {
        "pair_id": row["pair_id"], "operation": row["operation"], "original_answer_correct": o_ans, "counterfactual_answer_correct": c_ans,
        "original_target_evidence_correct": o_t_ok, "counterfactual_target_evidence_correct": c_t_ok,
        "original_non_target_evidence_correct": o_n_ok, "counterfactual_non_target_evidence_correct": c_n_ok,
        "non_target_both_present": bool(o_n_found and c_n_found),
    }


def summarize(rows):
    n = len(rows)
    out = {"n": n, "paired_answer_accuracy": sum(r["original_answer_correct"] and r["counterfactual_answer_correct"] for r in rows) / n if n else None,
           "original_answer_accuracy": sum(r["original_answer_correct"] for r in rows) / n if n else None,
           "counterfactual_answer_accuracy": sum(r["counterfactual_answer_correct"] for r in rows) / n if n else None,
           "evidence_update_accuracy": None, "answer_update_accuracy": None, "non_target_evidence_consistency": None}
    den = [r for r in rows if r["original_target_evidence_correct"]]
    out["evidence_update_accuracy"] = sum(r["counterfactual_target_evidence_correct"] for r in den) / len(den) if den else None
    out["evidence_update_denominator"] = len(den)
    den = [r for r in rows if r["original_answer_correct"]]
    out["answer_update_accuracy"] = sum(r["counterfactual_answer_correct"] for r in den) / len(den) if den else None
    out["answer_update_denominator"] = len(den)
    out["non_target_evidence_consistency"] = sum(r["original_non_target_evidence_correct"] and r["counterfactual_non_target_evidence_correct"] for r in rows) / n if n else None
    den_nt = [r for r in rows if r["non_target_both_present"]]
    out["non_target_evidence_consistency_both_present"] = sum(r["original_non_target_evidence_correct"] and r["counterfactual_non_target_evidence_correct"] for r in den_nt) / len(den_nt) if den_nt else None
    out["non_target_both_present_denominator"] = len(den_nt)
    out["by_operation"] = {}
    for op in sorted({r["operation"] for r in rows}):
        rs = [r for r in rows if r["operation"] == op]
        out["by_operation"][op] = {"n": len(rs), "paired_answer_accuracy": sum(r["original_answer_correct"] and r["counterfactual_answer_correct"] for r in rs) / len(rs), "evidence_update_rate": sum(r["counterfactual_target_evidence_correct"] for r in rs) / len(rs), "answer_update_rate": sum(r["counterfactual_answer_correct"] for r in rs) / len(rs), "non_target_consistency": sum(r["original_non_target_evidence_correct"] and r["counterfactual_non_target_evidence_correct"] for r in rs) / len(rs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "v5/d6/counterfactual_manifest.jsonl"))
    ap.add_argument("--original-predictions", default=None)
    ap.add_argument("--counterfactual-predictions", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    manifest = load_jsonl(args.manifest)
    if args.self_test:
        orig = {}
        cf = {}
        for r in manifest:
            a = r["series"]
            orig_v = r["original_display_values"]
            cf_v = r["counterfactual_display_values"]
            orig[r["pair_id"]] = {"raw_output": f"<evidence>a={r['target_category']}|{a}|{orig_v[r['target_category']]}|; b={r['non_target_category']}|{a}|{orig_v[r['non_target_category']]}|</evidence><answer>{r['original_answer']}</answer>"}
            cf[r["pair_id"]] = {"raw_output": f"<evidence>a={r['target_category']}|{a}|{cf_v[r['target_category']]}|; b={r['non_target_category']}|{a}|{cf_v[r['non_target_category']]}|</evidence><answer>{r['counterfactual_answer']}</answer>"}
    else:
        if not args.original_predictions or not args.counterfactual_predictions:
            raise SystemExit("provide --original-predictions and --counterfactual-predictions, or --self-test")
        expected_ids = [r["pair_id"] for r in manifest]
        orig = load_predictions_checked(args.original_predictions, expected_ids)
        cf = load_predictions_checked(args.counterfactual_predictions, expected_ids)
    rows = []
    for r in manifest:
        if r["pair_id"] not in orig or r["pair_id"] not in cf:
            raise ValueError(f"missing expected pair: {r['pair_id']}")
        rows.append(evaluate_pair(r, orig[r["pair_id"]], cf[r["pair_id"]]))
    result = {"schema": "v5_d6_counterfactual_eval_v1", "manifest": args.manifest,
              "oracle_input_source": "rendered_display_values" if args.self_test else "prediction_files",
              "metric_definitions": {
        "paired_answer_accuracy": "both original and counterfactual final answers correct",
        "evidence_update_accuracy": "among pairs where original target evidence matches original gold, fraction where counterfactual target evidence matches changed gold",
        "answer_update_accuracy": "among pairs where original answer is correct, fraction where counterfactual answer is correct",
        "non_target_evidence_consistency": "fraction of pairs where the non-target evidence matches original gold in both original and counterfactual outputs (both_present variant restricted to pairs where both outputs contain it)",
    }, "n_pairs": len(rows), "metrics": summarize(rows), "pairs": rows}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"n": len(rows), **result["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse
    main()
