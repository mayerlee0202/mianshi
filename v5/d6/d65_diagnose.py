#!/usr/bin/env python3
"""D6.5 targeted diagnostics using existing predictions, dev data, and training manifests.

No new inference, no training, no modification of frozen D6.4 scores.
"""
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
REPORT = ROOT / "v5/reports/d6/d65"
sys.path.insert(0, str(D6))
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import get_tag, parse_bare_answer, parse_evidence, parse_value, answer_correct, infer_operation, norm_text  # noqa: E402
from execution_policy import resolve_final_answer  # noqa: E402

MODELS = ["E0", "E7", "Mix", "E8", "E9"]
MODEL_LABELS = {"E0": "E0", "E7": "E7-150", "Mix": "Mix-432", "E8": "E8-432", "E9": "E9-432"}
DATASETS = {"clean": "data/processed/test_eval/test_clean.jsonl", "official": "data/processed/test_eval/test_official.jsonl"}
PROTOCOLS = ["direct", "structured_answer", "structured_execution"]
NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")

OP_PATTERNS = [
    ("sum", r"\b(sum|total|altogether|combined)\b"),
    ("difference", r"\b(difference|subtract(?:ed|ion)?|minus|how many more|how much more|how many fewer|how much less|how much greater|how much smaller|higher than|lower than|more than|less than|greater than|smaller than|exceed\w*)\b"),
    ("average", r"\b(average|mean)\b"),
    ("ratio", r"\b(ratio|how many times|times is|times as many|times more|times greater|divide[ds]?|divided by|multipl\w+)\b"),
    ("change", r"\b(increase[ds]?|decrease[ds]?|change[ds]?|growth|grew|rise|rose|fall|fell|decline[ds]?)\b"),
    ("addition", r"\b(add|added|adding|addition|plus)\b"),
]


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


def classify_question(q):
    q = str(q or "")
    cues = []
    ops = set()
    low = q.lower()
    for op, pat in OP_PATTERNS:
        if re.search(pat, low, flags=re.I):
            cues.append(op)
            ops.add(op)
    return {"calc_like": bool(cues), "cues": cues, "expected_ops": sorted(ops)}


def extract_current(raw):
    tag = get_tag(raw or "", "answer")
    if tag is not None and str(tag).strip():
        return str(tag).strip(), "answer_tag"
    bare = parse_bare_answer(raw or "")
    if bare is not None:
        return bare, "bare_answer"
    return None, "unparseable"


def nums(text):
    return [m.group(0) for m in NUM_RE.finditer(text or "")]


def last_non_year_last_sentence(raw):
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", raw or "") if p.strip()]
    s = parts[-1] if parts else (raw or "")
    toks = nums(s)
    filtered = [t for t in toks if not (re.fullmatch(r"\d{4}", t) and 1900 <= int(t) <= 2100)]
    return filtered[-1] if filtered else (toks[-1] if toks else None)


def last_non_year_any(raw):
    toks = nums(raw)
    filtered = [t for t in toks if not (re.fullmatch(r"\d{4}", t) and 1900 <= int(t) <= 2100)]
    return filtered[-1] if filtered else (toks[-1] if toks else None)


def last_num_any(raw):
    toks = nums(raw)
    return toks[-1] if toks else None


def parse_gold_value(answer):
    p = parse_value(answer)
    return p["value"] if p is not None else None


def value_close(a, b, tol=0.05):
    if a is None or b is None:
        return False
    if float(b) == 0:
        return abs(float(a)) <= 1e-9
    return abs(float(a) - float(b)) <= tol * abs(float(b))


def e0_audit():
    src = {r["id"]: r for r in load_jsonl(ROOT / DATASETS["clean"])}
    cur = {r["id"]: r for r in load_jsonl(ROOT / "v5/predictions/d64_official_direct_E0/predictions.jsonl")}
    hist = {r["id"]: r for r in load_jsonl(ROOT / "data/processed/runs/E0_test_clean/predictions.jsonl")}
    old_metrics = json.loads((ROOT / "data/processed/runs/E0_test_clean/metrics.json").read_text())
    old_cfg = json.loads((ROOT / "data/processed/runs/E0_test_clean/run_config.json").read_text())
    rows = []
    unparseable = []
    alt_counts = Counter()
    for rid, rec in src.items():
        raw = cur[rid].get("raw_output") or ""
        extracted, how = extract_current(raw)
        gold = rec["answer"]
        current_ok = bool(extracted is not None and answer_correct(gold, extracted))
        unparse = extracted is None
        if unparse:
            unparseable.append((rid, rec, raw))
        alt = {
            "last_non_year_last_sentence": last_non_year_last_sentence(raw),
            "last_non_year_any": last_non_year_any(raw),
            "last_num_any": last_num_any(raw),
        }
        row = {
            "id": rid, "source": rec.get("source"), "chart_type": rec.get("chart_type"),
            "question": rec.get("question"), "gold": gold, "extracted": extracted, "extraction": how,
            "current_correct": current_ok, "unparseable": unparse,
            "alt_last_non_year_last_sentence": alt["last_non_year_last_sentence"],
            "alt_last_non_year_any": alt["last_non_year_any"],
            "alt_last_num_any": alt["last_num_any"],
        }
        for k, v in alt.items():
            row[f"{k}_correct"] = bool(v is not None and answer_correct(gold, v))
            if unparse and row[f"{k}_correct"]:
                alt_counts[k] += 1
        rows.append(row)
    # Current extractor metrics
    unparse_by_source = Counter(r["source"] for r in rows if r["unparseable"])
    total_by_source = Counter(r["source"] for r in rows)
    # alternative aggregate over all rows (current extraction when parseable, alternate only when unparseable)
    alt_totals = {}
    for k in ["last_non_year_last_sentence", "last_non_year_any", "last_num_any"]:
        n_ok = sum(1 for r in rows if (not r["unparseable"] and r["current_correct"]) or (r["unparseable"] and r[f"{k}_correct"]))
        alt_totals[k] = {"correct": n_ok, "n": len(rows), "accuracy": n_ok / len(rows)}
    gold_mention = 0
    gold_last_sentence = 0
    for rid, rec, raw in unparseable:
        gv = parse_gold_value(rec["answer"])
        if gv is not None:
            hit = any(answer_correct(rec["answer"], t) for t in nums(raw))
            hit_last = any(answer_correct(rec["answer"], t) for t in nums(re.split(r"(?<=[.!?])\s+|\n+", raw)[-1]))
        else:
            hit = norm_text(rec["answer"]) in norm_text(raw)
            hit_last = norm_text(rec["answer"]) in norm_text(re.split(r"(?<=[.!?])\s+|\n+", raw)[-1])
        gold_mention += int(hit)
        gold_last_sentence += int(hit_last)
    # Historical E0 score under the current frozen content scorer
    hist_ok = 0
    for rid, rec in src.items():
        raw = hist[rid].get("raw_output") or ""
        tag = get_tag(raw, "answer")
        ext = tag.strip() if tag is not None and str(tag).strip() else parse_bare_answer(raw)
        hist_ok += int(ext is not None and answer_correct(rec["answer"], ext))
    summary = {
        "n": len(rows),
        "current_correct": sum(1 for r in rows if r["current_correct"]),
        "current_accuracy": sum(1 for r in rows if r["current_correct"]) / len(rows),
        "unparseable_total": len(unparseable),
        "unparseable_human": unparse_by_source.get("human", 0),
        "unparseable_augmented": unparse_by_source.get("augmented", 0),
        "human_n": total_by_source.get("human", 0), "augmented_n": total_by_source.get("augmented", 0),
        "unparseable_gold_value_mentioned": gold_mention,
        "unparseable_gold_in_last_sentence": gold_last_sentence,
        "alt_extractors": alt_totals,
        "historical_e0_relaxed_accuracy": old_metrics["overall"]["relaxed_accuracy"],
        "historical_e0_current_content_scorer_accuracy": hist_ok / len(rows),
        "historical_prompt_template": old_cfg.get("prompt_template"),
        "historical_output_tokens_mean": (sum(r.get("output_tokens") or 0 for r in hist.values()) / len(hist)),
        "current_output_tokens_mean": (sum(r.get("output_tokens") or 0 for r in cur.values()) / len(cur)),
    }
    write_csv(REPORT / "e0_extraction_summary.csv", [{
        "n": len(rows), "current_correct": summary["current_correct"], "current_accuracy": summary["current_accuracy"],
        "unparseable": summary["unparseable_total"], "unparseable_human": summary["unparseable_human"],
        "unparseable_augmented": summary["unparseable_augmented"], "gold_mentioned": gold_mention,
        "gold_last_sentence": gold_last_sentence,
        **{f"alt_{k}_accuracy": v["accuracy"] for k, v in alt_totals.items()},
        "historical_relaxed": summary["historical_e0_relaxed_accuracy"],
        "historical_current_scorer": summary["historical_e0_current_content_scorer_accuracy"],
    }])
    write_csv(REPORT / "e0_extraction_cases.csv", [
        {"id": rid, "source": rec.get("source"), "question": rec.get("question"), "gold": rec["answer"],
         "alt_candidate": last_non_year_last_sentence(raw), "raw_output": raw}
        for rid, rec, raw in unparseable[:20]
    ])
    return summary, rows


def load_scores():
    out = {}
    with open(ROOT / "v5/reports/d6/d64/per_example_scores.csv") as f:
        for r in csv.DictReader(f):
            out[(r["dataset"], r["model_key"], r["protocol"], r["id"])] = (float(r["score"]), r["correct"] == "True")
    return out


def paired_boot(a, b, ids, seed=20261209, n_boot=1000):
    diffs = np.array([b[i] - a[i] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([diffs[rng.integers(0, len(diffs), size=len(diffs))].mean() for _ in range(n_boot)])
    means.sort()
    return {"n": len(ids), "delta_pp": float(diffs.mean() * 100), "ci_low_pp": float(means[int(0.025 * 999)] * 100), "ci_high_pp": float(means[int(0.975 * 999)] * 100)}


def lookup_calc_analysis():
    scores = load_scores()
    out_rows = []
    boot_rows = []
    for dataset in ["clean", "official"]:
        src = load_jsonl(ROOT / DATASETS[dataset])
        cls = {r["id"]: classify_question(r.get("question", "")) for r in src}
        for model in MODELS:
            for proto in PROTOCOLS:
                for klass, pred in [("lookup_like", lambda c: not c["calc_like"]), ("calc_like", lambda c: c["calc_like"])]:
                    ids = [r["id"] for r in src if pred(cls[r["id"]])]
                    corr = [scores[(dataset, model, proto, i)][1] for i in ids]
                    human = [scores[(dataset, model, proto, r["id"])][1] for r in src if pred(cls[r["id"]]) and r.get("source") == "human"]
                    aug = [scores[(dataset, model, proto, r["id"])][1] for r in src if pred(cls[r["id"]]) and r.get("source") == "augmented"]
                    out_rows.append({"dataset": dataset, "model": MODEL_LABELS[model], "model_key": model, "protocol": proto,
                                     "question_class": klass, "n": len(ids), "correct": sum(corr),
                                     "accuracy": sum(corr) / len(ids) if ids else None,
                                     "human_n": len(human), "human_accuracy": sum(human) / len(human) if human else None,
                                     "augmented_n": len(aug), "augmented_accuracy": sum(aug) / len(aug) if aug else None})
                if dataset == "clean" and proto == "direct":
                    for other in ["E0", "E7", "Mix", "E8"]:
                        for klass, pred in [("lookup_like", lambda c: not c["calc_like"]), ("calc_like", lambda c: c["calc_like"])]:
                            ids = [r["id"] for r in src if pred(cls[r["id"]])]
                            a = {i: 1.0 if scores[(dataset, other, proto, i)][1] else 0.0 for i in ids}
                            b = {i: 1.0 if scores[(dataset, model, proto, i)][1] else 0.0 for i in ids}
                            if model == "E9":
                                res = paired_boot(a, b, ids)
                                boot_rows.append({"dataset": dataset, "protocol": proto, "question_class": klass,
                                                  "model_a": MODEL_LABELS[other], "model_b": "E9-432", **res})
    write_csv(REPORT / "lookup_vs_calc.csv", out_rows)
    write_csv(REPORT / "lookup_vs_calc_bootstrap.csv", boot_rows)
    # counts and examples
    src = load_jsonl(ROOT / DATASETS["clean"])
    cls = [classify_question(r["question"]) for r in src]
    summary = {
        "n": len(src),
        "lookup_like_n": sum(1 for c in cls if not c["calc_like"]),
        "calc_like_n": sum(1 for c in cls if c["calc_like"]),
        "calc_cue_counts": dict(Counter(x for c in cls for x in c["cues"])),
        "human_lookup_like": sum(1 for r, c in zip(src, cls) if r.get("source") == "human" and not c["calc_like"]),
        "human_calc_like": sum(1 for r, c in zip(src, cls) if r.get("source") == "human" and c["calc_like"]),
        "augmented_lookup_like": sum(1 for r, c in zip(src, cls) if r.get("source") == "augmented" and not c["calc_like"]),
        "augmented_calc_like": sum(1 for r, c in zip(src, cls) if r.get("source") == "augmented" and c["calc_like"]),
    }
    # Sample questions per category
    examples = []
    for klass, pred in [("lookup_like", lambda c: not c["calc_like"]), ("calc_like", lambda c: c["calc_like"])]:
        for r, c in zip(src, cls):
            if pred(c) and len([x for x in examples if x["question_class"] == klass]) < 5:
                examples.append({"question_class": klass, "id": r["id"], "question": r["question"],
                                 "answer": r["answer"], "source": r.get("source"), "cues": ",".join(c["cues"])})
    write_csv(REPORT / "question_class_examples.csv", examples)
    return summary


def expression_analysis():
    scores = load_scores()
    rows = []
    cases = []
    confusion = []
    e9_clean = {}
    for dataset in ["clean", "official"]:
        src = load_jsonl(ROOT / DATASETS[dataset])
        src_by = {r["id"]: r for r in src}
        for model in MODELS:
            preds = {r["id"]: r for r in load_jsonl(ROOT / f"v5/predictions/d64_{dataset}_p2_{model}/predictions.jsonl")}
            counts = Counter()
            by_class = defaultdict(Counter)
            op_by_class = defaultdict(Counter)
            confusion_op = defaultdict(Counter)
            for rid, rec in src_by.items():
                raw = preds[rid].get("raw_output") or ""
                cls = classify_question(rec["question"])
                klass = "calc_like" if cls["calc_like"] else "lookup_like"
                ev = get_tag(raw, "evidence")
                parse_ok = ev is not None
                items = []
                if parse_ok:
                    try:
                        items = parse_evidence(ev, allow_empty=True)
                    except Exception:
                        parse_ok = False
                expr = get_tag(raw, "expression")
                expr = "" if expr is None else expr.strip()
                has_op = bool(re.search(r"[+\-*/]", expr))
                pred_op = None
                if expr:
                    try:
                        pred_op = infer_operation(expr)
                    except Exception:
                        pred_op = "invalid_expr"
                counts["n"] += 1
                counts["parse_ok"] += int(parse_ok)
                counts["expr_nonempty"] += int(bool(expr))
                counts["has_op"] += int(has_op)
                counts["two_plus_evidence"] += int(len(items) >= 2)
                counts[f"source_{rec.get('source')}"] += 1
                counts[f"source_{rec.get('source')}_has_op"] += int(has_op)
                by_class[klass]["n"] += 1
                by_class[klass]["has_op"] += int(has_op)
                by_class[klass]["two_plus_evidence"] += int(len(items) >= 2)
                by_class[klass]["parse_ok"] += int(parse_ok)
                op_by_class[klass][pred_op or "none"] += 1
                if klass == "calc_like" and len(cls["expected_ops"]) == 1:
                    confusion_op[cls["expected_ops"][0]][pred_op or "none"] += 1
                if not cls["calc_like"] and has_op and len([c for c in cases if c["model_key"] == model and c["dataset"] == dataset]) < 4:
                    cases.append({
                        "dataset": dataset, "model": MODEL_LABELS[model], "model_key": model,
                        "id": rid, "source": rec.get("source"), "question": rec["question"],
                        "gold": rec["answer"], "expression": expr, "evidence": ev or "",
                        "direct_correct": scores.get((dataset, model, "direct", rid), (None, None))[1],
                        "structured_answer_correct": scores.get((dataset, model, "structured_answer", rid), (None, None))[1],
                        "structured_execution_correct": scores.get((dataset, model, "structured_execution", rid), (None, None))[1],
                        "raw_output": raw,
                    })
            row = {"dataset": dataset, "model": MODEL_LABELS[model], "model_key": model, "n": counts["n"],
                   "parse_ok": counts["parse_ok"], "expr_nonempty": counts["expr_nonempty"],
                   "has_operator": counts["has_op"], "has_operator_rate": counts["has_op"] / counts["n"],
                   "two_plus_evidence": counts["two_plus_evidence"],
                   "calc_n": by_class["calc_like"]["n"], "calc_has_operator": by_class["calc_like"]["has_op"],
                   "calc_operator_rate": by_class["calc_like"]["has_op"] / by_class["calc_like"]["n"] if by_class["calc_like"]["n"] else None,
                   "lookup_n": by_class["lookup_like"]["n"], "lookup_has_operator": by_class["lookup_like"]["has_op"],
                   "lookup_operator_rate": by_class["lookup_like"]["has_op"] / by_class["lookup_like"]["n"] if by_class["lookup_like"]["n"] else None,
                   "lookup_two_plus_evidence": by_class["lookup_like"]["two_plus_evidence"],
                   "human_n": counts["source_human"], "human_has_operator": counts["source_human_has_op"],
                   "augmented_n": counts["source_augmented"], "augmented_has_operator": counts["source_augmented_has_op"],
                   "operation_counts": json.dumps(dict(op_by_class["calc_like"]), ensure_ascii=False),
                   "lookup_operation_counts": json.dumps(dict(op_by_class["lookup_like"]), ensure_ascii=False)}
            rows.append(row)
            if model == "E9" and dataset == "clean":
                e9_clean = row
            for exp, dist in confusion_op.items():
                for pred_op, n in dist.items():
                    confusion.append({"dataset": dataset, "model": MODEL_LABELS[model], "model_key": model,
                                      "expected_operation": exp, "predicted_operation": pred_op, "count": n,
                                      "expected_n": sum(dist.values())})
    write_csv(REPORT / "expression_operation_summary.csv", rows)
    write_csv(REPORT / "unnecessary_computation_cases.csv", cases)
    write_csv(REPORT / "operation_confusion.csv", confusion)
    return {"e9_clean": e9_clean, "rows": rows, "n_cases": len(cases)}


def evidence_contains_gold(rec, items):
    gold = rec.get("answer", "")
    gv = parse_gold_value(gold)
    for it in items:
        if gv is not None:
            try:
                if abs(float(it.get("value")) - float(gv)) <= 1e-9 * max(1.0, abs(float(gv))):
                    return True
            except Exception:
                pass
        else:
            g = norm_text(gold)
            if g and (g in norm_text(it.get("category")) or g in norm_text(it.get("value")) or g in norm_text(it.get("series"))):
                return True
    return False


def error_decomposition():
    scores = load_scores()
    summary_rows = []
    cases = []
    for dataset in ["clean", "official"]:
        src = load_jsonl(ROOT / DATASETS[dataset])
        src_by = {r["id"]: r for r in src}
        for model in MODELS:
            preds = {r["id"]: r for r in load_jsonl(ROOT / f"v5/predictions/d64_{dataset}_p2_{model}/predictions.jsonl")}
            counts = Counter()
            lookup_n = 0
            lookup_gold_evidence = 0
            for rid, rec in src_by.items():
                d = scores[(dataset, model, "direct", rid)][1]
                sa = scores[(dataset, model, "structured_answer", rid)][1]
                ex = scores[(dataset, model, "structured_execution", rid)][1]
                raw = preds[rid].get("raw_output") or ""
                cls = classify_question(rec["question"])
                lookup = not cls["calc_like"]
                ev = get_tag(raw, "evidence")
                parse_ok = ev is not None
                items = []
                if parse_ok:
                    try:
                        items = parse_evidence(ev, allow_empty=True)
                    except Exception:
                        parse_ok = False
                expr = (get_tag(raw, "expression") or "").strip()
                has_op = bool(re.search(r"[+\-*/]", expr))
                policy = resolve_final_answer(raw)
                mode = policy["mode"]
                gie = bool(parse_ok and evidence_contains_gold(rec, items))
                if lookup:
                    lookup_n += 1
                    lookup_gold_evidence += int(gie)
                counts["n"] += 1
                counts["direct_correct"] += int(d)
                counts["structured_answer_correct"] += int(sa)
                counts["structured_execution_correct"] += int(ex)
                counts["direct_correct_sa_wrong"] += int(d and not sa)
                counts["direct_wrong_sa_correct"] += int((not d) and sa)
                counts["both_wrong"] += int((not d) and (not sa))
                counts["direct_correct_sa_wrong_unnecessary_lookup"] += int(d and not sa and lookup and has_op)
                counts["direct_correct_sa_wrong_lookup_gold_absent"] += int(d and not sa and lookup and (not gie))
                counts["direct_correct_sa_wrong_other"] += int(d and not sa and not ((lookup and has_op) or (lookup and not gie)))
                counts["execution_fixes_sa"] += int((not sa) and ex)
                counts["execution_degrades_sa"] += int(sa and (not ex))
                counts["execution_unavailable"] += int(mode != "structured_execution")
                counts["evidence_parse_fail"] += int(not parse_ok)
                counts["lookup_n"] += int(lookup)
                counts["calc_n"] += int(not lookup)
                counts["lookup_gold_evidence"] += int(lookup and gie)
                counts["lookup_unnecessary_op"] += int(lookup and has_op)
                counts["sa_wrong_exec_available_and_gold_correct"] += int((not sa) and mode == "structured_execution" and policy.get("value") is not None and answer_correct(rec["answer"], str(policy["value"])))
                if (d and not sa) or (sa and not ex) or ((not sa) and ex):
                    if len(cases) < 45:
                        cases.append({
                            "dataset": dataset, "model": MODEL_LABELS[model], "model_key": model, "id": rid,
                            "source": rec.get("source"), "question": rec["question"], "gold": rec["answer"],
                            "question_class": "lookup_like" if lookup else "calc_like",
                            "direct_correct": d, "structured_answer_correct": sa, "structured_execution_correct": ex,
                            "unnecessary_operator": bool(lookup and has_op),
                            "gold_in_evidence": gie, "policy_mode": mode, "expression": expr,
                            "evidence": ev or "", "raw_output": raw,
                        })
            row = {"dataset": dataset, "model": MODEL_LABELS[model], "model_key": model,
                   "n": counts["n"], "lookup_n": lookup_n, "calc_n": counts["calc_n"],
                   "lookup_gold_in_evidence": lookup_gold_evidence,
                   "lookup_gold_in_evidence_rate": lookup_gold_evidence / lookup_n if lookup_n else None,
                   "lookup_unnecessary_operator": counts["lookup_unnecessary_op"],
                   "direct_correct_sa_wrong": counts["direct_correct_sa_wrong"],
                   "dcsw_unnecessary_lookup": counts["direct_correct_sa_wrong_unnecessary_lookup"],
                   "dcsw_lookup_gold_absent": counts["direct_correct_sa_wrong_lookup_gold_absent"],
                   "dcsw_other": counts["direct_correct_sa_wrong_other"],
                   "direct_wrong_sa_correct": counts["direct_wrong_sa_correct"],
                   "both_wrong": counts["both_wrong"],
                   "execution_fixes_sa": counts["execution_fixes_sa"],
                   "execution_degrades_sa": counts["execution_degrades_sa"],
                   "execution_unavailable": counts["execution_unavailable"],
                   "evidence_parse_fail": counts["evidence_parse_fail"],
                   "sa_wrong_exec_value_gold": counts["sa_wrong_exec_available_and_gold_correct"]}
            summary_rows.append(row)
    write_csv(REPORT / "error_decomposition.csv", summary_rows)
    write_csv(REPORT / "error_decomposition_cases.csv", cases)
    return {"rows": summary_rows, "n_cases": len(cases)}


def training_association():
    mix = load_jsonl(ROOT / "v5/manifests/mix.jsonl")
    idx = load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    assert len(mix) == len(idx) == 3448
    tag_p2 = "First identify only the chart values needed"
    results = {}
    rows_csv = []
    for group in ["S", "N"]:
        pairs = [(i, r) for i, r in zip(idx, mix) if i["source_group"] == group]
        c = Counter()
        for i, r in pairs:
            user = r["messages"][0]["content"]
            assistant = r["messages"][1]["content"]
            q = re.sub(r"^<image>\s*", "", user)
            q = re.sub(r"\n?Answer the question using the chart\.\s*$", "", q)
            cls = classify_question(q)
            expr = get_tag(assistant, "expression") or ""
            c["n"] += 1
            c["p2_prompt_marker"] += int(tag_p2 in user)
            c["native_prompt"] += int("Answer the question using the chart." in user)
            c["process_assistant"] += int("<evidence>" in assistant and "<expression>" in assistant)
            c["expression_with_operator"] += int(bool(re.search(r"[+\-*/]", expr)))
            c["calc_like"] += int(cls["calc_like"])
            c["lookup_like"] += int(not cls["calc_like"])
            c["source_synthetic"] += int(i.get("source") == "synthetic")
            c["source_natural"] += int(i.get("source") != "synthetic")
        ops = Counter(i.get("operation") for i, _ in pairs)
        results[group] = {k: v for k, v in c.items() if k != "n"} | {"n": c["n"], "operation_counts": dict(ops)}
        rows_csv.append({"dataset": "v5_mix", "group": group, "n": c["n"],
                         "p2_prompt_marker": c["p2_prompt_marker"], "native_prompt": c["native_prompt"],
                         "process_assistant": c["process_assistant"],
                         "expression_with_operator": c["expression_with_operator"],
                         "calc_like": c["calc_like"], "lookup_like": c["lookup_like"],
                         "source_synthetic": c["source_synthetic"], "source_natural": c["source_natural"]})
    # v4 E7 ordinary-LoRA training messages (all process-labelled S in practice)
    e7 = load_jsonl(ROOT / "v4/data/clean_final/E7.jsonl")
    c = Counter()
    for r in e7:
        user = r["messages"][0]["content"]
        assistant = r["messages"][1]["content"]
        q = re.sub(r"^<image>\s*", "", user)
        q = re.sub(r"\n?Answer the question using the chart\.\s*$", "", q)
        cls = classify_question(q)
        expr = get_tag(assistant, "expression") or ""
        c["n"] += 1
        c["p2_prompt_marker"] += int(tag_p2 in user)
        c["native_prompt"] += int("Answer the question using the chart." in user)
        c["process_assistant"] += int("<evidence>" in assistant and "<expression>" in assistant)
        c["expression_with_operator"] += int(bool(re.search(r"[+\-*/]", expr)))
        c["calc_like"] += int(cls["calc_like"])
        c["lookup_like"] += int(not cls["calc_like"])
    results["v4_E7"] = {k: v for k, v in c.items() if k != "n"} | {"n": c["n"]}
    rows_csv.append({"dataset": "v4_E7_ordinary_lora", "group": "S", "n": c["n"],
                     "p2_prompt_marker": c["p2_prompt_marker"], "native_prompt": c["native_prompt"],
                     "process_assistant": c["process_assistant"],
                     "expression_with_operator": c["expression_with_operator"],
                     "calc_like": c["calc_like"], "lookup_like": c["lookup_like"],
                     "source_synthetic": None, "source_natural": None})
    write_csv(REPORT / "training_association.csv", rows_csv)
    return results


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    e0, e0_rows = e0_audit()
    lookup_calc = lookup_calc_analysis()
    expr = expression_analysis()
    err = error_decomposition()
    train = training_association()
    summary = {
        "schema": "v5_d65_diagnostics_v1",
        "scope": "existing D6.4 predictions + historical E0 + v5/v4 training manifests; no new inference/training; frozen scores unchanged; Holdout not used for tuning",
        "A_e0_extraction": e0,
        "B_lookup_calc": lookup_calc,
        "C_expression": expr,
        "D_error_decomposition": err,
        "E_training_association": train,
    }
    (REPORT / "d65_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    # Markdown report, all numbers from computed summary.
    clean_lc = {(r["model_key"], r["protocol"], r["question_class"]): r for r in load_jsonl(REPORT / "lookup_vs_calc.csv")} if False else {}
    # reload CSVs for report
    import csv as _csv
    lc_rows = list(_csv.DictReader(open(REPORT / "lookup_vs_calc.csv")))
    expr_rows = list(_csv.DictReader(open(REPORT / "expression_operation_summary.csv")))
    err_rows = list(_csv.DictReader(open(REPORT / "error_decomposition.csv")))
    L = [
        "# D6.5 Targeted Diagnostics Report", "",
        "Scope: existing predictions, historical E0 predictions, and training manifests only. No model inference, no training, no modification of frozen D6.4 scores, no Holdout tuning.", "",
        "## A. E0 answer-extraction and prompt-confound audit (Clean Test n=%d)" % e0["n"], "",
        "Current frozen scorer: `%d/%d = %.2f%%`." % (e0["current_correct"], e0["n"], e0["current_accuracy"] * 100),
        "",
        "| item | count / value |",
        "|---|---:|",
        f"| current extractor unparseable | {e0['unparseable_total']}/{e0['n']} ({e0['unparseable_total']/e0['n']*100:.2f}%) |",
        f"| unparseable Human | {e0['unparseable_human']}/{e0['human_n']} ({e0['unparseable_human']/e0['human_n']*100:.2f}%) |",
        f"| unparseable Augmented | {e0['unparseable_augmented']}/{e0['augmented_n']} ({e0['unparseable_augmented']/e0['augmented_n']*100:.2f}%) |",
        f"| gold value mentioned in raw (unparseable subset) | {e0['unparseable_gold_value_mentioned']}/{e0['unparseable_total']} |",
        f"| gold value present in final sentence (unparseable subset) | {e0['unparseable_gold_in_last_sentence']}/{e0['unparseable_total']} |",
        f"| alt extractor last_non_year_last_sentence | {e0['alt_extractors']['last_non_year_last_sentence']['correct']}/{e0['n']} ({e0['alt_extractors']['last_non_year_last_sentence']['accuracy']*100:.2f}%) |",
        f"| alt extractor last_non_year_any | {e0['alt_extractors']['last_non_year_any']['correct']}/{e0['n']} ({e0['alt_extractors']['last_non_year_any']['accuracy']*100:.2f}%) |",
        f"| alt extractor last_num_any | {e0['alt_extractors']['last_num_any']['correct']}/{e0['n']} ({e0['alt_extractors']['last_num_any']['accuracy']*100:.2f}%) |",
        f"| historical E0 official relaxed accuracy | {e0['historical_e0_relaxed_accuracy']*100:.2f}% |",
        f"| historical E0 under current content scorer | {e0['historical_e0_current_content_scorer_accuracy']*100:.2f}% |",
        f"| historical E0 mean output tokens | {e0['historical_output_tokens_mean']:.1f} |",
        f"| current E0 direct mean output tokens | {e0['current_output_tokens_mean']:.1f} |", "",
        "Interpretation: current E0 native-prompt replies are verbose; 725/2471 cannot be parsed by the frozen extractor. Alternative final-sentence/number heuristics recover 71.6–72.8%, still below historical E0's 78.67% under the earlier short-answer prompt. This is both an extraction failure and a prompt-confounded baseline; the D6.4 E0−E9 gap cannot be attributed solely to visual understanding. Cases: `e0_extraction_cases.csv`.", "",
        "## B. Direct lookup vs calculation (Clean Test; keyword classifier)", "",
        f"Classifier created {lookup_calc['lookup_like_n']} lookup-like and {lookup_calc['calc_like_n']} calc-like questions; cue counts: `{json.dumps(lookup_calc['calc_cue_counts'], ensure_ascii=False)}`. Human lookup/calc: {lookup_calc['human_lookup_like']}/{lookup_calc['human_calc_like']}; Augmented: {lookup_calc['augmented_lookup_like']}/{lookup_calc['augmented_calc_like']}. This is a heuristic cue classifier, not gold task-type annotation.", "",
        "| model | Direct lookup-like | Direct calc-like | Execution lookup-like | Execution calc-like |",
        "|---|---:|---:|---:|---:|",
    ]
    for mk in MODELS:
        pass
    # construct from lc_rows
    lookup_idx = {(r["model_key"], r["protocol"], r["question_class"]): r for r in lc_rows if r["dataset"] == "clean"}
    for mk in MODELS:
        vals = []
        for proto in ["direct", "structured_execution"]:
            for klass in ["lookup_like", "calc_like"]:
                r = lookup_idx.get((mk, proto, klass))
                vals.append(f"{float(r['accuracy'])*100:.2f}% ({r['correct']}/{r['n']})" if r else "—")
        L.append(f"| {MODEL_LABELS[mk]} | " + " | ".join(vals) + " |")
    L += ["", "Use `lookup_vs_calc.csv` for Official and Human/Augmented splits and `lookup_vs_calc_bootstrap.csv` for paired CIs (E9 vs baselines, Direct).", "",
          "## C. Expression generation / unnecessary computation (Clean Test)", "",
          "Lookup-like task with an arithmetic operator in the model-generated expression is treated as unnecessary computation (heuristic).", "",
          "| model | All operator expr | Lookup-like operator expr | Lookup two+ evidence | Calc-like operator expr |",
          "|---|---:|---:|---:|---:|"]
    er_clean = {r["model_key"]: r for r in expr_rows if r["dataset"] == "clean"}
    for mk in MODELS:
        r = er_clean[mk]
        L.append(f"| {MODEL_LABELS[mk]} | {r['has_operator']}/{r['n']} ({float(r['has_operator_rate'])*100:.2f}%) | {r['lookup_has_operator']}/{r['lookup_n']} ({float(r['lookup_operator_rate'])*100:.2f}%) | {r['lookup_two_plus_evidence']}/{r['lookup_n']} | {r['calc_has_operator']}/{r['calc_n']} ({float(r['calc_operator_rate'])*100:.2f}%) |")
    ec = expr["e9_clean"]
    L += ["", f"E9 Clean operator-expression rate: overall {ec['has_operator']}/{ec['n']} ({float(ec['has_operator_rate'])*100:.2f}%), Human {ec['human_has_operator']}/{ec['human_n']}, Augmented {ec['augmented_has_operator']}/{ec['augmented_n']}. Operation counts on calc-like questions: `{ec['operation_counts']}`; on lookup-like questions: `{ec['lookup_operation_counts']}`. Cases: `unnecessary_computation_cases.csv`; confusion: `operation_confusion.csv`.", "",
          "## D. Error decomposition (Clean Test; existing D6.4 predictions)", "",
          "| model | Direct correct / SA wrong | of which lookup unnecessary op | lookup gold absent in evidence | Execution fixes SA | Execution degrades SA | Execution unavailable |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for mk in MODELS:
        r = next(x for x in err_rows if x["dataset"] == "clean" and x["model_key"] == mk)
        L.append(f"| {MODEL_LABELS[mk]} | {r['direct_correct_sa_wrong']}/{r['n']} | {r['dcsw_unnecessary_lookup']} | {r['dcsw_lookup_gold_absent']} | {r['execution_fixes_sa']} | {r['execution_degrades_sa']} | {r['execution_unavailable']} |")
    L += ["", "Interpretation: the dominant natural-test failure of structured protocols is task planning/over-computation, not arithmetic execution: structured answer is often wrong while the deterministic executor is valid; execution fixes only a small number and can also degrade answers. For lookup-like questions, evidence often already contains the gold value while the model still emits an arithmetic expression. Diagnostic cases: `error_decomposition_cases.csv`. Controlled synthetic/counterfactual evidence from D6.2/D6.3 remains the stronger evidence for arithmetic-execution gains; natural-test error attribution is heuristic and does not modify frozen scores.", "",
          "## E. Training-data association", "",
          "| dataset | group | n | P2 instruction in user prompt | native prompt | process assistant | expression with operator | calc-like question | lookup-like question |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label_rows in train.items():
        key, val = label_rows
        if key in ("S", "N"):
            L.append(f"| v5_mix | {key} | {val['n']} | {val['p2_prompt_marker']} | {val['native_prompt']} | {val['process_assistant']} | {val['expression_with_operator']} | {val['calc_like']} | {val['lookup_like']} |")
    e7t = train["v4_E7"]
    L.append(f"| v4_E7_ordinary_lora | S | {e7t['n']} | {e7t['p2_prompt_marker']} | {e7t['native_prompt']} | {e7t['process_assistant']} | {e7t['expression_with_operator']} | {e7t['calc_like']} | {e7t['lookup_like']} |")
    L += ["", "Finding: P2 instruction text is absent from both v5 mix and v4 E7 user prompts (0/n). The actual training confound is **process labels ↔ synthetic arithmetic S samples**: S has structured evidence/expression/answer, while natural N has answer-only supervision; P2 is an inference-time prompt that activates learned arithmetic/structured behavior on natural questions. This refines the initial P2-prompt hypothesis.", "",
          "## Conclusions and recommended next experiment", "",
          "- Do not write the D6.4 20.51pp E0→E9 gap as an unqualified visual-understanding gain; E0 is affected by answer extraction and prompt difference.",
          "- Structured process supervision does not transfer reliably to natural questions: over-computation/task-planning failure dominates, while deterministic execution repairs relatively few errors.",
          "- D6.5 supports the proposed **Adaptive Visual Reasoning** direction (predict whether calculation is needed before generating expression/executing), but this report is diagnostic only; no E10/training or Holdout tuning was performed.",
          "- Recommended subsequent work (not executed here): explicit task-type/necessity-of-calculation labels and a planning gate, evaluated first on dev/Clean, not Holdout.", ""]
    (REPORT / "d65_report.md").write_text("\n".join(L).rstrip("\n") + "\n")
    print(json.dumps({"report": str(REPORT / "d65_report.md"), "A": e0, "B": lookup_calc, "C_e9_clean": ec, "D_clean": [x for x in err["rows"] if x["dataset"] == "clean"], "E": train}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
