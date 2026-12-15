#!/usr/bin/env python3
import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/d4_2"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v5"))
from chart_eval import evaluate, get_tag, parse_evidence, align_evidence, norm_text, norm_unit  # noqa: E402
from build_d4_1_audit import normalize_three_field_evidence  # noqa: E402

MODELS = [
    ("E7", "v5/predictions/hfull_p2_E7/predictions.jsonl"),
    ("Mix432", "v5/predictions/d4_hfull_p2_mix432/predictions.jsonl"),
    ("E8432", "v5/predictions/d4_hfull_p2_e8432/predictions.jsonl"),
]
HFULL = ROOT / "v4/data/h_full_300.jsonl"
MIX_INDEX = ROOT / "v5/manifests/mix_index.jsonl"
MIX = ROOT / "v5/manifests/mix.jsonl"
TOKENIZER_DIR = ROOT / "qwen/Qwen3-VL-2B-Instruct"
EVID_RE = re.compile(r"<evidence>(.*?)</evidence>", flags=re.S)


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def ignore_unit_f1(pred_items, gold_items):
    if not pred_items or not gold_items:
        return 0.0
    _, pairs = align_evidence(pred_items, gold_items)
    tp = 0
    for p, g in pairs:
        if abs(float(p["value"]) - float(g["value"])) <= 1e-9 * max(1.0, abs(float(g["value"]))):
            tp += 1
    fp = len(pred_items) - tp
    fn = len(gold_items) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def categories(target):
    n = len(target)
    c = ["other"] * n
    for m in re.finditer(r"<evidence>(.*?)</evidence>", target, flags=re.S):
        for p in range(m.start(), m.end()):
            c[p] = "evidence_tag"
        pos = m.start(1)
        end = m.start(1) + len(m.group(1))
        while pos < end:
            sem = target.find(";", pos, end)
            stop = end if sem < 0 else sem + 1
            eq = target.find("=", pos, stop)
            for p in range(pos, stop):
                c[p] = "separator"
            if eq >= 0:
                vs = pos
                while vs < eq and target[vs].isspace():
                    vs += 1
                for p in range(vs, eq):
                    c[p] = "variable"
                c[eq] = "separator"
                p = eq + 1
                fields = []
                while p < stop and target[p] != ";":
                    bar = target.find("|", p, stop)
                    e = stop if bar < 0 else bar
                    fields.append((p, e))
                    if bar < 0:
                        break
                    c[bar] = "separator"
                    p = bar + 1
                for name, (a, b) in zip(["category", "series", "value", "unit"], fields[:4]):
                    for k in range(a, b):
                        c[k] = name
            if sem >= 0:
                c[sem] = "separator"
            pos = stop
    for m in re.finditer(r"<expression>(.*?)</expression>", target, flags=re.S):
        for p in range(m.start(), m.end()):
            c[p] = "expression_tag"
        for p in range(m.start(1), m.start(1) + len(m.group(1))):
            c[p] = "expression_content"
    for m in re.finditer(r"<answer>(.*?)</answer>", target, flags=re.S):
        for p in range(m.start(), m.end()):
            c[p] = "answer_tag"
        for p in range(m.start(1), m.start(1) + len(m.group(1))):
            c[p] = "answer_content"
    return c


def token_categories(target, tokenizer):
    enc = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    cls = categories(target)
    cats = []
    for a, b in offs:
        if b > a:
            k = b - 1
            while k >= a and target[k].isspace():
                k -= 1
            if k >= a:
                cats.append(cls[k])
            else:
                fallback = cls[a]
                cats.append(fallback if fallback not in ("other", "whitespace") else "whitespace")
        else:
            cats.append("other")
    return ids, cats


def gold_target(g):
    ev = "; ".join(f"{e['id']}={e['category']}|{e['series']}|{e['value']}|{e['unit']}" for e in g["evidence"])
    return f"<evidence>{ev}</evidence><expression>{g['expression']}</expression><answer>{g['answer']}</answer>"


def group_counts(counts):
    get = lambda k: counts.get(k, 0)
    out = dict(counts)
    out["evidence_content"] = get("category") + get("series") + get("value")
    out["evidence_structure_no_tags"] = get("unit") + get("variable") + get("separator")
    out["evidence_tags"] = get("evidence_tag")
    out["evidence_all"] = sum(get(k) for k in ["category", "series", "value", "unit", "variable", "separator", "evidence_tag"])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hfull = {r["id"]: r for r in load_jsonl(HFULL)}
    # 1. Three-level evidence diagnostic, 900 rows.
    diagnostic_rows = []
    diagnostic_summary = []
    for model, pred_path in MODELS:
        preds = load_jsonl(ROOT / pred_path)
        n = len(preds)
        total_strict = total_lenient = total_ignore = 0.0
        n_strict_fmt = n_lenient_fmt = n_strict_exec = n_lenient_exec = 0
        n_changed = 0
        n_gold_no_unit_changed = 0
        n_gold_has_unit_changed = 0
        n_invalid_ans = 0
        for p in preds:
            g = hfull[p["id"]]
            raw = p.get("raw_output") or ""
            normalized, missing, _ = normalize_three_field_evidence(raw)
            changed = normalized != raw
            s = evaluate(raw, g, "P2")
            l = evaluate(normalized, g, "P2")
            try:
                pred_items = parse_evidence(get_tag(normalized, "evidence")) if get_tag(normalized, "evidence") is not None else []
            except Exception:
                pred_items = []
            ign = ignore_unit_f1(pred_items, g.get("evidence") or [])
            total_strict += float(s["evidence_f1"] or 0.0)
            total_lenient += float(l["evidence_f1"] or 0.0)
            total_ignore += float(ign)
            n_strict_fmt += bool(s["format_validity"])
            n_lenient_fmt += bool(l["format_validity"])
            n_strict_exec += bool(s["execution_accuracy"])
            n_lenient_exec += bool(l["execution_accuracy"])
            if not s["format_validity"] and s["answer_accuracy"]:
                n_invalid_ans += 1
            if changed:
                n_changed += 1
                if all(not str(e.get("unit", "")).strip() for e in (g.get("evidence") or [])):
                    n_gold_no_unit_changed += 1
                else:
                    n_gold_has_unit_changed += 1
            diagnostic_rows.append({
                "model": model, "id": p["id"], "question": g.get("question", ""), "gold_answer": g.get("answer", ""),
                "raw_output": raw, "normalized_output": normalized, "normalization_changed": changed,
                "changed_item_count": sum(bool(x) for x in missing),
                "strict_evidence_f1": s["evidence_f1"], "lenient_evidence_f1": l["evidence_f1"], "ignore_unit_evidence_f1": ign,
                "strict_execution_accuracy": bool(s["execution_accuracy"]), "lenient_execution_accuracy": bool(l["execution_accuracy"]),
                "strict_format_valid": bool(s["format_validity"]), "lenient_format_valid": bool(l["format_validity"]),
                "strict_answer_accuracy": bool(s["answer_accuracy"]), "lenient_answer_accuracy": bool(l["answer_accuracy"]),
                "gold_has_no_unit": all(not str(e.get("unit", "")).strip() for e in (g.get("evidence") or [])),
            })
        diagnostic_summary.append({
            "model": model, "n": n,
            "strict_evidence_f1": total_strict / n, "lenient_evidence_f1": total_lenient / n, "ignore_unit_evidence_f1": total_ignore / n,
            "strict_execution_accuracy": n_strict_exec / n, "lenient_execution_accuracy": n_lenient_exec / n,
            "strict_format_valid": n_strict_fmt, "lenient_format_valid": n_lenient_fmt,
            "strict_invalid_format_but_answer_correct": n_invalid_ans,
            "normalization_changed_predictions": n_changed,
            "changed_gold_no_unit": n_gold_no_unit_changed, "changed_gold_has_unit": n_gold_has_unit_changed,
        })
    with open(OUT / "D41_unit_diagnostic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostic_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(diagnostic_rows)
    with open(OUT / "unit_diagnostic_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostic_summary[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(diagnostic_summary)
    # 2. Token audit on S training data and Hfull gold responses.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    mix_index = [x for x in load_jsonl(MIX_INDEX) if x["source_group"] == "S"]
    mix_rows = load_jsonl(MIX)
    train_counts = collections.Counter()
    train_sup_total = 0
    max_extra = 0
    for x in mix_index:
        target = mix_rows[x["line_no"] - 1]["messages"][1]["content"]
        ids, cats = token_categories(target, tokenizer)
        extra = int(x["supervised_tokens"]) - len(ids)
        if extra < 0:
            raise ValueError("negative extra token count")
        max_extra = max(max_extra, extra)
        train_counts.update(cats)
        if extra:
            train_counts["answer_end"] += extra
        train_sup_total += int(x["supervised_tokens"])
    if sum(train_counts.values()) != train_sup_total:
        raise ValueError(f"S token sum mismatch: {sum(train_counts.values())} != {train_sup_total}")
    token_rows = []
    for dataset, counts in [("train_S_1948", train_counts)]:
        grouped = group_counts(dict(counts))
        total = sum(counts.values())
        evidence_total = grouped["evidence_all"]
        for field, count in sorted(counts.items()):
            token_rows.append({"dataset": dataset, "field_group": "raw", "field": field, "token_count": count, "share_of_evidence": count / evidence_total, "share_of_target": count / total, "tokens_per_sample": count / len(mix_index)})
        for field in ["evidence_content", "evidence_structure_no_tags", "evidence_tags", "evidence_all"]:
            token_rows.append({"dataset": dataset, "field_group": "group", "field": field, "token_count": grouped[field], "share_of_evidence": grouped[field] / evidence_total, "share_of_target": grouped[field] / total, "tokens_per_sample": grouped[field] / len(mix_index)})
    # Hfull token counts from CE outputs (same target format as teacher forcing).
    for model in ["E7", "Mix432", "E8432"]:
        ce = json.loads((OUT / f"field_ce_{model}.json").read_text())
        # identical across models; take first
        if model == "E7":
            counts = {k: v["token_count"] for k, v in ce["fields"].items()}
            grouped = group_counts(counts); total = sum(counts.values()); evidence_total = grouped["evidence_all"]
            for field, count in sorted(counts.items()):
                token_rows.append({"dataset": "hfull_300_P2", "field_group": "raw", "field": field, "token_count": count, "share_of_evidence": count / evidence_total, "share_of_target": count / total, "tokens_per_sample": count / ce["n_samples"]})
            for field in ["evidence_content", "evidence_structure_no_tags", "evidence_tags", "evidence_all"]:
                token_rows.append({"dataset": "hfull_300_P2", "field_group": "group", "field": field, "token_count": grouped[field], "share_of_evidence": grouped[field] / evidence_total, "share_of_target": grouped[field] / total, "tokens_per_sample": grouped[field] / ce["n_samples"]})
    with open(OUT / "field_token_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(token_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(token_rows)
    # 3. Field CE from teacher-forced Hfull P2 gold responses.
    field_ce_rows = []
    for model in ["E7", "Mix432", "E8432"]:
        ce = json.loads((OUT / f"field_ce_{model}.json").read_text())
        for field, v in sorted(ce["fields"].items()):
            field_ce_rows.append({"model": model, "field": field, "token_count": v["token_count"], "ce_sum": v["ce_sum"], "mean_ce": v["mean_ce"]})
        # grouped CE, aggregated from token counts and ce sums
        groups = {
            "evidence_content": ["category", "series", "value"],
            "evidence_structure_no_tags": ["unit", "variable", "separator"],
            "evidence_tags": ["evidence_tag"],
            "evidence_all": ["category", "series", "value", "unit", "variable", "separator", "evidence_tag"],
        }
        for gname, members in groups.items():
            tc = sum(ce["fields"].get(k, {}).get("token_count", 0) for k in members)
            cs = sum(ce["fields"].get(k, {}).get("ce_sum", 0.0) for k in members)
            field_ce_rows.append({"model": model, "field": gname, "token_count": tc, "ce_sum": cs, "mean_ce": cs / tc if tc else None})
    with open(OUT / "field_ce.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "field", "token_count", "ce_sum", "mean_ce"], lineterminator="\n"); w.writeheader(); w.writerows(field_ce_rows)
    # 4. Field error rates from D4 Hfull predictions (lenient parse).
    field_error_rows = []
    for model, pred_path in MODELS:
        preds = load_jsonl(ROOT / pred_path)
        gold_items_total = 0
        parsed_items_total = 0
        parsed_gold_items = 0
        parse_fail_predictions = 0
        pred_with_missing_field = 0
        # fields: category, series, value, unit, plus unit_nonempty denominator
        all_errors = collections.Counter()
        parsed_errors = collections.Counter()
        unit_nonempty_total = 0
        unit_nonempty_errors = 0
        for p in preds:
            g = hfull[p["id"]]
            raw = p.get("raw_output") or ""
            normalized, missing, _ = normalize_three_field_evidence(raw)
            if any(missing):
                pred_with_missing_field += 1
            items, _ = (None, None)
            try:
                ev = get_tag(normalized, "evidence")
                items = parse_evidence(ev) if ev is not None else []
            except Exception:
                items = None
            gold = g.get("evidence") or []
            gold_items_total += len(gold)
            if items is None:
                parse_fail_predictions += 1
                for field in ["category", "series", "value", "unit"]:
                    all_errors[field] += len(gold)
                for gi in gold:
                    if str(gi.get("unit", "")).strip():
                        unit_nonempty_total += 1
                        unit_nonempty_errors += 1
                continue
            parsed_items_total += len(items)
            parsed_gold_items += len(gold)
            used = set()
            for gi in gold:
                match = None
                # Align by semantic evidence key first; variable names alone are not gold labels.
                for j, pi in enumerate(items):
                    if j in used:
                        continue
                    if norm_text(pi.get("category", "")) == norm_text(gi.get("category", "")) and norm_text(pi.get("series", "")) == norm_text(gi.get("series", "")):
                        match = j; break
                if match is None:
                    for j, pi in enumerate(items):
                        if j in used:
                            continue
                        if str(pi.get("var", "")).lower() == str(gi.get("id", "")).lower():
                            match = j; break
                if match is None:
                    for field in ["category", "series", "value", "unit"]:
                        all_errors[field] += 1; parsed_errors[field] += 1
                    if str(gi.get("unit", "")).strip():
                        unit_nonempty_total += 1; unit_nonempty_errors += 1
                    continue
                used.add(match); pi = items[match]
                checks = {
                    "category": norm_text(pi.get("category", "")) == norm_text(gi.get("category", "")),
                    "series": norm_text(pi.get("series", "")) == norm_text(gi.get("series", "")),
                    "value": abs(float(pi.get("value", 0)) - float(gi.get("value", 0))) <= 1e-9 * max(1.0, abs(float(gi.get("value", 0)))),
                    "unit": norm_unit(pi.get("unit", "")) == norm_unit(gi.get("unit", "")),
                }
                for field, ok in checks.items():
                    if not ok:
                        all_errors[field] += 1; parsed_errors[field] += 1
                if str(gi.get("unit", "")).strip():
                    unit_nonempty_total += 1
                    if not checks["unit"]:
                        unit_nonempty_errors += 1
        for field in ["category", "series", "value", "unit"]:
            field_error_rows.append({"model": model, "field": field, "scope": "all_gold_items", "error_count": all_errors[field], "n": gold_items_total, "error_rate_pct": all_errors[field] / gold_items_total * 100.0})
            field_error_rows.append({"model": model, "field": field, "scope": "parsed_predictions_only", "error_count": parsed_errors[field], "n": parsed_gold_items, "error_rate_pct": parsed_errors[field] / parsed_gold_items * 100.0 if parsed_gold_items else None})
        field_error_rows.append({"model": model, "field": "unit", "scope": "gold_unit_nonempty_all", "error_count": unit_nonempty_errors, "n": unit_nonempty_total, "error_rate_pct": unit_nonempty_errors / unit_nonempty_total * 100.0 if unit_nonempty_total else None})
        field_error_rows.append({"model": model, "field": "structure", "scope": "predictions_missing_trailing_unit_field", "error_count": pred_with_missing_field, "n": len(preds), "error_rate_pct": pred_with_missing_field / len(preds) * 100.0})
        field_error_rows.append({"model": model, "field": "structure", "scope": "predictions_lenient_parse_failure", "error_count": parse_fail_predictions, "n": len(preds), "error_rate_pct": parse_fail_predictions / len(preds) * 100.0})
    with open(OUT / "field_error_rates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "field", "scope", "error_count", "n", "error_rate_pct"], lineterminator="\n"); w.writeheader(); w.writerows(field_error_rows)
    # integrity
    strict_vals = {r["model"]: round(r["strict_evidence_f1"] * 100, 2) for r in diagnostic_summary}
    lenient_vals = {r["model"]: round(r["lenient_evidence_f1"] * 100, 2) for r in diagnostic_summary}
    ignore_vals = {r["model"]: round(r["ignore_unit_evidence_f1"] * 100, 2) for r in diagnostic_summary}
    integrity = {
        "schema": "v5_d4_2_integrity_v1",
        "n_hfull_rows": len(diagnostic_rows),
        "unit_diagnostic_strict_f1_pct": strict_vals,
        "unit_diagnostic_lenient_f1_pct": lenient_vals,
        "unit_diagnostic_ignore_unit_f1_pct": ignore_vals,
        "changed_predictions_gold_unit_context": {r["model"]: {"changed": r["normalization_changed_predictions"], "gold_no_unit": r["changed_gold_no_unit"], "gold_has_unit": r["changed_gold_has_unit"]} for r in diagnostic_summary},
        "train_S_supervised_tokens": train_sup_total,
        "train_S_token_count_sum": sum(train_counts.values()),
        "hfull_field_ce_models": ["E7", "Mix432", "E8432"],
        "field_ce_n_samples": {m: json.loads((OUT / f"field_ce_{m}.json").read_text())["n_samples"] for m in ["E7", "Mix432", "E8432"]},
    }
    integrity["all_pass"] = bool(integrity["n_hfull_rows"] == 900 and integrity["train_S_supervised_tokens"] == integrity["train_S_token_count_sum"] and all(integrity["field_ce_n_samples"].values()))
    (OUT / "d4_2_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    # markdown
    lines = ["# D4.2 Evidence internal field token, loss, and unit diagnostic audit", "", "No retraining or new generation was performed. The field CE audit uses teacher-forced H-full 300 P2 gold responses only; teacher forcing is an audit forward pass, not a new inference evaluation.", "", "## Three-level Evidence F1 and unit diagnostic (H-full 300)", "", "| model | strict F1 | lenient F1 | ignore-unit F1 | changed predictions | changed gold no-unit | changed gold has-unit |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in diagnostic_summary:
        lines.append(f"| {r['model']} | {r['strict_evidence_f1']*100:.2f}% | {r['lenient_evidence_f1']*100:.2f}% | {r['ignore_unit_evidence_f1']*100:.2f}% | {r['normalization_changed_predictions']} | {r['changed_gold_no_unit']} | {r['changed_gold_has_unit']} |")
    lines += ["", "The corrected `missing_unit_field` count in D4.1 now matches the number of predictions changed by normalization: Mix-432 89, E8-432 195 (including 15 E8 predictions that still have another parse error). Among E8's 195 changed predictions, 67 gold evidences have no unit and 128 have at least one non-empty unit.", "", "## Token counts in S training data (1,948 examples)", "", "| field | tokens | share of evidence tokens | share of target tokens |", "|---|---:|---:|---:|"]
    train_tokens = {r["field"]: r for r in token_rows if r["dataset"] == "train_S_1948" and r["field_group"] == "raw"}
    for field in ["category", "series", "value", "unit", "variable", "separator", "evidence_tag", "expression_content", "answer_content", "answer_end"]:
        if field in train_tokens:
            r = train_tokens[field]
            lines.append(f"| {field} | {r['token_count']} | {r['share_of_evidence']*100:.2f}% | {r['share_of_target']*100:.2f}% |")
    group_tokens = {r["field"]: r for r in token_rows if r["dataset"] == "train_S_1948" and r["field_group"] == "group"}
    lines += ["", "Grouped Evidence shares: " + f"content={group_tokens['evidence_content']['share_of_evidence']*100:.2f}%, structure_without_tags={group_tokens['evidence_structure_no_tags']['share_of_evidence']*100:.2f}%, tags={group_tokens['evidence_tags']['share_of_evidence']*100:.2f}%, all_evidence={group_tokens['evidence_all']['token_count']} tokens. Unit content is only {train_tokens['unit']['share_of_evidence']*100:.2f}% of Evidence tokens; separators/variable/tags dominate the structural share.", "", "## Field mean CE on H-full 300 P2 gold responses", "", "| field | E7 | Mix-432 | E8-432 | tokens (per model) |", "|---|---:|---:|---:|---:|"]
    ce_by = {}
    for r in field_ce_rows:
        ce_by[(r["model"], r["field"])] = r
    for field in ["category", "series", "value", "unit", "variable", "separator", "evidence_tag", "evidence_content", "evidence_structure_no_tags", "evidence_all", "expression_content", "answer_content", "answer_tag"]:
        vals = []
        for m in ["E7", "Mix432", "E8432"]:
            r = ce_by.get((m, field)); vals.append(f"{r['mean_ce']:.4f}" if r and r["mean_ce"] is not None else "N/A")
        tok = ce_by[("E7", field)]["token_count"] if ce_by.get(("E7", field)) else 0
        lines.append(f"| {field} | " + " | ".join(vals) + f" | {tok} |")
    lines += ["", "## Field error rates (H-full 300, lenient parse; denominator all gold items unless stated)", "", "| model | field | scope | errors / n | error rate |", "|---|---|---|---:|---:|"]
    for r in field_error_rows:
        if r["field"] in ["category", "series", "value", "unit"] and r["scope"] == "all_gold_items" or r["field"] == "structure" or r["scope"] == "gold_unit_nonempty_all":
            lines.append(f"| {r['model']} | {r['field']} | {r['scope']} | {r['error_count']}/{r['n']} | {r['error_rate_pct']:.2f}% |")
    lines += ["", "## Audit conclusion", "", "- Full-set ignore-unit F1 is E7 93.50%, Mix-432 85.00%, E8-432 77.67%; this includes lenient parse failures scoring zero. On the common parseable 251 subset (D4.3), ignore-unit F1 is E7 93.82%, Mix-432 90.84%, E8-432 91.04%, and execution accuracy is 88.05%, 77.29%, 87.65%. That subset is post-outcome selected and does not replace full-set metrics; the prior conclusion that full-set ignore-unit decline alone proves a visual evidence-extraction loss is too strong.", "- Unit-kept Evidence F1 and field errors still differ materially: E7 87.85% vs Mix 61.16% vs E8 43.43% on the common parseable subset, and E8 unit errors are 76.21% on non-empty-unit gold items. The unit/structure defect is real.", "- E8's CE profile is elevated on structure/unit tokens relative to Mix/E7: separator CE 0.281 vs 0.136/0.051, unit CE 0.081 vs 0.038/0.024, while value CE is lower. This is consistent with structure-aware supervision being a plausible next intervention, but it is diagnostic evidence, not proof that changing weights will improve execution.", "- Unit content is a small token fraction (2.43% of Evidence tokens); separators, variable markers and tags are much larger structural parts. E9 should therefore specify which structure tokens receive weight and be evaluated against both strict and ignore-unit F1; do not jump directly to untested weight grids.", "- D4.2 did not start E9; data, models, and existing scoring remained unchanged during this audit. See `v5/reports/e9/` for the subsequent field-aware implementation and smoke validation.", ""]
    (OUT / "d4_2_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"diagnostic_summary": diagnostic_summary, "integrity": integrity}, ensure_ascii=False, indent=2)[:5000])


if __name__ == "__main__":
    main()
