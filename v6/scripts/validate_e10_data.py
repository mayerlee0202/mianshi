#!/usr/bin/env python3
"""Independent structural validation of E10 first-phase artifacts."""
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REPORT = V6 / "reports"
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import get_tag, parse_evidence, parse_value, norm_unit, norm_text  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def tag(text, name, required=True):
    m = re.search(f"<{name}>(.*?)</{name}>", text or "", flags=re.S)
    if m is None:
        if required:
            raise ValueError(f"missing tag {name}")
        return None
    return m.group(1)


def main():
    rec_a = load_jsonl(V6 / "data/e10_a.jsonl")
    rec_b = load_jsonl(V6 / "data/e10_b.jsonl")
    idx_a = load_jsonl(V6 / "manifests/e10_a_index.jsonl")
    idx_b = load_jsonl(V6 / "manifests/e10_b_index.jsonl")
    h_lk = load_jsonl(V6 / "manifests/h_lookup.jsonl")
    dev_ann = load_jsonl(V6 / "manifests/dev300_task_types.jsonl")
    mix = load_jsonl(ROOT / "v5/manifests/mix.jsonl")
    mix_idx = load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    h_full = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
    src = {r["id"]: r for r in load_jsonl(ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl")}
    e9_target = {i["id"]: r["messages"][1]["content"] for i, r in zip(mix_idx, mix) if i["source_group"] == "S"}
    n_e9 = {i["id"]: r for i, r in zip(mix_idx, mix) if i["source_group"] == "N"}
    checks = {}
    checks["counts_3448"] = len(rec_a) == len(rec_b) == len(idx_a) == len(idx_b) == 3448
    checks["shuffled_line_numbers_1_to_3448"] = [x.get("line_no") for x in idx_a] == list(range(1, 3449)) and [x.get("line_no") for x in idx_b] == list(range(1, 3449))
    checks["A_B_same_shuffled_order"] = [x["sample_id"] for x in idx_a] == [x["sample_id"] for x in idx_b]
    checks["unique_sample_ids"] = len({x["sample_id"] for x in idx_a}) == 3448 and {x["sample_id"] for x in idx_a} == {x["sample_id"] for x in idx_b}
    checks["task_counts"] = dict(Counter(x["task_type"] for x in idx_a)) == {"calculate": 974, "lookup": 974, "natural": 1500}
    checks["process_1948_plan_B_1948"] = sum(x["has_process"] for x in idx_a) == 1948 and sum(x["has_plan"] for x in idx_b) == 1948 and sum(x["has_plan"] for x in idx_a) == 0
    # E10-B exact same non-plan fields / order as A
    shared_keys = ["sample_id", "parent_chart_id", "task_type", "source_group", "has_process", "operation", "chart_type", "template_family", "image", "table_path", "table_sha256", "question", "answer", "source", "unit"]
    checks["A_B_shared_metadata_same"] = all(a[k] == b[k] for a, b in zip(idx_a, idx_b) for k in shared_keys)
    # E10-A/B messages: natural exact unchanged; process B = plan + A target; same user/images
    checks["A_B_images_same"] = all(a["images"] == b["images"] for a, b in zip(rec_a, rec_b))
    checks["A_B_user_messages_same"] = all(a["messages"][0] == b["messages"][0] for a, b in zip(rec_a, rec_b))
    plan_ok = True; natural_ok = True; plan_tag_counts = Counter(); no_plan_a = True
    for ra, rb, ia, ib in zip(rec_a, rec_b, idx_a, idx_b):
        ta = ra["messages"][1]["content"]; tb = rb["messages"][1]["content"]
        if ia["has_process"]:
            expected_plan = "<plan>lookup</plan>" if ia["task_type"] == "lookup" else "<plan>calculate</plan>"
            plan_ok &= (tb == expected_plan + ta and ib["has_plan"] is True and ib["plan_label"] == ia["task_type"])
            plan_tag_counts[expected_plan] += 1
            no_plan_a &= ("<plan>" not in ta)
        else:
            expected_n = n_e9[ia["sample_id"]]
            natural_ok &= (ra["images"] == expected_n["images"] and ra["messages"] == expected_n["messages"] and ra == rb)
            natural_ok &= (tb == ta and not ib["has_plan"])
    checks["E10_B_plan_prefix_only_process"] = bool(plan_ok and plan_tag_counts == {"<plan>calculate</plan>": 974, "<plan>lookup</plan>": 974})
    checks["E10_A_no_plan_tags"] = bool(no_plan_a)
    checks["natural_1500_exact_e9"] = bool(natural_ok)
    checks["E10_A_plan_count_zero"] = all(x["plan_label"] == "" for x in idx_a)
    # Calc targets: exact E9 S except the approved 11 paired-unit consistency patches.
    patch_path = V6 / "manifests/e10_unit_pair_patch_manifest.json"
    patch = json.loads(patch_path.read_text()) if patch_path.exists() else {"pairs": []}
    patch_by_calc = {p["calc_sample_id"]: p for p in patch.get("pairs", [])}
    calc_exact = True; calc_patched = True
    for j, ia in enumerate(idx_a):
        if ia["task_type"] != "calculate": continue
        sid = ia["sample_id"]
        target = rec_a[j]["messages"][1]["content"]
        if sid in patch_by_calc:
            pp = patch_by_calc[sid]
            calc_patched &= (pp["before_target"] == e9_target[sid] and target == pp["after_target"])
        else:
            calc_exact &= (target == e9_target[sid])
    checks["calc_targets_exact_e9_except_approved_11_unit_patches"] = bool(calc_exact and calc_patched)
    checks["approved_unit_patch_pair_count_11"] = len(patch_by_calc) == 11
    # Paired evidence-unit consistency across all 974 lookup/calculate pairs
    from collections import defaultdict as _dd
    def _norm_cat(x):
        return re.sub(r"\s+", " ", str(x or "").strip().lower()).replace("-", " ")
    _par = _dd(list)
    for i, r in enumerate(idx_a):
        if r["task_type"] in ("calculate", "lookup"):
            _par[r["parent_chart_id"]].append(i)
    same_matches = 0; unit_mismatches = []; operand_mixed = []; answer_bad = []
    for p, js in _par.items():
        lk = [j for j in js if idx_a[j]["task_type"] == "lookup"][0]
        ca = [j for j in js if idx_a[j]["task_type"] == "calculate"][0]
        le = parse_evidence(tag(rec_a[lk]["messages"][1]["content"], "evidence"), allow_empty=False)[0]
        ce = parse_evidence(tag(rec_a[ca]["messages"][1]["content"], "evidence"), allow_empty=False)
        for e in ce:
            if _norm_cat(e["category"]) == _norm_cat(le["category"]) and norm_text(e["series"]) == norm_text(le["series"]):
                same_matches += 1
                if e["unit"] != le["unit"]:
                    unit_mismatches.append((idx_a[lk]["sample_id"], idx_a[ca]["sample_id"], e["unit"], le["unit"]))
        units = {e["unit"] for e in ce}
        if len(units) != 1:
            operand_mixed.append((idx_a[ca]["sample_id"], sorted(units)))
        unit0 = ce[0]["unit"]
        op = idx_a[ca]["operation"]; au = norm_unit(idx_a[ca].get("unit", ""))
        if op == "ratio":
            exp = ""
        elif op == "difference" and norm_unit(unit0) == "percent":
            exp = "pp"
        else:
            exp = unit0
        if norm_unit(exp) != au:
            answer_bad.append((idx_a[ca]["sample_id"], op, unit0, exp, idx_a[ca].get("unit", "")))
        ans = str(rec_a[ca]["messages"][1]["content"])
        ans_text = tag(ans, "answer")
        if au not in ("",):
            if au == "percent" and "%" not in ans_text:
                answer_bad.append((idx_a[ca]["sample_id"], "answer_missing_percent", ans_text))
            elif au == "pp" and "pp" not in ans_text.lower():
                answer_bad.append((idx_a[ca]["sample_id"], "answer_missing_pp", ans_text))
            elif au not in ("percent", "pp", "usd") and au not in ans_text.lower():
                answer_bad.append((idx_a[ca]["sample_id"], "answer_missing_unit", au, ans_text))
            elif au == "usd" and "dollar" not in ans_text.lower() and "usd" not in ans_text.lower():
                answer_bad.append((idx_a[ca]["sample_id"], "answer_missing_usd", ans_text))
    checks["paired_evidence_units_consistent_all_974"] = (same_matches == 967 and not unit_mismatches)
    checks["calc_operand_units_uniform_all_974"] = not operand_mixed
    checks["calc_answer_unit_rules_all_974"] = not answer_bad
    # Lookup structure / validation
    lookup_idx = [x for x in idx_a if x["task_type"] == "lookup"]
    lookup_ok = True; lookup_questions = []
    for j, ia in enumerate(idx_a):
        if ia["task_type"] != "lookup": continue
        rec = rec_a[j]; ta = rec["messages"][1]["content"]
        ev = tag(ta, "evidence"); expr = tag(ta, "expression"); ans = tag(ta, "answer")
        lookup_ok &= (expr == "" and ev.count("|") == 3)
        parsed = parse_evidence(ev, allow_empty=False)
        lookup_ok &= (len(parsed) == 1)
        pv = parse_value(ans); lookup_ok &= (pv is not None)
        item = parsed[0]
        lookup_ok &= (item["category"] in ia["question"] and item["series"] in ia["question"])
        lookup_ok &= abs(float(pv["value"]) - float(item["value"])) <= 1e-9 * max(1.0, abs(float(item["value"])))
        lookup_ok &= (norm_unit(ia["unit"]) == item["unit"])
        lookup_questions.append(ia["question"])
    checks["lookup_structure_all_974"] = bool(lookup_ok and len(lookup_questions) == 974 and len(set(lookup_questions)) == 974)
    # Parent pairing 974 calc/lookup; parent counts; operation/chart distribution
    calc = [x for x in idx_a if x["task_type"] == "calculate"]
    lookup = [x for x in idx_a if x["task_type"] == "lookup"]
    checks["calc_974_unique_parents"] = len({x["parent_chart_id"] for x in calc}) == 974
    checks["lookup_same_parents_as_calc"] = sorted(x["parent_chart_id"] for x in calc) == sorted(x["parent_chart_id"] for x in lookup)
    checks["calc_operation_counts_exact"] = dict(Counter(x["operation"] for x in calc)) == {"sum": 243, "difference": 293, "average": 244, "ratio": 194}
    checks["calc_chart_counts_exact"] = dict(Counter(x["chart_type"] for x in calc)) == {"bar": 882, "line": 77, "pie": 15}
    checks["lookup_chart_counts_exact"] = dict(Counter(x["chart_type"] for x in lookup)) == {"bar": 882, "line": 77, "pie": 15}
    checks["lookup_template_families_3"] = set(x["template_family"] for x in lookup) == {"lk_train_a", "lk_train_b", "lk_train_c"}
    # H-lookup
    h_ok = True
    h_parents = Counter(r["parent_chart_id"] for r in h_lk)
    for r in h_lk:
        ev = parse_evidence("; ".join(f"{e['id']}={e['category']}|{e['series']}|{e['value']}|{e.get('unit','')}" for e in r["evidence"]), allow_empty=False)
        h_ok &= (r["expression"] == "" and len(ev) == 1 and len(r["evidence"]) == 1)
        h_ok &= (r["answer"] and parse_value(r["answer"]) is not None)
        h_ok &= (r["category"] if "category" in r else r["evidence"][0]["category"]) in r["question"]
        h_ok &= r["series"] if "series" in r else r["evidence"][0]["series"] in r["question"]
    checks["h_lookup_150_structure"] = bool(h_ok and len(h_lk) == 150 and len({r["question"] for r in h_lk}) == 150)
    checks["h_lookup_parents_exact_h_full"] = set(h_parents) == {r["parent_chart_id"] for r in h_full} and all(v == 1 for v in h_parents.values())
    checks["h_lookup_template_isolation"] = not ({r["template_family"] for r in h_lk} & {"lk_train_a", "lk_train_b", "lk_train_c"}) and not ({r["template_family"] for r in h_lk} & {r["template_family_id"] for r in h_full})
    checks["e10_train_no_hfull_parent_overlap"] = not ({x["parent_chart_id"] for x in idx_a} & {r["parent_chart_id"] for r in h_full})
    # dev annotation
    checks["dev300_300_unconfirmed"] = len(dev_ann) == 300 and all(x["human_confirmed"] is False and x["annotation_status"] == "rule_prelabel_unconfirmed" for x in dev_ann)
    checks["dev300_all_6_categories_present"] = set(x["task_type_prelabel"] for x in dev_ann) == {"lookup", "arithmetic", "comparison", "counting", "extremum", "other_or_uncertain"}
    # blind audit sample
    with open(REPORT / "lookup_blind_audit_100.csv") as f:
        blind = list(csv.DictReader(f))
    checks["blind_100_unreviewed"] = len(blind) == 100 and all(r["human_reviewed"] == "false" and not any(r[k] for k in ["human_visual_readable", "human_category_series_unique", "human_no_calculation", "human_value_precision_ok", "human_unit_ok", "human_question_unambiguous", "human_overall_accept", "human_notes", "human_reviewer"]) for r in blind)
    checks["blind_100_stratified_chart_types"] = dict(Counter(r["chart_type"] for r in blind)) == {"bar": 90, "line": 8, "pie": 2}
    checks["blind_100_lookup_ids_exist"] = all(r["lookup_sample_id"] in {x["sample_id"] for x in lookup} for r in blind)
    # token counts
    checks["token_counts_present_le4096"] = all(x.get("input_tokens") is not None and x["input_tokens"] <= 4096 and x.get("supervised_tokens") is not None for x in idx_a + idx_b)
    checks["plan_tokens_seen_only_B"] = sum(x.get("plan_tokens", 0) for x in idx_a) == 0 and sum(x.get("plan_tokens", 0) for x in idx_b) > 0
    checks["all_pass"] = all(checks.values())
    report = {
        "schema": "v6_e10_data_validation_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checks": checks,
        "all_pass": checks["all_pass"],
        "counts": {
            "n": len(rec_a), "task_types": dict(Counter(x["task_type"] for x in idx_a)),
            "calc_ops": dict(Counter(x["operation"] for x in calc)),
            "calc_chart": dict(Counter(x["chart_type"] for x in calc)),
            "lookup_chart": dict(Counter(x["chart_type"] for x in lookup)),
            "lookup_templates": dict(Counter(x["template_family"] for x in lookup)),
            "h_lookup": len(h_lk), "dev_annotations": dict(Counter(x["task_type_prelabel"] for x in dev_ann)),
            "blind": dict(Counter(r["chart_type"] for r in blind)),
        },
        "tokens": {
            "E10_A": {k: sum(x.get(k) or 0 for x in idx_a) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]},
            "E10_B": {k: sum(x.get(k) or 0 for x in idx_b) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]},
        },
        "paired_unit_audit": {
            "same_cell_matches": same_matches, "same_cell_unit_mismatches": unit_mismatches,
            "calc_operand_mixed_units": operand_mixed, "calc_answer_unit_issues": answer_bad,
            "approved_unit_patch_calc_ids": sorted(patch_by_calc),
        },
    }
    (REPORT / "e10_data_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
