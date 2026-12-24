#!/usr/bin/env python3
"""Final paired lookup/calculate Evidence unit consistency fix for 11 pairs.

Rules:
- set each operand Evidence unit from the same data point's lookup unit;
- ratio answer stays dimensionless (blank unit), operands keep original unit;
- difference of percentages -> pp; sum/average -> original unit;
- never append units mechanically to dimensionless answers;
- update E10-A and E10-B plus indexes; preserve order/counts; recompute tokens.
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
DATA = V6 / "data"; MAN = V6 / "manifests"; REP = V6 / "reports"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(V6 / "scripts")); sys.path.insert(0, str(ROOT / "v5"))
import build_e10_data as b  # noqa: E402
from chart_eval import get_tag, parse_evidence, parse_value, norm_unit, norm_text  # noqa: E402
from loss_compat import segment_from_labels_with_plan  # noqa: E402
from swift.model import get_model_processor  # noqa: E402
from swift.template import get_template  # noqa: E402

LOOKUPS = [
    "e10_lookup_0333", "e10_lookup_0797", "e10_lookup_0533", "e10_lookup_0384",
    "e10_lookup_0907", "e10_lookup_0644", "e10_lookup_0066", "e10_lookup_0299",
    "e10_lookup_0478", "e10_lookup_0577", "e10_lookup_0900",
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    paths = {"e10_a": DATA / "e10_a.jsonl", "e10_b": DATA / "e10_b.jsonl",
             "e10_a_index": MAN / "e10_a_index.jsonl", "e10_b_index": MAN / "e10_b_index.jsonl"}
    before_sha = {k: sha(p) for k, p in paths.items()}
    data_a = load_jsonl(paths["e10_a"]); data_b = load_jsonl(paths["e10_b"])
    idx_a = load_jsonl(paths["e10_a_index"]); idx_b = load_jsonl(paths["e10_b_index"])
    pos_by_id = {r["sample_id"]: i for i, r in enumerate(idx_a)}
    par = defaultdict(list)
    for i, r in enumerate(idx_a):
        if r["task_type"] in ("calculate", "lookup"): par[r["parent_chart_id"]].append(i)
    line_before = [(r["line_no"], r["pre_shuffle_line_no"]) for r in idx_a]
    sample_before = [r["sample_id"] for r in idx_a]
    natural_before = [(json.dumps(data_a[i], sort_keys=True), json.dumps(data_b[i], sort_keys=True))
                      for i, r in enumerate(idx_a) if r["task_type"] == "natural"]
    patch_rows = []; changed_positions = set(); manifest_pairs = []
    for lid in LOOKUPS:
        li = pos_by_id[lid]; lmeta = idx_a[li]; p = lmeta["parent_chart_id"]
        calc_js = [j for j in par[p] if idx_a[j]["task_type"] == "calculate"]
        assert len(calc_js) == 1
        ci = calc_js[0]; cmeta = idx_a[ci]
        lookup_ev = parse_evidence(get_tag(data_a[li]["messages"][1]["content"], "evidence"), allow_empty=False)[0]
        # Preserve the actual serialized Evidence unit spelling (e.g. '%' not normalized 'percent').
        lunit = lmeta["unit"]
        old_target = data_a[ci]["messages"][1]["content"]
        old_meta = json.loads(json.dumps(cmeta))
        expr = get_tag(old_target, "expression")
        old_answer = get_tag(old_target, "answer")
        old_items = parse_evidence(get_tag(old_target, "evidence"), allow_empty=False)
        assert len(old_items) == 2
        # New evidence: all same data-series operands inherit lookup unit; align period category where needed.
        new_items = []
        for e in old_items:
            cat = e["category"]; unit = e["unit"]
            # same parent point or same series/unit context in these 11 pairs
            if norm_text(cat).replace("-", " ") == norm_text(lookup_ev["category"]).replace("-", " ") and norm_text(e["series"]) == norm_text(lookup_ev["series"]):
                cat = lookup_ev["category"]
            if lid == "e10_lookup_0900":
                cat = "2014-2015"
            new_items.append({"id": e["var"], "category": cat, "series": e["series"], "value": e["value"], "unit": lunit})
        # Keep IDs and order; serialize exactly.
        ev_text = b.serialize_evidence(new_items)
        # Answer unit rules
        op = cmeta["operation"]
        old_val = parse_value(old_answer)
        assert old_val is not None
        if op == "ratio":
            ans_unit = ""; new_answer = b.fmt_answer(old_val["value"], "")
        elif op == "difference" and norm_unit(lunit) == "percent":
            ans_unit = "pp"; new_answer = b.fmt_answer(old_val["value"], "pp")
        else:
            ans_unit = lunit; new_answer = b.fmt_answer(old_val["value"], lunit)
        new_target = f"<evidence>{ev_text}</evidence><expression>{expr}</expression><answer>{new_answer}</answer>"
        new_q = cmeta["question"]
        if lid == "e10_lookup_0900":
            new_q = cmeta["question"].replace("2014 2015", "2014-2015")
        # Apply to A/B
        data_a[ci]["messages"][1]["content"] = new_target
        data_b[ci]["messages"][1]["content"] = "<plan>calculate</plan>" + new_target
        if new_q != cmeta["question"]:
            data_a[ci]["messages"][0]["content"] = b.native_user(new_q)
            data_b[ci]["messages"][0]["content"] = b.native_user(new_q)
        for idx in (idx_a, idx_b):
            idx[ci]["answer"] = new_answer; idx[ci]["unit"] = ans_unit; idx[ci]["question"] = new_q
        changed_positions.add(ci)
        patch_rows.append({
            "lookup_sample_id": lid, "calc_sample_id": cmeta["sample_id"], "parent_chart_id": p,
            "operation": op, "lookup_evidence_unit": lunit,
            "calc_evidence_unit_before": [e["unit"] for e in old_items],
            "calc_evidence_unit_after": [e["unit"] for e in new_items],
            "old_target": old_target, "new_target": new_target,
            "old_question": old_meta["question"], "new_question": new_q,
            "old_answer": old_answer, "new_answer": new_answer,
            "old_answer_unit": old_meta["unit"], "new_answer_unit": ans_unit,
            "rule": ("ratio answer dimensionless; operands retain original unit" if op == "ratio" else
                     "percent difference -> pp; operands retain %" if op == "difference" and norm_unit(lunit) == "percent" else
                     f"{op} preserves original unit {ans_unit}"),
        })
        manifest_pairs.append({"lookup_sample_id": lid, "calc_sample_id": cmeta["sample_id"], "before_target": old_target, "after_target": new_target})
    # Recompute exact Swift token counts for changed calc rows
    model, processor = get_model_processor(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), load_model=False)
    template = get_template(processor, max_length=4096); template.set_mode("train")
    tokenizer = processor.tokenizer
    for pos in sorted(changed_positions):
        enc_a = template.encode(data_a[pos]); lab_a = torch.tensor([enc_a["labels"]])
        seg_a = segment_from_labels_with_plan(lab_a, tokenizer)[0]
        sup_a = int((lab_a != -100).sum().item()); vals = lab_a[0][lab_a[0] != -100]; sv = seg_a[lab_a[0] != -100]
        ma = idx_a[pos]; ma.update({"input_tokens": len(enc_a["input_ids"]), "supervised_tokens": sup_a,
                                    "evidence_tokens": int((sv == 0).sum().item()), "expression_tokens": int((sv == 1).sum().item()),
                                    "answer_tokens": int((sv == 2).sum().item()), "plan_tokens": 0, "token_source": "encoded_e10"})
        enc_b = template.encode(data_b[pos]); lab_b = torch.tensor([enc_b["labels"]])
        sup_b = int((lab_b != -100).sum().item()); mb = idx_b[pos]
        plan_tokens = int(sup_b - sup_a)
        mb.update({"input_tokens": len(enc_b["input_ids"]), "supervised_tokens": sup_b,
                   "evidence_tokens": ma["evidence_tokens"], "expression_tokens": ma["expression_tokens"],
                   "answer_tokens": ma["answer_tokens"], "plan_tokens": plan_tokens, "token_source": "encoded_e10_with_plan"})
        assert mb["input_tokens"] == ma["input_tokens"] + plan_tokens
    # invariants
    assert [(r["line_no"], r["pre_shuffle_line_no"]) for r in idx_a] == line_before
    assert [r["sample_id"] for r in idx_a] == sample_before and [r["sample_id"] for r in idx_b] == sample_before
    assert [(json.dumps(data_a[i], sort_keys=True), json.dumps(data_b[i], sort_keys=True)) for i, r in enumerate(idx_a) if r["task_type"] == "natural"] == natural_before
    for i, (ia, ib) in enumerate(zip(idx_a, idx_b)):
        assert data_a[i]["images"] == data_b[i]["images"] and data_a[i]["messages"][0] == data_b[i]["messages"][0]
        assert ia["question"] == ib["question"] and ia["answer"] == ib["answer"] and ia["unit"] == ib["unit"]
        ta = data_a[i]["messages"][1]["content"]; tb = data_b[i]["messages"][1]["content"]
        if ia["task_type"] == "calculate": assert tb == "<plan>calculate</plan>" + ta
        elif ia["task_type"] == "lookup": assert tb == "<plan>lookup</plan>" + ta
        else: assert ta == tb
    # final paired unit consistency over all 974 pairs
    same_pairs = 0; mismatches = []
    for p, js in par.items():
        lk = [j for j in js if idx_a[j]["task_type"] == "lookup"][0]
        ca = [j for j in js if idx_a[j]["task_type"] == "calculate"][0]
        le = parse_evidence(get_tag(data_a[lk]["messages"][1]["content"], "evidence"), allow_empty=False)[0]
        ce = parse_evidence(get_tag(data_a[ca]["messages"][1]["content"], "evidence"), allow_empty=False)
        for e in ce:
            if norm_text(e["category"]).replace("-", " ") == norm_text(le["category"]).replace("-", " ") and norm_text(e["series"]) == norm_text(le["series"]):
                same_pairs += 1
                if e["unit"] != le["unit"]: mismatches.append((idx_a[lk]["sample_id"], idx_a[ca]["sample_id"], e["unit"], le["unit"]))
        assert len({e["unit"] for e in ce}) == 1, (idx_a[ca]["sample_id"], ce)
        # answer unit rules check
        op = idx_a[ca]["operation"]; au = norm_unit(idx_a[ca]["unit"]); unit = ce[0]["unit"]
        if op == "ratio": assert au == ""
        elif op == "difference" and norm_unit(unit) == "percent": assert au == "pp"
        else: assert au == unit
    assert not mismatches, mismatches
    # write
    write_jsonl(paths["e10_a"], data_a); write_jsonl(paths["e10_b"], data_b)
    write_jsonl(paths["e10_a_index"], idx_a); write_jsonl(paths["e10_b_index"], idx_b)
    after_sha = {k: sha(p) for k, p in paths.items()}
    # e10_sha256.txt
    lines = []
    for key, rel in [("e10_a", "v6/data/e10_a.jsonl"), ("e10_b", "v6/data/e10_b.jsonl"),
                     ("e10_a_index", "v6/manifests/e10_a_index.jsonl"), ("e10_b_index", "v6/manifests/e10_b_index.jsonl"),
                     ("h_lookup", "v6/manifests/h_lookup.jsonl"),
                     ("lookup_blind_audit_html", "v6/reports/lookup_blind_audit_100.html"),
                     ("lookup_blind_audit_csv", "v6/reports/lookup_blind_audit_100.csv")]:
        lines.append(f"{sha(ROOT / rel)}  {rel}")
    lines.append(f"{sha(MAN / 'e10_shuffle_permutation.json')}  v6/manifests/e10_shuffle_permutation.json")
    (MAN / "e10_sha256.txt").write_text("\n".join(lines) + "\n")
    # outputs
    with open(REP / "e10_unit_pair_patch_diff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patch_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(patch_rows)
    write_jsonl(REP / "e10_unit_pair_patch_diff.jsonl", patch_rows)
    manifest = {"schema": "v6_e10_unit_pair_patch_v1", "generated_at": datetime.now().isoformat(timespec="seconds"),
                "lookups": LOOKUPS, "pairs": manifest_pairs, "before_sha256": before_sha, "after_sha256": after_sha,
                "paired_same_cell_checks": same_pairs, "paired_same_cell_mismatches": mismatches}
    (MAN / "e10_unit_pair_patch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (REP / "e10_unit_pair_patch_summary.json").write_text(json.dumps({
        "schema": "v6_e10_unit_pair_patch_summary_v1", "generated_at": manifest["generated_at"],
        "n_pairs": len(patch_rows), "changed_rows": len(changed_positions),
        "same_cell_checks_all": same_pairs, "same_cell_mismatches": mismatches,
        "before_sha256": before_sha, "after_sha256": after_sha,
        "token_totals": {arm: {k: sum(int(r.get(k) or 0) for r in idx) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]} for arm, idx in [("E10_A", idx_a), ("E10_B", idx_b)]},
        "rows": patch_rows,
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"pairs": len(patch_rows), "changed_rows": len(changed_positions), "same_cell_checks": same_pairs,
                      "before_sha": before_sha, "after_sha": after_sha,
                      "tokens": {"E10_A": {k: sum(int(r.get(k) or 0) for r in idx_a) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]},
                                 "E10_B": {k: sum(int(r.get(k) or 0) for r in idx_b) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]}}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
