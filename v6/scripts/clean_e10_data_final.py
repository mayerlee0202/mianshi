#!/usr/bin/env python3
"""Final pre-training E10 data cleaning.

Reads AI review files, fixes 4 rejected parent pairs and 7 standardized lookup
unit omissions, preserves seed42 row positions/order, recomputes exact Swift
token counts for changed rows, and writes before/after diffs. Does not touch
blind-audit or dev300 review files.
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
DATA = V6 / "data"
MAN = V6 / "manifests"
REP = V6 / "reports"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(V6 / "scripts"))
sys.path.insert(0, str(ROOT / "v5"))
import build_e10_data as b  # noqa: E402
from chart_eval import get_tag, parse_evidence, parse_value, norm_unit, norm_text  # noqa: E402
from loss_compat import segment_from_labels_with_plan  # noqa: E402
from swift.model import get_model_processor  # noqa: E402
from swift.template import get_template  # noqa: E402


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


def old_item(data_a, pos):
    raw = data_a[pos]["messages"][1]["content"]
    items = parse_evidence(get_tag(raw, "evidence"), allow_empty=False)
    assert len(items) == 1
    return items[0], raw


def infer_template(old_question, item):
    matches = []
    for fam, tid, tmpl in b.LOOKUP_TEMPLATES:
        try:
            if tmpl.format(category=item["category"], series=item["series"]) == old_question:
                matches.append((fam, tid, tmpl))
        except Exception:
            pass
    assert len(matches) == 1, (old_question, item, matches)
    return matches[0]


def build_lookup_target(question, item):
    ev = [{"id": "a", "category": item["category"], "series": item["series"], "value": float(item["value"]), "unit": str(item.get("unit", ""))}]
    answer = b.fmt_answer(float(item["value"]), str(item.get("unit", "")))
    target = f"<evidence>{b.serialize_evidence(ev)}</evidence><expression></expression><answer>{answer}</answer>"
    return question, answer, ev, target


def main():
    REP.mkdir(parents=True, exist_ok=True)
    paths = {
        "e10_a": DATA / "e10_a.jsonl", "e10_b": DATA / "e10_b.jsonl",
        "e10_a_index": MAN / "e10_a_index.jsonl", "e10_b_index": MAN / "e10_b_index.jsonl",
    }
    before_sha = {k: sha(p) for k, p in paths.items()}
    data_a = load_jsonl(paths["e10_a"]); data_b = load_jsonl(paths["e10_b"])
    idx_a = load_jsonl(paths["e10_a_index"]); idx_b = load_jsonl(paths["e10_b_index"])
    assert len(data_a) == len(data_b) == len(idx_a) == len(idx_b) == 3448
    line_a_before = [(x["line_no"], x["pre_shuffle_line_no"]) for x in idx_a]
    line_b_before = [(x["line_no"], x["pre_shuffle_line_no"]) for x in idx_b]
    task_seq_before = [x["task_type"] for x in idx_a]
    natural_before = [(json.dumps(data_a[i], sort_keys=True), json.dumps(data_b[i], sort_keys=True))
                      for i, x in enumerate(idx_a) if x["task_type"] == "natural"]
    natural_ids_before = [x["sample_id"] for x in idx_a if x["task_type"] == "natural"]
    src = {r["id"]: r for r in load_jsonl(ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl")}
    mix = load_jsonl(ROOT / "v5/manifests/mix.jsonl")
    midx = load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    e9_target = {i["id"]: r["messages"][1]["content"] for i, r in zip(midx, mix) if i["source_group"] == "S"}
    e9_by_id = {i["id"]: (i, r) for i, r in zip(midx, mix) if i["source_group"] == "S"}

    changes = []
    changed_positions = set()
    pos_by_sample = {x["sample_id"]: i for i, x in enumerate(idx_a)}
    pos_by_calc_id = {x["sample_id"]: i for i, x in enumerate(idx_a) if x["task_type"] == "calculate"}
    pos_by_lookup_id = {x["sample_id"]: i for i, x in enumerate(idx_a) if x["task_type"] == "lookup"}

    def record_change(kind, old_id, new_id, pos, reason, details):
        changes.append({
            "change_type": kind, "old_sample_id": old_id, "new_sample_id": new_id,
            "line_no": idx_a[pos]["line_no"], "pre_shuffle_line_no": idx_a[pos]["pre_shuffle_line_no"],
            "task_type": idx_a[pos]["task_type"], "old_parent": idx_a_before_snapshot[pos]["parent_chart_id"],
            "new_parent": idx_b[pos]["parent_chart_id"], "reason": reason,
            "details": json.dumps(details, ensure_ascii=False),
        })

    idx_a_before_snapshot = json.loads(json.dumps(idx_a))
    idx_b_before_snapshot = json.loads(json.dumps(idx_b))
    data_a_before = json.loads(json.dumps(data_a))
    data_b_before = json.loads(json.dumps(data_b))

    # --- Section 1: four rejected parent-pair replacements + two operation rebalances ---
    # LA004 (diff/bar) -> v4_clean2_0007 (diff/bar), lookup cell 2010 2002 million
    # LA017 (avg/line) -> v4_clean2_0008 (avg/line), lookup cell 2001 37.2 hours-in-series
    # LA030 (sum/bar) -> v4_clean_0008 (diff/bar), lookup cell 2016 167.55 million
    # LA072 (sum/bar) -> v4_clean2_0003 (diff/bar), lookup cell 2010 197.3 billion
    # Rebalance two selected diff/bar parents to their existing E9 sum rows:
    #   57485eff... v3_syn_0341 -> v3_syn_0342 (same parent)
    #   0ff38fb5... v3_syn_0265 -> v3_syn_0266 (same parent)
    calc_replacements = {
        "v3_syn_0283": {"new_calc": "v4_clean2_0007", "issue": "LA004: chart has no bar-end numeric labels; entire parent replaced", "lookup_id": "e10_lookup_0037", "new_item": {"category": "2010", "series": "Budget in million Mexican pesos", "value": 2002.0, "unit": "million"}},
        "v3_syn_0062": {"new_calc": "v4_clean2_0008", "issue": "LA017: table 0% conflicts with chart 21%; entire parent replaced", "lookup_id": "e10_lookup_0227", "new_item": {"category": "2001", "series": "Average usual weekly hours", "value": 37.2, "unit": ""}},
        "v3_syn_0204": {"new_calc": "v4_clean_0008", "issue": "LA030: chart 49.9k/66.2k conflicts with table 49.9/66.2 (k multiplier lost for both cells); entire parent replaced", "lookup_id": "e10_lookup_0345", "new_item": {"category": "2016", "series": "Spending in million U.S. dollars", "value": 167.55, "unit": "million"}},
        "v3_syn_0192": {"new_calc": "v4_clean2_0003", "issue": "LA072: stacked segment has no readable labels; entire parent replaced", "lookup_id": "e10_lookup_0712", "new_item": {"category": "2010", "series": "GDP contribution in billion U.S. dollars", "value": 197.3, "unit": "billion"}},
        "v3_syn_1588": {"new_calc": "v3_syn_0071", "issue": "full-audit: chart labels 14k/506k/584k vs table 14/506/584 (k multiplier lost for all cells); entire parent pair replaced", "lookup_id": "e10_lookup_0922", "new_item": {"category": "Finland", "series": "Foreign-born employment", "value": 63.5, "unit": "%"}},
        "v3_syn_1094": {"new_calc": "v4_clean2_0001", "issue": "full-audit: chart labels 13 million tonnes vs table 13 (million scale lost for all cells); entire parent pair replaced", "lookup_id": "e10_lookup_0233", "new_item": {"category": "Q4 '20", "series": "Pessimistic scenario", "value": 8.0, "unit": "%"}},
        "v3_syn_1357": {"new_calc": "v4_clean_0002", "issue": "full-audit: table DK column 0 conflicts with chart 1 (Jul/Sep 2015); lookup and paired average affected; entire parent pair replaced", "lookup_id": "e10_lookup_0502", "new_item": {"category": "2008", "series": "Inhabitants per square kilometer", "value": 57.01, "unit": ""}},
        "v3_syn_0348": {"new_calc": "v4_clean2_0006", "issue": "full-audit: table Favorable column zeros/nan conflict with chart values (Israel 7); lookup and paired average affected; entire parent pair replaced", "lookup_id": "e10_lookup_0183", "new_item": {"category": "2010", "series": "Spending in million U.S. dollars", "value": 1.61, "unit": "million"}},
    }
    calc_switches = {
        "v3_syn_0341": {"new_calc": "v3_syn_0342", "issue": "operation rebalance: same parent diff->sum to preserve exact sum/difference counts after parent replacements"},
        "v3_syn_0265": {"new_calc": "v3_syn_0266", "issue": "operation rebalance: same parent diff->sum to preserve exact sum/difference counts after parent replacements"},
        "v3_syn_0031": {"new_calc": "v3_syn_0032", "issue": "operation rebalance for full-audit 506k parent replacement: same parent diff->sum"},
    }
    all_calc_updates = {**calc_replacements, **calc_switches}
    for old_calc, spec in all_calc_updates.items():
        pos = pos_by_calc_id[old_calc]
        new_calc = spec["new_calc"]
        assert new_calc in src, new_calc
        s = src[new_calc]
        target = b.s_target(new_calc, src)
        if new_calc in e9_target:
            assert target == e9_target[new_calc], (new_calc, target, e9_target[new_calc])
        img_path = str(ROOT / "data" / s["image"])
        data_a[pos]["images"] = [img_path]
        data_a[pos]["messages"][0] = {"role": "user", "content": b.native_user(s["question"])}
        data_a[pos]["messages"][1] = {"role": "assistant", "content": target}
        data_b[pos]["images"] = [img_path]
        data_b[pos]["messages"][0] = {"role": "user", "content": b.native_user(s["question"])}
        data_b[pos]["messages"][1] = {"role": "assistant", "content": "<plan>calculate</plan>" + target}
        for idx in (idx_a, idx_b):
            m = idx[pos]
            m["sample_id"] = new_calc
            m["parent_chart_id"] = s["parent_chart_id"]
            m["operation"] = s["operation"]
            m["chart_type"] = s["chart_type"]
            m["template_family"] = s.get("template_family_id", "")
            m["image"] = s["image"]
            m["table_path"] = s.get("table_path", "")
            m["table_sha256"] = s.get("table_sha256", "")
            m["question"] = s["question"]
            m["answer"] = s["answer"]
            m["source"] = s.get("source", "synthetic")
            m["unit"] = s.get("unit", "")
        changed_positions.add(pos)
        record_change("replace_parent_pair" if old_calc in calc_replacements else "operation_rebalance", old_calc, new_calc, pos, spec["issue"], {
            "old_parent": idx_a_before_snapshot[pos]["parent_chart_id"], "new_parent": s["parent_chart_id"],
            "old_operation": idx_a_before_snapshot[pos]["operation"], "new_operation": s["operation"],
            "old_question": idx_a_before_snapshot[pos]["question"], "new_question": s["question"],
            "old_answer": idx_a_before_snapshot[pos]["answer"], "new_answer": s["answer"],
            "old_unit": idx_a_before_snapshot[pos]["unit"], "new_unit": s.get("unit", ""),
        })
        # Rebuild paired lookup for replaced parents (keep lookup sample_id, template family/id, position)
        if old_calc in calc_replacements:
            lid = spec["lookup_id"]; lpos = pos_by_lookup_id[lid]
            old_it, old_raw = old_item(data_a_before, lpos)
            fam, tid, tmpl = infer_template(idx_a_before_snapshot[lpos]["question"], old_it)
            assert fam == idx_a_before_snapshot[lpos]["template_family"], (fam, idx_a_before_snapshot[lpos])
            item = spec["new_item"]
            question, answer, ev, target_lk = build_lookup_target(tmpl.format(category=item["category"], series=item["series"]), item)
            assert len(question) > 0
            data_a[lpos]["images"] = [str(ROOT / "data" / s["image"])]
            data_a[lpos]["messages"][0] = {"role": "user", "content": b.native_user(question)}
            data_a[lpos]["messages"][1] = {"role": "assistant", "content": target_lk}
            data_b[lpos]["images"] = [str(ROOT / "data" / s["image"])]
            data_b[lpos]["messages"][0] = {"role": "user", "content": b.native_user(question)}
            data_b[lpos]["messages"][1] = {"role": "assistant", "content": "<plan>lookup</plan>" + target_lk}
            for idx in (idx_a, idx_b):
                m = idx[lpos]
                m["parent_chart_id"] = s["parent_chart_id"]
                m["chart_type"] = s["chart_type"]
                m["template_family"] = fam
                m["image"] = s["image"]
                m["table_path"] = s.get("table_path", "")
                m["table_sha256"] = s.get("table_sha256", "")
                m["question"] = question
                m["answer"] = answer
                m["source"] = "synthetic_lookup"
                m["unit"] = item["unit"]
            changed_positions.add(lpos)
            record_change("replace_lookup_cell", lid, lid, lpos, spec["issue"], {
                "template_id": tid, "old_question": idx_a_before_snapshot[lpos]["question"], "new_question": question,
                "old_answer": idx_a_before_snapshot[lpos]["answer"], "new_answer": answer,
                "old_unit": idx_a_before_snapshot[lpos]["unit"], "new_unit": item["unit"],
                "old_parent": idx_a_before_snapshot[lpos]["parent_chart_id"], "new_parent": s["parent_chart_id"],
                "new_cell": item,
            })

    # --- Section 2: unit review decisions (all 9 documented; 7 standardized fixes applied) ---
    unit_decisions = [
        {"audit_id": "LA009", "lookup_sample_id": "e10_lookup_0100", "category": "合法的单位省略", "action": "keep_unchanged", "unit_added": False,
         "basis": "Chart labels directly show 3.76 kg and subtitle says kilograms per animal; series is 'Eggs per bird, 1991'. Existing standardized unit vocabulary encodes %/pp/scale words/dollars only; kg is a non-standard physical ratio unit. Per 'do not mechanically add units', keep unitless; numeric label/table value 3.76 agrees."},
        {"audit_id": "LA025", "lookup_sample_id": "e10_lookup_0299", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "million",
         "basis": "Chart y-axis explicitly says Revenue in million GBP and labels 7.2; series 'Other'/table has no unit. 'million' is a supported scale unit; add unit million, value unchanged (7.2 million)."},
        {"audit_id": "LA028", "lookup_sample_id": "e10_lookup_0333", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "billion",
         "basis": "Chart axis explicitly says Content spend in billion U.S. dollars and labels 1; series '2013'/table lacks unit. Add supported scale unit billion, value unchanged (1 billion)."},
        {"audit_id": "LA033", "lookup_sample_id": "e10_lookup_0384", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "%",
         "basis": "Chart title explicitly says '% following each story very closely'; series 'Values' and table omit %. % is a supported unit; add %, value unchanged (16%)."},
        {"audit_id": "LA043", "lookup_sample_id": "e10_lookup_0441", "category": "合法的单位省略", "action": "keep_unchanged", "unit_added": False,
         "basis": "Chart labels directly show 0.18 hectares and subtitle defines hectares per person; series 'Arable land use per person, 1975'. hectares is a non-standard physical ratio unit not in canonical unit vocabulary; keep unitless rather than mechanically adding."},
        {"audit_id": "LA047", "lookup_sample_id": "e10_lookup_0478", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "%",
         "basis": "Pie slice labels directly show President Obama 40%; table 'Value'=40.0 lacks %. % is supported; add %, value unchanged (40%)."},
        {"audit_id": "LA058", "lookup_sample_id": "e10_lookup_0577", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "million",
         "basis": "Chart y-axis says Sales in millions and labels 18.5; series/table lacks unit. Add supported scale unit million, value unchanged (18.5 million)."},
        {"audit_id": "LA066", "lookup_sample_id": "e10_lookup_0644", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "billion",
         "basis": "Chart y-axis says Profit in billion U.S. dollars and labels 1.75; series/table lacks unit. Add supported scale unit billion, value unchanged (1.75 billion)."},
        {"audit_id": "LA095", "lookup_sample_id": "e10_lookup_0900", "category": "明确单位缺失", "action": "fix_unit_and_period", "unit_added": "%",
         "basis": "Chart subtitle says '% of U.S. teens...' and labels 20; table 'Less often'=20.0 lacks %. Add supported %, value unchanged (20%). Also normalize table period '2014 2015' to chart label '2014-2015' in question/evidence; paired calc remains frozen E9 target."},
        {"audit_id": "FULL-UNIT-01", "lookup_sample_id": "e10_lookup_0797", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "%",
         "basis": "Full 974 look-up audit: chart data label directly reads 68.69% and axis ticks are %; table header lacks %. Add supported %, value unchanged (68.69%)."},
        {"audit_id": "FULL-UNIT-02", "lookup_sample_id": "e10_lookup_0533", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "%",
         "basis": "Full 974 look-up audit: chart data label directly reads 4.85% and axis ticks are %; table header lacks %. Add supported %, value unchanged (4.85%)."},
        {"audit_id": "FULL-UNIT-03", "lookup_sample_id": "e10_lookup_0907", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "%",
         "basis": "Full 974 look-up audit: chart data label directly reads 14.22% and axis ticks are %; table header lacks %. Add supported %, value unchanged (14.22%)."},
        {"audit_id": "FULL-UNIT-04", "lookup_sample_id": "e10_lookup_0066", "category": "明确单位缺失", "action": "fix_unit", "unit_added": "%",
         "basis": "Full 974 look-up audit: chart data label directly reads 1.26% and axis ticks are %; table header lacks %. Add supported %, value unchanged (1.26%)."},
    ]
    unit_fix_ids = {d["lookup_sample_id"]: d for d in unit_decisions if d["action"].startswith("fix_unit")}
    for lid, d in unit_fix_ids.items():
        pos = pos_by_lookup_id[lid]
        raw = data_a_before[pos]["messages"][1]["content"]
        old_it = parse_evidence(get_tag(raw, "evidence"), allow_empty=False)[0]
        item = dict(old_it)
        item["unit"] = d["unit_added"]
        if lid == "e10_lookup_0900":
            item["category"] = "2014-2015"
        old_q = idx_a_before_snapshot[pos]["question"]
        fam, tid, tmpl = infer_template(old_q, old_it)
        question = tmpl.format(category=item["category"], series=item["series"])
        answer = b.fmt_answer(float(item["value"]), item["unit"])
        ev = [{"id": "a", "category": item["category"], "series": item["series"], "value": float(item["value"]), "unit": item["unit"]}]
        target = f"<evidence>{b.serialize_evidence(ev)}</evidence><expression></expression><answer>{answer}</answer>"
        data_a[pos]["messages"][0] = {"role": "user", "content": b.native_user(question)}
        data_a[pos]["messages"][1] = {"role": "assistant", "content": target}
        data_b[pos]["messages"][0] = {"role": "user", "content": b.native_user(question)}
        data_b[pos]["messages"][1] = {"role": "assistant", "content": "<plan>lookup</plan>" + target}
        for idx in (idx_a, idx_b):
            m = idx[pos]
            m["question"] = question
            m["answer"] = answer
            m["unit"] = d["unit_added"]
        changed_positions.add(pos)
        record_change("unit_fix", lid, lid, pos, f"{d['audit_id']} {d['category']}: {d['basis']}", {
            "template_id": tid, "old_question": old_q, "new_question": question,
            "old_answer": idx_a_before_snapshot[pos]["answer"], "new_answer": answer,
            "old_unit": idx_a_before_snapshot[pos]["unit"], "new_unit": d["unit_added"],
            "old_evidence": get_tag(raw, "evidence"), "new_evidence": b.serialize_evidence(ev),
            "old_category": old_it["category"], "new_category": item["category"],
        })

    # --- Recompute exact Swift tokens for changed rows only ---
    model, processor = get_model_processor(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), load_model=False)
    template = get_template(processor, max_length=4096); template.set_mode("train")
    tokenizer = processor.tokenizer
    for pos in sorted(changed_positions):
        enc_a = template.encode(data_a[pos]); labels_a = torch.tensor([enc_a["labels"]])
        seg_a = segment_from_labels_with_plan(labels_a, tokenizer)[0]
        sup_a = int((labels_a != -100).sum().item())
        vals_a = labels_a[0][labels_a[0] != -100]; sv_a = seg_a[labels_a[0] != -100]
        ma = idx_a[pos]
        ma.update({"input_tokens": len(enc_a["input_ids"]), "supervised_tokens": sup_a,
                   "evidence_tokens": int((sv_a == 0).sum().item()), "expression_tokens": int((sv_a == 1).sum().item()),
                   "answer_tokens": int((sv_a == 2).sum().item()), "plan_tokens": 0, "token_source": "encoded_e10"})
        enc_b = template.encode(data_b[pos]); labels_b = torch.tensor([enc_b["labels"]])
        sup_b = int((labels_b != -100).sum().item())
        mb = idx_b[pos]
        plan_tokens = int(sup_b - sup_a)
        mb.update({"input_tokens": len(enc_b["input_ids"]), "supervised_tokens": sup_b,
                   "evidence_tokens": ma["evidence_tokens"], "expression_tokens": ma["expression_tokens"],
                   "answer_tokens": ma["answer_tokens"], "plan_tokens": plan_tokens, "token_source": "encoded_e10_with_plan"})
        assert mb["input_tokens"] == ma["input_tokens"] + plan_tokens, (pos, ma, mb)

    # --- Structural invariants / preservation controls ---
    assert [(x["line_no"], x["pre_shuffle_line_no"]) for x in idx_a] == line_a_before
    assert [(x["line_no"], x["pre_shuffle_line_no"]) for x in idx_b] == line_b_before
    assert [x["task_type"] for x in idx_a] == task_seq_before
    assert [x["sample_id"] for x in idx_b] == [x["sample_id"] for x in idx_a]
    assert [(json.dumps(data_a[i], sort_keys=True), json.dumps(data_b[i], sort_keys=True)) for i, x in enumerate(idx_a) if x["task_type"] == "natural"] == natural_before
    assert [x["sample_id"] for x in idx_a if x["task_type"] == "natural"] == natural_ids_before
    # A/B shared/sample/order/question invariants
    for i, (ia, ib) in enumerate(zip(idx_a, idx_b)):
        assert ia["sample_id"] == ib["sample_id"] and ia["task_type"] == ib["task_type"]
        assert data_a[i]["images"] == data_b[i]["images"] and data_a[i]["messages"][0] == data_b[i]["messages"][0]
        for k in ["sample_id", "parent_chart_id", "task_type", "source_group", "has_process", "operation", "chart_type", "template_family", "image", "table_path", "table_sha256", "question", "answer", "unit"]:
            assert ia[k] == ib[k], (i, k, ia, ib)
        ta = data_a[i]["messages"][1]["content"]; tb = data_b[i]["messages"][1]["content"]
        if ia["has_process"]:
            plan = "<plan>lookup</plan>" if ia["task_type"] == "lookup" else "<plan>calculate</plan>"
            assert tb == plan + ta
        else:
            assert ta == tb
    # Parent pairing, uniqueness, counts, template counts
    calc = [x for x in idx_a if x["task_type"] == "calculate"]
    lookup = [x for x in idx_a if x["task_type"] == "lookup"]
    assert len(calc) == len(lookup) == 974 and len({x["parent_chart_id"] for x in calc}) == 974
    assert sorted(x["parent_chart_id"] for x in calc) == sorted(x["parent_chart_id"] for x in lookup)
    assert Counter(x["operation"] for x in calc) == {"sum": 243, "difference": 293, "average": 244, "ratio": 194}
    assert Counter(x["chart_type"] for x in calc) == {"bar": 882, "line": 77, "pie": 15}
    assert Counter(x["chart_type"] for x in lookup) == {"bar": 882, "line": 77, "pie": 15}
    assert Counter(x["template_family"] for x in lookup) == {"lk_train_a": 325, "lk_train_b": 325, "lk_train_c": 324}
    assert len({x["question"] for x in lookup}) == 974
    assert all(x["operation"] != "" for x in lookup) is False  # lookup operation intentionally empty
    assert all(x["operation"] == "" for x in lookup)
    # Lookup structure and cell validation
    for j, m in enumerate(idx_a):
        if m["task_type"] != "lookup": continue
        ta = data_a[j]["messages"][1]["content"]
        ev_text = get_tag(ta, "evidence"); expr = get_tag(ta, "expression"); ans = get_tag(ta, "answer")
        assert expr == ""
        ev = parse_evidence(ev_text, allow_empty=False); assert len(ev) == 1
        it = ev[0]
        assert it["category"] in m["question"] and it["series"] in m["question"]
        pv = parse_value(ans); assert pv is not None and abs(float(pv["value"]) - float(it["value"])) <= 1e-9 * max(1.0, abs(float(it["value"])))
        assert norm_unit(m["unit"]) == it["unit"]
        # Table cell existence/value check (allow LA095 normalized 2014-2015 -> table 2014 2015)
        tp = ROOT / "data" / m["table_path"]
        import pandas as pd
        df = pd.read_csv(tp, dtype=str, keep_default_na=False)
        rc, cc = df.columns[0], None
        for c in df.columns[1:]:
            if c == it["series"]: cc = c; break
        assert cc is not None, (m["sample_id"], it["series"], m["table_path"])
        cats = [str(v).strip() for v in df[rc].tolist()]
        row = None
        def nc(x):
            return norm_text(b._v3.clean_label(x)).replace("-", " ")
        target_cat = nc(it["category"])
        for i, cat in enumerate(cats):
            norm_cat = nc(cat)
            if norm_cat == target_cat or norm_cat.replace("-", " ") == target_cat:
                row = df.iloc[i][cc]; break
        assert row is not None, (m["sample_id"], it["category"], cats)
        rawv = str(row).strip()
        num, _ = b._v3.parse_num(rawv)
        assert num is not None and abs(float(num) - float(it["value"])) <= 1e-9 * max(1.0, abs(float(it["value"]))), (m["sample_id"], rawv, it)

    # --- Write cleaned files ---
    write_jsonl(paths["e10_a"], data_a); write_jsonl(paths["e10_b"], data_b)
    write_jsonl(paths["e10_a_index"], idx_a); write_jsonl(paths["e10_b_index"], idx_b)
    after_sha = {k: sha(p) for k, p in paths.items()}
    # update manifest sha file
    lines = []
    for key, rel in [("e10_a", "v6/data/e10_a.jsonl"), ("e10_b", "v6/data/e10_b.jsonl"),
                     ("e10_a_index", "v6/manifests/e10_a_index.jsonl"), ("e10_b_index", "v6/manifests/e10_b_index.jsonl"),
                     ("h_lookup", "v6/manifests/h_lookup.jsonl"),
                     ("lookup_blind_audit_html", "v6/reports/lookup_blind_audit_100.html"),
                     ("lookup_blind_audit_csv", "v6/reports/lookup_blind_audit_100.csv")]:
        lines.append(f"{sha(ROOT / rel)}  {rel}")
    lines.append(f"{sha(MAN / 'e10_shuffle_permutation.json')}  v6/manifests/e10_shuffle_permutation.json")
    (MAN / "e10_sha256.txt").write_text("\n".join(lines) + "\n")

    # Output changed diff and audit decisions
    write_csv(REP / "e10_training_cleaning_diff.csv", changes)
    write_jsonl(REP / "e10_training_cleaning_diff.jsonl", changes)
    unit_rows = []
    for d in unit_decisions:
        m = idx_a[pos_by_sample[d["lookup_sample_id"]]]
        unit_rows.append({
            "source": "full_974_audit" if str(d["audit_id"]).startswith("FULL-") else "ai_review_9",
            "audit_id": d["audit_id"], "lookup_sample_id": d["lookup_sample_id"],
            "parent_chart_id": m["parent_chart_id"], "image": m["image"],
            "question_before": idx_a_before_snapshot[pos_by_sample[d["lookup_sample_id"]]]["question"],
            "question_after": m["question"], "answer_before": idx_a_before_snapshot[pos_by_sample[d["lookup_sample_id"]]]["answer"],
            "answer_after": m["answer"], "unit_before": idx_a_before_snapshot[pos_by_sample[d["lookup_sample_id"]]]["unit"],
            "unit_after": m["unit"], "category": d["category"], "action": d["action"], "unit_added": d["unit_added"], "basis": d["basis"],
        })
    write_csv(REP / "e10_unit_audit.csv", unit_rows)
    (REP / "e10_unit_audit.json").write_text(json.dumps({"schema": "v6_e10_unit_audit_v1", "decisions": unit_rows}, ensure_ascii=False, indent=2) + "\n")

    def totals(idx):
        return {k: sum(int(x.get(k) or 0) for x in idx) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]}
    execution = {
        "schema": "v6_e10_training_cleaning_execution_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "before_sha256": before_sha, "after_sha256": after_sha,
        "changed_positions": sorted(int(p) + 1 for p in changed_positions),
        "n_changed_rows": len(changed_positions),
        "changes": changes,
        "unit_decisions": unit_rows,
        "counts": {"task_types": dict(Counter(x["task_type"] for x in idx_a)),
                   "calc_operations": dict(Counter(x["operation"] for x in calc)),
                   "calc_chart": dict(Counter(x["chart_type"] for x in calc)),
                   "lookup_chart": dict(Counter(x["chart_type"] for x in lookup)),
                   "lookup_templates": dict(Counter(x["template_family"] for x in lookup)),
                   "lookup_units": dict(Counter(x["unit"] for x in lookup)),
                   "unique_lookup_questions": len({x["question"] for x in lookup})},
        "parent_counts": {"calc_unique_parents": len({x["parent_chart_id"] for x in calc}),
                          "lookup_unique_parents": len({x["parent_chart_id"] for x in lookup}),
                          "all_training_parents": len({x["parent_chart_id"] for x in idx_a})},
        "token_totals": {"E10_A": totals(idx_a), "E10_B": totals(idx_b)},
        "h_lookup_sha256": sha(MAN / "h_lookup.jsonl"),
        "blind_audit_sha256": {"csv": sha(REP / "lookup_blind_audit_100.csv"), "html": sha(REP / "lookup_blind_audit_100.html")},
        "notes": ["Blind audit files left unchanged/unreviewed; 4 replaced lookup IDs retain historical blind rows.", "dev300 rule annotation manifest left unchanged; AI binary slice created separately."],
    }
    (REP / "e10_training_cleaning_execution.json").write_text(json.dumps(execution, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"before_sha": before_sha, "after_sha": after_sha, "changed_rows": len(changed_positions),
                      "changes": len(changes), "tokens": execution["token_totals"], "lookup_units": execution["counts"]["lookup_units"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
