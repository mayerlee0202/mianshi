#!/usr/bin/env python3
"""Build E10-A/E10-B training data, H-lookup dev set, and lookup blind-audit sample.

Only training/development sources are read. ChartQA Test and ChartQAPro Holdout
are not accessed. No training or inference is started.
"""
import csv
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REPORT = V6 / "reports"
DATA = V6 / "data"
MAN = V6 / "manifests"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V6 / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import get_tag, parse_evidence, parse_value, norm_unit  # noqa: E402
from loss_compat import segment_from_labels_with_plan  # noqa: E402

# Reuse the existing validated table parser / value formatter from v4 scripts.
_spec = importlib.util.spec_from_file_location("v3_synthesis_pilot", ROOT / "scripts/build_v3_synthesis_pilot.py")
_v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v3)
read_cells = _v3.read_cells
format_answer_value = _v3.format_value

NATIVE_SUFFIX = "Answer the question using the chart."
SEED = 42
TARGET_CALC_COUNTS = {"sum": 243, "difference": 293, "average": 244, "ratio": 194}
TARGET_CHART_COUNTS = {"bar": 882, "line": 77, "pie": 15}
LOOKUP_TEMPLATES = [
    ("lk_train_a", "lk_a_01", "What is the value of {category} in the {series} series?"),
    ("lk_train_a", "lk_a_02", "What value is shown for {category} in the {series} column?"),
    ("lk_train_a", "lk_a_03", "In the {series} series, what is the value for {category}?"),
    ("lk_train_a", "lk_a_04", "What is the {series} value for {category}?"),
    ("lk_train_b", "lk_b_01", "For {category}, what value is reported under {series}?"),
    ("lk_train_b", "lk_b_02", "Report the value for {category} in the {series} series."),
    ("lk_train_b", "lk_b_03", "What number is shown for {category} in the {series} series?"),
    ("lk_train_b", "lk_b_04", "Under the {series} series, what value corresponds to {category}?"),
    ("lk_train_c", "lk_c_01", "What is the recorded value for {category} in the {series} series?"),
    ("lk_train_c", "lk_c_02", "Find the value of {category} in the {series} column."),
    ("lk_train_c", "lk_c_03", "What value does the chart show for {category} in {series}?"),
    ("lk_train_c", "lk_c_04", "For the {series} series, what value is listed for {category}?"),
]
HL_LOOKUP_TEMPLATES = [
    ("h_lookup_eval_a", "hl_a_01", "Identify the value associated with {category} in the {series} series."),
    ("h_lookup_eval_a", "hl_a_02", "Which value is shown for {category} in the {series} column?"),
    ("h_lookup_eval_a", "hl_a_03", "From the chart, read the value for {category} in {series}."),
    ("h_lookup_eval_a", "hl_a_04", "What value is assigned to {category} under {series}?"),
    ("h_lookup_eval_b", "hl_b_01", "Look up {category} in the {series} series and state its value."),
    ("h_lookup_eval_b", "hl_b_02", "Locate the {series} entry for {category} and give its value."),
    ("h_lookup_eval_b", "hl_b_03", "State the value corresponding to {category} in {series}."),
    ("h_lookup_eval_b", "hl_b_04", "For the {series} series, state the value at {category}."),
]
ARITH_WORD_RE = re.compile(r"\b(sum|total|difference|average|mean|ratio|add|added|plus|subtract|minus|multiply|divide|times|percent|percentage|increase|decrease|change|combined|altogether|more|less|greater|smaller|higher|lower)\b", re.I)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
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


def fmt_evidence_value(v):
    v = float(v)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return repr(v)


def fmt_answer(v, unit):
    # Use the same v3 export/pilot conventions as E9 synthetic answers.
    return format_answer_value(float(v), str(unit or ""))


def serialize_evidence(evidence):
    return "; ".join(
        f"{e['id']}={e['category']}|{e['series']}|{fmt_evidence_value(e['value'])}|{e.get('unit','')}"
        for e in evidence
    )


def native_user(question):
    return f"<image>\n{question}\n{NATIVE_SUFFIX}"


def select_calc_parents(S, src):
    """Select 974 parents and one calc record per parent; match target op/chart counts."""
    by_parent = defaultdict(list)
    for i, _ in S:
        by_parent[i["parent_chart_id"]].append(i)
    types = Counter()
    parent_type = {}
    for p, rows in by_parent.items():
        ch = rows[0]["chart_type"]
        ops = tuple(sorted({r["operation"] for r in rows}))
        parent_type[p] = (ch, ops)
        types[(ch, ops)] += 1
    keys = sorted(types)
    vars = []
    for ti, (ch, ops) in enumerate(keys):
        for op in ops:
            vars.append((ti, ch, op))
    n = len(vars)
    targs = {**TARGET_CALC_COUNTS, **TARGET_CHART_COUNTS}
    rows = []; lb = []; ub = []
    def add(coeff, lo, hi):
        rows.append(coeff); lb.append(lo); ub.append(hi)
    add({j: 1 for j in range(n)}, 974, 974)
    for ti, (ch, ops) in enumerate(keys):
        add({j: 1 for j, (t, c, o) in enumerate(vars) if t == ti}, 0, types[(ch, ops)])
    for cat in ["sum", "average", "difference", "ratio", "bar", "line", "pie"]:
        add({j: 1 for j, (ti, ch, op) in enumerate(vars) if op == cat or ch == cat}, targs[cat], targs[cat])
    A = lil_matrix((len(lb), n))
    for r, d in enumerate(rows):
        for j, v in d.items():
            A[r, j] = v
    ubs = np.array([types[(ch, ops)] for ti, ch, op in vars for _ in [0]])
    rng = np.random.default_rng(SEED)
    res = milp(c=rng.random(n), integrality=np.ones(n), bounds=Bounds(0, ubs),
               constraints=LinearConstraint(A.tocsr(), np.array(lb), np.array(ub)))
    assert res.success, res.message
    alloc = {}
    for j, (ti, ch, op) in enumerate(vars):
        count = int(round(res.x[j]))
        if count:
            alloc.setdefault((ch, keys[ti][1]), {})[op] = count
    # Assign individual parents within each type deterministically.
    rng_py = random.Random(SEED)
    groups = defaultdict(list)
    for p, t in parent_type.items():
        groups[t].append(p)
    selected = {}
    for t, parents in sorted(groups.items()):
        parents = sorted(parents)
        rng_py.shuffle(parents)
        pos = 0
        for op, count in sorted(alloc.get(t, {}).items()):
            for p in parents[pos:pos + count]:
                selected[p] = op
            pos += count
    assert len(selected) == 974
    assert Counter(selected.values()) == Counter(TARGET_CALC_COUNTS), Counter(selected.values())
    # One matching S record per selected parent.
    calc_by_parent = {}
    for p, op in selected.items():
        cand = sorted([r for r in by_parent[p] if r["operation"] == op], key=lambda x: x["line_no"])
        assert cand, (p, op)
        calc_by_parent[p] = cand[0]
    calc = sorted(calc_by_parent.values(), key=lambda x: x["line_no"])
    assert len(calc) == 974 and len({r["parent_chart_id"] for r in calc}) == 974
    assert Counter(r["operation"] for r in calc) == Counter(TARGET_CALC_COUNTS)
    assert Counter(r["chart_type"] for r in calc) == Counter(TARGET_CHART_COUNTS)
    excluded = sorted(set(by_parent) - set(selected))
    return calc, excluded, by_parent, parent_type


def collect_valid_lookup_items(parent, s_rows, src, cell_cache):
    """Use only evidence cells already validated by clean_final + v3 read_cells."""
    items = []
    seen = set()
    for i in s_rows:
        s = src[i["id"]]
        table = ROOT / "data" / s["table_path"]
        if str(table) not in cell_cache:
            cell_cache[str(table)] = read_cells(str(table)) or []
        cells = cell_cache[str(table)]
        for ev in s["evidence"]:
            matches = [c for c in cells if c["row"] == ev["category"] and c["col"] == ev["series"]]
            if len(matches) != 1:
                continue
            cell = matches[0]
            if not math.isfinite(float(ev["value"])):
                continue
            if abs(float(cell["value"]) - float(ev["value"])) > 1e-9 * max(1.0, abs(float(ev["value"]))):
                continue
            key = (ev["category"], ev["series"], float(ev["value"]), ev.get("unit", ""))
            if key in seen:
                continue
            seen.add(key)
            items.append({"item": {**ev}, "cell": cell})
    return sorted(items, key=lambda x: (x["item"]["category"], x["item"]["series"], x["item"]["value"], x["item"].get("unit", "")))


def build_lookup_target(item, template):
    cat = item["category"]; series = item["series"]; v = item["value"]; unit = item.get("unit", "")
    q = template.format(category=cat, series=series)
    ev = [{"id": "a", "category": cat, "series": series, "value": v, "unit": unit}]
    answer = fmt_answer(v, unit)
    target = f"<evidence>{serialize_evidence(ev)}</evidence><expression></expression><answer>{answer}</answer>"
    return {"question": q, "evidence": ev, "expression": "", "answer": answer, "answer_value": float(v), "unit": unit, "evidence_text": serialize_evidence(ev), "target": target}


def generate_lookups(calc_rows, by_parent, src, existing_questions):
    cell_cache = {}
    rng = random.Random(SEED + 101)
    template_usage = Counter()
    used_questions = set(existing_questions)
    lookup_rows = []
    validation = Counter()
    for idx, calc in enumerate(calc_rows, 1):
        parent = calc["parent_chart_id"]
        items = collect_valid_lookup_items(parent, by_parent[parent], src, cell_cache)
        assert items, f"no valid lookup item for parent {parent}"
        # deterministic item rotation; prefer item that has not been used for this parent
        item_order = list(items)
        rng.shuffle(item_order)
        chosen = None
        # balance templates by current usage, then template id
        templates = sorted(LOOKUP_TEMPLATES, key=lambda t: (template_usage[t[0]], t[1]))
        for item in item_order:
            for fam, tid, tmpl in templates:
                q = tmpl.format(category=item["item"]["category"], series=item["item"]["series"])
                if q in used_questions:
                    continue
                built = build_lookup_target(item["item"], tmpl)
                if ARITH_WORD_RE.search(tmpl):
                    raise AssertionError(f"lookup template has arithmetic word: {tmpl}")
                chosen = (item, fam, tid, tmpl, built)
                break
            if chosen:
                break
        assert chosen, f"could not create unique lookup for parent {parent}"
        item, fam, tid, tmpl, built = chosen
        used_questions.add(built["question"])
        template_usage[fam] += 1
        sid = f"e10_lookup_{idx:04d}"
        # validate rendered/parsed evidence and answer
        ev_parsed = parse_evidence(built["evidence_text"], allow_empty=False)
        assert len(ev_parsed) == 1
        assert abs(float(ev_parsed[0]["value"]) - float(item["item"]["value"])) <= 1e-9 * max(1.0, abs(float(item["item"]["value"])))
        assert ev_parsed[0]["category"] == item["item"]["category"]
        assert ev_parsed[0]["series"] == item["item"]["series"]
        assert ev_parsed[0]["unit"] == norm_unit(item["item"].get("unit", ""))
        pv = parse_value(built["answer"])
        assert pv is not None and abs(float(pv["value"]) - float(item["item"]["value"])) <= 1e-9 * max(1.0, abs(float(item["item"]["value"])))
        assert item["item"]["category"] in built["question"] and item["item"]["series"] in built["question"]
        lookup_rows.append({
            "sample_id": sid,
            "parent_chart_id": parent,
            "paired_calc_sample_id": calc["id"],
            "image": calc["image"],
            "table_path": src[calc["id"]]["table_path"],
            "table_sha256": src[calc["id"]]["table_sha256"],
            "chart_type": calc["chart_type"],
            "operation": "",
            "question": built["question"],
            "evidence": built["evidence"],
            "evidence_text": built["evidence_text"],
            "expression": "",
            "answer": built["answer"],
            "answer_value": built["answer_value"],
            "unit": built["unit"],
            "target": built["target"],
            "template_family": fam,
            "template_id": tid,
            "template_text": tmpl,
            "category": item["item"]["category"],
            "series": item["item"]["series"],
            "table_cell_raw": item["cell"]["raw"],
            "lookup_unique_cell": True,
            "lookup_arithmetic_cue_in_template": False,
        })
        validation["n"] += 1
    assert len(lookup_rows) == 974
    assert len({r["sample_id"] for r in lookup_rows}) == 974
    assert len({r["question"] for r in lookup_rows}) == 974
    assert {r["parent_chart_id"] for r in lookup_rows} == {r["parent_chart_id"] for r in calc_rows}
    return lookup_rows, dict(template_usage)


def build_training_rows(calc_rows, lookup_rows, N_rows, src, e9_targets):
    """Construct E10-A/B records and indexes in fixed shared order."""
    records_a = []; records_b = []; index_a = []; index_b = []
    def add_row(kind, rec, idx_meta, plan):
        records_a.append({"images": [str(ROOT / "data" / idx_meta["image"])], "messages": [{"role": "user", "content": native_user(idx_meta["question"])}, {"role": "assistant", "content": rec["assistant"]}]})
        target_b = (plan + rec["assistant"]) if plan else rec["assistant"]
        records_b.append({"images": [str(ROOT / "data" / idx_meta["image"])], "messages": [{"role": "user", "content": native_user(idx_meta["question"])}, {"role": "assistant", "content": target_b}]})
        base = {
            "sample_id": idx_meta["sample_id"], "parent_chart_id": idx_meta["parent_chart_id"],
            "task_type": idx_meta["task_type"], "source_group": idx_meta["source_group"],
            "has_process": idx_meta["has_process"], "has_plan": bool(plan),
            "operation": idx_meta.get("operation", ""), "chart_type": idx_meta["chart_type"],
            "template_family": idx_meta["template_family"], "image": idx_meta["image"],
            "table_path": idx_meta.get("table_path", ""), "table_sha256": idx_meta.get("table_sha256", ""),
            "question": idx_meta["question"], "answer": idx_meta["answer"],
            "plan_label": plan.replace("<plan>", "").replace("</plan>", "") if plan else "",
            "source": idx_meta.get("source", ""), "unit": idx_meta.get("unit", ""),
        }
        index_a.append({**base, "has_plan": False, "plan_label": ""})
        index_b.append(base)
    # Calc rows in original E9 line order (calc_rows already sorted by line_no).
    for calc in calc_rows:
        sid = calc["id"]; s = src[sid]
        add_row("calc", {"assistant": e9_targets[sid]}, {
            "sample_id": sid, "parent_chart_id": calc["parent_chart_id"], "task_type": "calculate",
            "source_group": "S", "has_process": True, "operation": calc["operation"],
            "chart_type": calc["chart_type"], "template_family": s.get("template_family_id", ""),
            "image": calc["image"], "table_path": s.get("table_path"), "table_sha256": s.get("table_sha256"),
            "question": s["question"], "answer": s["answer"], "source": s.get("source", "synthetic"),
            "unit": s.get("unit", ""),
        }, "<plan>calculate</plan>")
    for lk in lookup_rows:
        # lookup assistant target uses evidence/expression/answer already built.
        rec = {"assistant": lk["target"]}
        add_row("lookup", rec, {
            "sample_id": lk["sample_id"], "parent_chart_id": lk["parent_chart_id"], "task_type": "lookup",
            "source_group": "S", "has_process": True, "operation": "",
            "chart_type": lk["chart_type"], "template_family": lk["template_family"],
            "image": lk["image"], "table_path": lk["table_path"], "table_sha256": lk["table_sha256"],
            "question": lk["question"], "answer": lk["answer"], "source": "synthetic_lookup",
            "unit": lk.get("unit", ""),
        }, "<plan>lookup</plan>")
    for i, r in N_rows:
        target = r["messages"][1]["content"]
        records_a.append({"images": r["images"], "messages": r["messages"]})
        records_b.append({"images": r["images"], "messages": r["messages"]})
        question = r["messages"][0]["content"]
        if question.startswith("<image>\n"):
            question = question[len("<image>\n"):]
        if question.endswith("\n" + NATIVE_SUFFIX):
            question = question[:-len("\n" + NATIVE_SUFFIX)]
        base = {
            "sample_id": i["id"], "parent_chart_id": i["parent_chart_id"], "task_type": "natural",
            "source_group": "N", "has_process": False, "has_plan": False, "operation": "",
            "chart_type": i["chart_type"], "template_family": "",
            "image": i["image"], "table_path": i.get("table_path", ""), "table_sha256": i.get("table_sha256", ""),
            "question": question, "answer": get_tag(target, "answer") or "", "plan_label": "",
            "source": i.get("source", ""), "unit": "",
        }
        index_a.append(base)
        index_b.append(dict(base))
    assert len(records_a) == len(records_b) == len(index_a) == len(index_b) == 3448
    assert len({x["sample_id"] for x in index_a}) == 3448
    return records_a, records_b, index_a, index_b


def s_target(sid, src):
    s = src[sid]
    ev = [{**e} for e in s["evidence"]]
    return f"<evidence>{serialize_evidence(ev)}</evidence><expression>{s['expression']}</expression><answer>{s['answer']}</answer>"


def generate_h_lookup():
    h_rows = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
    h_by_parent = defaultdict(list)
    for r in h_rows:
        h_by_parent[r["parent_chart_id"]].append(r)
    # existing template families must remain isolated
    existing_families = set()
    tf = json.loads((ROOT / "v3/manifests/template_families.json").read_text())
    for op, parts in tf["operations"].items():
        for split, rows in parts.items():
            existing_families.update(x["id"] for x in rows)
    h_full_families = {r["template_family_id"] for r in h_rows}
    h_families = {x[0] for x in HL_LOOKUP_TEMPLATES}
    assert not (h_families & existing_families)
    assert not (h_families & h_full_families)
    assert not (h_families & {x[0] for x in LOOKUP_TEMPLATES})
    cell_cache = {}
    used_q = set()
    template_usage = Counter()
    out = []
    for i, (parent, rows) in enumerate(sorted(h_by_parent.items()), 1):
        rows = sorted(rows, key=lambda x: x["id"])
        rep = rows[0]
        cand = []
        for r in rows:
            for ev in r["evidence"]:
                if not math.isfinite(float(ev["value"])):
                    continue
                cand.append({"item": {**ev}, "cell": None})
        # Validate against table cells via read_cells, and prefer an item that exists exactly once.
        tp = ROOT / "data" / rep["table_path"]
        if str(tp) not in cell_cache:
            cell_cache[str(tp)] = read_cells(str(tp)) or []
        cells = cell_cache[str(tp)]
        valid = []
        seen = set()
        for c in cand:
            ev = c["item"]
            matches = [cell for cell in cells if cell["row"] == ev["category"] and cell["col"] == ev["series"]]
            if len(matches) != 1:
                continue
            cell = matches[0]
            if abs(float(cell["value"]) - float(ev["value"])) > 1e-9 * max(1.0, abs(float(ev["value"]))):
                continue
            key = (ev["category"], ev["series"], float(ev["value"]), ev.get("unit", ""))
            if key in seen:
                continue
            seen.add(key)
            valid.append({"item": ev, "cell": cell})
        assert valid, f"no valid lookup item for H-full parent {parent}"
        valid.sort(key=lambda x: (x["item"]["category"], x["item"]["series"], x["item"]["value"]))
        templates = sorted(HL_LOOKUP_TEMPLATES, key=lambda t: (template_usage[t[0]], t[1]))
        chosen = None
        for item in valid:
            for fam, tid, tmpl in templates:
                q = tmpl.format(category=item["item"]["category"], series=item["item"]["series"])
                if q in used_q:
                    continue
                built = build_lookup_target(item["item"], tmpl)
                chosen = (item, fam, tid, tmpl, built)
                break
            if chosen:
                break
        assert chosen, f"could not create unique H-lookup question for {parent}"
        item, fam, tid, tmpl, built = chosen
        used_q.add(built["question"])
        template_usage[fam] += 1
        pair_id = rep["pair_id"]
        out.append({
            "id": f"h_lookup_{i:04d}", "pair_id": f"HL{i:04d}", "h_full_pair_id": pair_id,
            "parent_chart_id": parent, "h_full_record_ids": [x["id"] for x in rows],
            "h_full_operations": sorted({x["operation"] for x in rows}),
            "image": rep["image"], "table_path": rep["table_path"], "table_sha256": rep["table_sha256"],
            "chart_type": rep["chart_type"], "source": "synthetic_h_lookup", "split": "H-lookup",
            "task_type": "lookup", "question": built["question"],
            "answer": built["answer"], "answer_value": built["answer_value"], "unit": built["unit"],
            "evidence": built["evidence"], "evidence_text": built["evidence_text"],
            "expression": "", "template_family": fam, "template_id": tid,
            "parent_pairing": "one-to-one with H-full parent; same image/table as h_full_pair_id",
        })
    assert len(out) == 150 and len({r["parent_chart_id"] for r in out}) == 150
    assert {r["parent_chart_id"] for r in out} == set(h_by_parent)
    h_info = {
        "template_families_isolated_from_v3_and_hfull_and_e10_train": bool(
            not (h_families & existing_families) and not (h_families & h_full_families)
            and not (h_families & {x[0] for x in LOOKUP_TEMPLATES})
        ),
        "existing_v3_family_count": len(existing_families),
        "h_full_family_count": len(h_full_families),
        "h_lookup_family_count": len(h_families),
    }
    return out, h_info


def encode_token_stats(records, index_rows, template, tokenizer, mode="A"):
    """Compute exact Swift-template input/supervised token counts for needed rows.

    Existing E9 token counts are reused for records whose images/messages are
    unchanged; new lookup and E10-B plan-prefixed process rows are encoded.
    """
    import torch
    e9_index = {r["id"]: r for r in load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")}
    for j, (rec, meta) in enumerate(zip(records, index_rows)):
        sid = meta["sample_id"]
        if sid in e9_index and meta["task_type"] in ("calculate", "natural") and (mode == "A" or meta["task_type"] == "natural"):
            e9 = e9_index[sid]
            meta.update({
                "input_tokens": e9["input_tokens"], "supervised_tokens": e9["supervised_tokens"],
                "evidence_tokens": e9["evidence_tokens"], "expression_tokens": e9["expression_tokens"],
                "answer_tokens": e9["answer_tokens"], "plan_tokens": 0,
                "token_source": "e9_mix_index_unchanged",
            })
            continue
        enc = template.encode(rec)
        labels = torch.tensor([enc["labels"]])
        input_tokens = len(enc["input_ids"])
        sup = int((labels != -100).sum().item())
        meta.update({"input_tokens": input_tokens, "supervised_tokens": sup, "token_source": "encoded_e10"})
        if mode == "A":
            try:
                seg = segment_from_labels_with_plan(labels, tokenizer)[0]
                vals = labels[0][labels[0] != -100]
                sv = seg[labels[0] != -100]
                meta["evidence_tokens"] = int((sv == 0).sum().item())
                meta["expression_tokens"] = int((sv == 1).sum().item())
                meta["answer_tokens"] = int((sv == 2).sum().item())
                meta["plan_tokens"] = 0
            except Exception:
                meta.setdefault("evidence_tokens", None)
                meta.setdefault("expression_tokens", None)
                meta.setdefault("answer_tokens", None)
                meta.setdefault("plan_tokens", 0)
        else:
            # plan tokens are the exact supervised-token increment over the same
            # record in E10-A (same image, question, evidence, expression, answer).
            pass
    return index_rows


def compute_token_differences(index_a, index_b):
    # Match by sample_id and derive B plan tokens from exact supervised delta
    a_by = {r["sample_id"]: r for r in index_a}
    for r in index_b:
        a = a_by[r["sample_id"]]
        if r["source_group"] == "S":
            r["plan_tokens"] = int(r["supervised_tokens"] - a["supervised_tokens"])
            r["evidence_tokens"] = a.get("evidence_tokens")
            r["expression_tokens"] = a.get("expression_tokens")
            r["answer_tokens"] = a.get("answer_tokens")
            r["token_source"] = "encoded_e10_with_plan"
        else:
            r["plan_tokens"] = 0
            r["evidence_tokens"] = a.get("evidence_tokens")
            r["expression_tokens"] = a.get("expression_tokens")
            r["answer_tokens"] = a.get("answer_tokens")
            r["token_source"] = a.get("token_source")
        assert r["input_tokens"] == a["input_tokens"] + r["plan_tokens"], (r["sample_id"], r["input_tokens"], a["input_tokens"], r["plan_tokens"])
    return index_a, index_b


def main():
    REPORT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True); MAN.mkdir(parents=True, exist_ok=True)
    mix = load_jsonl(ROOT / "v5/manifests/mix.jsonl")
    idx = load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    src = {r["id"]: r for r in load_jsonl(ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl")}
    S = [(i, r) for i, r in zip(idx, mix) if i["source_group"] == "S"]
    N = [(i, r) for i, r in zip(idx, mix) if i["source_group"] == "N"]
    assert len(S) == 1948 and len(N) == 1500
    calc_rows, excluded, by_parent, parent_type = select_calc_parents(S, src)
    existing_questions = set()
    for r in mix:
        q = r["messages"][0]["content"]
        if q.startswith("<image>\n"):
            q = q[len("<image>\n"):]
        if q.endswith("\n" + NATIVE_SUFFIX):
            q = q[:-len("\n" + NATIVE_SUFFIX)]
        existing_questions.add(q)
    lookup_rows, lookup_template_usage = generate_lookups(calc_rows, by_parent, src, existing_questions)
    e9_targets = {i["id"]: r["messages"][1]["content"] for i, r in S}
    records_a, records_b, index_a, index_b = build_training_rows(calc_rows, lookup_rows, N, src, e9_targets)
    # Verify E10-A/B shared fields and plan semantics before token counting.
    for a, b, ia, ib in zip(records_a, records_b, index_a, index_b):
        assert a["images"] == b["images"]
        ua, ub = a["messages"][0], b["messages"][0]
        assert ua == ub
        if ia["has_process"]:
            plan = "<plan>lookup</plan>" if ia["task_type"] == "lookup" else "<plan>calculate</plan>"
            assert b["messages"][1]["content"] == plan + a["messages"][1]["content"]
            assert ib["has_plan"] is True
        else:
            assert a["messages"][1] == b["messages"][1]
            assert ib["has_plan"] is False
        for k in ["sample_id", "parent_chart_id", "task_type", "source_group", "has_process", "operation", "chart_type", "template_family", "image", "question", "answer"]:
            assert ia[k] == ib[k], (k, ia, ib)
    # Natural rows exact equality with E9 records.
    n_by_id = {i["id"]: r for i, r in N}
    nat_a = [r for r, meta in zip(records_a, index_a) if meta["source_group"] == "N"]
    assert len(nat_a) == 1500
    for rec, meta in zip(nat_a, [m for m in index_a if m["source_group"] == "N"]):
        orig = n_by_id[meta["sample_id"]]
        assert rec["images"] == orig["images"] and rec["messages"] == orig["messages"]
    # E10-A and E10-B exact equality of all non-plan fields and order.
    assert len(records_a) == len(records_b) == 3448
    assert len(index_a) == len(index_b) == 3448
    # Build E10-B plan prefixes; no changes to natural.
    # Token counts: encode only new lookup and E10-B process rows; reuse E9 counts elsewhere.
    sys.path.insert(0, str(ROOT / "v5"))
    from swift.model import get_model_processor
    from swift.template import get_template
    model, processor = get_model_processor(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), load_model=False)
    template = get_template(processor, max_length=4096); template.set_mode("train")
    tokenizer = processor.tokenizer
    encode_token_stats(records_a, index_a, template, tokenizer, mode="A")
    # For E10-B, reuse A counts for natural; encode all 1948 process records with plan.
    e9_index = {r["id"]: r for r in load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")}
    # Copy natural A counts / plan=0 and encode process B rows
    for j, (rec, meta_b) in enumerate(zip(records_b, index_b)):
        a = index_a[j]
        if meta_b["source_group"] == "N":
            meta_b.update({k: a.get(k) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "token_source"]})
            meta_b["plan_tokens"] = 0
            continue
        enc = template.encode(rec)
        labels = torch.tensor([enc["labels"]])
        meta_b.update({
            "input_tokens": len(enc["input_ids"]),
            "supervised_tokens": int((labels != -100).sum().item()),
            "evidence_tokens": a.get("evidence_tokens"), "expression_tokens": a.get("expression_tokens"),
            "answer_tokens": a.get("answer_tokens"),
            "token_source": "encoded_e10_with_plan",
        })
    compute_token_differences(index_a, index_b)
    # H-lookup development set.
    h_lookup, h_info = generate_h_lookup()
    # Cross-set isolation checks (allowed dev/validation/H sources only; no test/holdout read).
    dev = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
    val = load_jsonl(ROOT / "data/processed/val_selection/selection_300.jsonl")
    h_full = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
    train_parents = {m["parent_chart_id"] for m in index_a}
    h_parents = {r["parent_chart_id"] for r in h_lookup}
    assert not (h_parents & train_parents)
    assert h_parents == {r["parent_chart_id"] for r in h_full}
    allowed_eval_parents = {r.get("image_sha256") for r in dev + val}
    assert not ({src[r["id"]]["parent_chart_id"] for r in calc_rows} & {r["parent_chart_id"] for r in h_full})
    assert all(r["parent_chart_id"] not in {x["parent_chart_id"] for x in h_full} for r in index_a if r["source_group"] == "S")
    # Write main data and indexes.
    write_jsonl(DATA / "e10_a.jsonl", records_a)
    write_jsonl(DATA / "e10_b.jsonl", records_b)
    write_jsonl(MAN / "e10_a_index.jsonl", index_a)
    write_jsonl(MAN / "e10_b_index.jsonl", index_b)
    write_jsonl(MAN / "h_lookup.jsonl", h_lookup)
    # Lookup blind audit: stratified 100 by chart type.
    rng = random.Random(SEED)
    by_chart = defaultdict(list)
    for r in lookup_rows:
        by_chart[r["chart_type"]].append(r)
    quotas = {"bar": 90, "line": 8, "pie": 2}
    blind = []
    for ch, quota in quotas.items():
        pool = sorted(by_chart[ch], key=lambda x: x["sample_id"])
        rng.shuffle(pool)
        blind.extend(pool[:quota])
    assert len(blind) == 100
    blind = sorted(blind, key=lambda x: x["sample_id"])
    blind_csv = []
    for k, r in enumerate(blind, 1):
        mat = re.search(r"<evidence>(.*?)</evidence>", r["target"])
        blind_csv.append({
            "audit_id": f"LA{k:03d}", "lookup_sample_id": r["sample_id"], "parent_chart_id": r["parent_chart_id"],
            "paired_calc_sample_id": r["paired_calc_sample_id"], "image": r["image"], "chart_type": r["chart_type"],
            "question": r["question"], "evidence": mat.group(1) if mat else r["evidence_text"],
            "answer": r["answer"], "unit": r["unit"], "template_family": r["template_family"],
            "human_visual_readable": "", "human_category_series_unique": "", "human_no_calculation": "",
            "human_value_precision_ok": "", "human_unit_ok": "", "human_question_unambiguous": "",
            "human_overall_accept": "", "human_notes": "", "human_reviewer": "", "human_reviewed": "false",
        })
    write_csv(REPORT / "lookup_blind_audit_100.csv", blind_csv)
    # Build offline HTML with embedded thumbnails (no model inference).
    import base64, io
    from PIL import Image
    cards = []
    for r in blind_csv:
        imgp = ROOT / "data" / r["image"]
        im = Image.open(imgp).convert("RGB"); im.thumbnail((520, 520))
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=72)
        b64 = base64.b64encode(buf.getvalue()).decode()
        cards.append(
            f"<section class='case'><h2>{r['audit_id']} · {r['lookup_sample_id']}</h2>"
            f"<p><b>Question:</b> {r['question']}</p>"
            f"<img src='data:image/jpeg;base64,{b64}' alt='{r['lookup_sample_id']}'>"
            f"<p><b>Evidence:</b> <code>{r['evidence']}</code></p>"
            f"<p><b>Answer:</b> <code>{r['answer']}</code> &nbsp; <b>Unit:</b> <code>{r['unit']}</code></p>"
            f"<p><b>Parent:</b> {r['parent_chart_id']} · <b>Chart type:</b> {r['chart_type']} · <b>Template family:</b> {r['template_family']}</p>"
            "<div class='review'><b>Review (human only; unconfirmed):</b> "
            "<label><input type='checkbox'> 图上可读</label> "
            "<label><input type='checkbox'> category/series唯一</label> "
            "<label><input type='checkbox'> 无需计算</label> "
            "<label><input type='checkbox'> 数值精度正确</label> "
            "<label><input type='checkbox'> 单位正确</label> "
            "<label><input type='checkbox'> 问题无歧义</label> "
            "<label><input type='checkbox'> 总体通过</label> "
            "<input type='text' placeholder='reviewer/notes' style='width:260px'></div></section>"
        )
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>E10 lookup blind audit (100)</title>"
            "<style>body{font-family:sans-serif;max-width:1150px;margin:auto;padding:20px}.case{border-top:2px solid #ccc;padding:18px 0}img{max-width:520px;display:block}.review{margin-top:10px;color:#333}code{background:#f3f3f3;padding:2px 4px}</style></head><body>"
            "<h1>E10 lookup blind audit — 100 stratified synthetic lookup questions</h1>"
            "<p>Rules: verify visual readability, unique category/series, no calculation needed, correct numeric precision, correct unit, and question unambiguity. All human fields are intentionally blank. No human pass is claimed.</p>"
            + "".join(cards) + "</body></html>")
    (REPORT / "lookup_blind_audit_100.html").write_text(html)
    # Token totals.
    def totals(rows):
        return {k: sum(int(r.get(k) or 0) for r in rows) for k in ["input_tokens", "supervised_tokens", "evidence_tokens", "expression_tokens", "answer_tokens", "plan_tokens"]}
    e9_tot = totals(idx)
    sel_ids = {r["id"] for r in calc_rows}
    e9_selected_calc_tot = totals([r for r in idx if r["source_group"] == "S" and r["id"] in sel_ids])
    report = {
        "schema": "v6_e10_data_build_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "scope": "E10 first-phase data construction; no training, no inference, no ChartQA Test/Holdout access",
        "selection": {
            "target_calc_operation_counts": TARGET_CALC_COUNTS,
            "target_chart_counts": TARGET_CHART_COUNTS,
            "actual_calc_operation_counts": dict(Counter(r["operation"] for r in calc_rows)),
            "actual_chart_counts": dict(Counter(r["chart_type"] for r in calc_rows)),
            "selected_parents": len({r["parent_chart_id"] for r in calc_rows}),
            "excluded_parents": len(excluded),
            "excluded_parent_chart_types": dict(Counter(parent_type[p][0] for p in excluded)),
            "original_S_parents": len(by_parent),
            "parent_coverage_ratio": len({r["parent_chart_id"] for r in calc_rows}) / len(by_parent),
            "per_parent_e10_process_samples": "1 calc + 1 lookup on each selected parent (2 per covered parent)",
            "original_S_per_parent_distribution": dict(sorted(Counter(Counter(i["parent_chart_id"] for i, r in S).values()).items())),
        },
        "lookups": {
            "n": len(lookup_rows), "unique_questions": len({r["question"] for r in lookup_rows}),
            "unique_parents": len({r["parent_chart_id"] for r in lookup_rows}),
            "same_parent_as_calc": all(r["parent_chart_id"] == c["parent_chart_id"] for r, c in zip(lookup_rows, calc_rows)),
            "template_family_counts": lookup_template_usage,
            "template_family_count": len(lookup_template_usage),
            "templates": [{"family": f, "id": i, "text": t} for f, i, t in LOOKUP_TEMPLATES],
            "unit_distribution": dict(Counter(r["unit"] for r in lookup_rows)),
            "chart_type_distribution": dict(Counter(r["chart_type"] for r in lookup_rows)),
            "all_single_evidence": all(len(r["evidence"]) == 1 for r in lookup_rows),
            "all_empty_expression": all(r["expression"] == "" for r in lookup_rows),
            "table_cell_validation": "all lookup items matched exactly one read_cells cell by (row=category, col=series, value); verified before write",
        },
        "h_lookup": {
            "n": len(h_lookup), "parents": len(h_parents), "unique_questions": len({r["question"] for r in h_lookup}),
            "parent_set_equals_h_full": h_parents == {r["parent_chart_id"] for r in h_full},
            "parent_overlap_with_e10_training": len(h_parents & train_parents),
            "template_family_counts": dict(Counter(r["template_family"] for r in h_lookup)),
            "templates": [{"family": f, "id": i, "text": t} for f, i, t in HL_LOOKUP_TEMPLATES],
            "template_families_isolated_from_v3_and_hfull_and_e10_train": h_info["template_families_isolated_from_v3_and_hfull_and_e10_train"],
            "existing_v3_family_count": h_info["existing_v3_family_count"],
            "h_full_family_count": h_info["h_full_family_count"],
            "source_h_parent_pairing": "1 H-lookup row per H-full parent; h_full_pair_id and h_full_record_ids recorded",
            "note": "No model prediction exists for H-lookup yet; no inference was run.",
        },
        "data": {
            "e10_a_n": len(records_a), "e10_b_n": len(records_b),
            "task_type_counts": dict(Counter(m["task_type"] for m in index_a)),
            "source_group_counts": dict(Counter(m["source_group"] for m in index_a)),
            "has_process_counts": dict(Counter(str(m["has_process"]) for m in index_a)),
            "has_plan_A": dict(Counter(str(m["has_plan"]) for m in index_a)),
            "has_plan_B": dict(Counter(str(m["has_plan"]) for m in index_b)),
            "natural_exact_equal_to_e9": True,
            "natural_n": 1500,
            "E10_A_B_shared_fields_equal": True,
            "plan_labels": dict(Counter(m["plan_label"] for m in index_b if m["has_plan"])),
            "calc_operation_counts": dict(Counter(m["operation"] for m in index_a if m["task_type"] == "calculate")),
            "calc_chart_counts": dict(Counter(m["chart_type"] for m in index_a if m["task_type"] == "calculate")),
            "lookup_chart_counts": dict(Counter(m["chart_type"] for m in index_a if m["task_type"] == "lookup")),
            "max_input_tokens": max(m["input_tokens"] for m in index_a + index_b),
            "all_input_le_4096": all(m["input_tokens"] <= 4096 for m in index_a + index_b),
            "token_totals": {
                "E9_full": e9_tot,
                "E9_selected_calc_records": e9_selected_calc_tot,
                "E10_A": totals(index_a),
                "E10_B": totals(index_b),
            },
            "token_totals_by_task_E10_A": {
                task: totals([m for m in index_a if m["task_type"] == task])
                for task in ["calculate", "lookup", "natural"]
            },
            "token_totals_by_task_E10_B": {
                task: totals([m for m in index_b if m["task_type"] == task])
                for task in ["calculate", "lookup", "natural"]
            },
            "parent_counts": {
                "E9_all": len({m["parent_chart_id"] for m in idx}),
                "E9_S": len({i["parent_chart_id"] for i, _ in S}),
                "E10_calc": len({m["parent_chart_id"] for m in index_a if m["task_type"] == "calculate"}),
                "E10_lookup": len({m["parent_chart_id"] for m in index_a if m["task_type"] == "lookup"}),
                "E10_natural": len({m["parent_chart_id"] for m in index_a if m["task_type"] == "natural"}),
                "E10_all": len({m["parent_chart_id"] for m in index_a}),
            },
        },
        "isolation": {
            "h_lookup_vs_e10_train_parent_overlap": len(h_parents & train_parents),
            "e10_process_parents_vs_h_full_overlap": len({m["parent_chart_id"] for m in index_a if m["source_group"] == "S"} & {r["parent_chart_id"] for r in h_full}),
            "e10_all_parents_vs_dev300": len(train_parents & {r.get("image_sha256") for r in dev}),
            "e10_all_parents_vs_val_selection": len(train_parents & {r.get("image_sha256") for r in val}),
            "no_test_or_holdout_read": True,
        },
        "blind_audit": {"n": 100, "chart_type_counts": quotas, "human_reviewed": 0, "human_pass_claimed": False},
        "files": {
            "e10_a": "v6/data/e10_a.jsonl", "e10_b": "v6/data/e10_b.jsonl",
            "e10_a_index": "v6/manifests/e10_a_index.jsonl", "e10_b_index": "v6/manifests/e10_b_index.jsonl",
            "h_lookup": "v6/manifests/h_lookup.jsonl",
            "lookup_blind_audit_html": "v6/reports/lookup_blind_audit_100.html",
            "lookup_blind_audit_csv": "v6/reports/lookup_blind_audit_100.csv",
        },
        "sha256": {},
    }
    for key, rel in report["files"].items():
        report["sha256"][key] = sha256_file(ROOT / rel)
    report["sha256"]["e10_a_index"] = sha256_file(MAN / "e10_a_index.jsonl")
    report["sha256"]["e10_b_index"] = sha256_file(MAN / "e10_b_index.jsonl")
    (REPORT / "e10_data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (MAN / "e10_sha256.txt").write_text("".join(f"{v}  {report['files'][k]}\n" for k, v in report["sha256"].items() if k in report["files"]) + f"{report['sha256']['e10_a_index']}  v6/manifests/e10_a_index.jsonl\n{report['sha256']['e10_b_index']}  v6/manifests/e10_b_index.jsonl\n")
    print(json.dumps({"report": str(REPORT / "e10_data_report.json"), "sha256": report["sha256"], "data": report["data"], "lookups": report["lookups"], "h_lookup": report["h_lookup"], "isolation": report["isolation"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
