#!/usr/bin/env python3
import hashlib
import json
import random
import re
import sys

import torch
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import segment_from_labels

S_PATH = ROOT / "v4/data/clean_final/E7.jsonl"
S_ORDER = ROOT / "v4/data/clean_final/order.jsonl"
S_SOURCE = ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl"
N_PATH = ROOT / "v3/manifests/n_balanced_questions.jsonl"
N_NATURAL = ROOT / "v3/manifests/natural_questions.jsonl"
H_PATH = ROOT / "v4/manifests/h_allocation_v4.jsonl"
OUT_MIX = ROOT / "v5/manifests/mix.jsonl"
OUT_INDEX = ROOT / "v5/manifests/mix_index.jsonl"
OUT_SMOKE = ROOT / "v5/manifests/mix_smoke.jsonl"
OUT_SMOKE_INDEX = ROOT / "v5/manifests/mix_smoke_index.jsonl"
OUT_INTEGRITY = ROOT / "v5/reports/mix_integrity.json"
OUT_DIST = ROOT / "v5/reports/token_distribution.json"
SEED = 42
MAX_LEN = 4096
NATIVE_SUFFIX = "Answer the question using the chart."


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_obj(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def native_user(question):
    return f"<image>\n{question}\n{NATIVE_SUFFIX}"


def serialize_evidence(evidence):
    return "; ".join(f"{e['id']}={e.get('category','')}|{e.get('series','')}|{e.get('value')}|{e.get('unit','')}" for e in evidence)


def summarize_tokens(rows):
    def stats(name, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return {}
        vals = sorted(vals)
        k = (len(vals) - 1) * 0.95
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return {"n": len(vals), "mean": sum(vals) / len(vals), "p95": vals[lo] * (1 - (k - lo)) + vals[hi] * (k - lo), "max": max(vals)}
    return {"input_tokens": stats("input", "input_tokens"), "supervised_tokens": stats("sup", "supervised_tokens"), "evidence_tokens": stats("ev", "evidence_tokens"), "expression_tokens": stats("exp", "expression_tokens"), "answer_tokens": stats("ans", "answer_tokens"), "max_input": max(r["input_tokens"] for r in rows), "over_4096": sum(1 for r in rows if r["input_tokens"] > MAX_LEN)}


def main():
    from swift.model import get_model_processor
    from swift.template import get_template

    s_source = {r["id"]: r for r in load(S_SOURCE)}
    order = [r["sample_id"] for r in load(S_ORDER)]
    s_records = load(S_PATH)
    assert len(order) == len(s_records) == 1948
    n_records = load(N_PATH)
    assert len(n_records) == 1500
    assert len({r["id"] for r in n_records}) == 1500
    h_alloc = load(H_PATH)
    h_parents = {r["parent_chart_id"] for r in h_alloc}
    h_tables = {r["table_sha256"] for r in h_alloc}
    s_parents = {r["parent_chart_id"] for r in s_source.values()}
    s_tables = {r["table_sha256"] for r in s_source.values()}
    natural_pool = load(N_NATURAL)
    balanced_ids = {r["id"] for r in n_records}
    def n_table_sha(r):
        p = ROOT / "data" / str(Path(r["image"]).parent.parent / "tables" / (Path(r["image"]).stem + ".csv"))
        return sha_file(p) if p.exists() else ""
    replacement_candidates = [r for r in natural_pool if r["id"] not in balanced_ids and r["parent_chart_id"] not in h_parents and r["parent_chart_id"] not in s_parents and n_table_sha(r) not in h_tables and n_table_sha(r) not in s_tables]
    def is_h_overlap(r):
        return r["parent_chart_id"] in h_parents or n_table_sha(r) in h_tables
    clean_n = []
    replaced_n = []
    for r in n_records:
        if not is_h_overlap(r):
            clean_n.append(r)
            continue
        cand = next((c for c in replacement_candidates if c["id"] not in {x["id"] for x in clean_n} and c.get("source") == r.get("source")), None)
        if cand is None:
            raise SystemExit(f"no N replacement for {r['id']}")
        clean_n.append(cand)
        replaced_n.append({"replaced_id": r["id"], "replacement_id": cand["id"], "replaced_parent": r["parent_chart_id"], "replacement_parent": cand["parent_chart_id"]})
    n_records = clean_n
    assert len(n_records) == 1500

    model, processor = get_model_processor(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), load_model=False)
    template = get_template(processor, max_length=MAX_LEN)
    template.set_mode("train")
    tokenizer = processor.tokenizer

    mixed = []
    index = []
    for sid, rec in zip(order, s_records):
        src = s_source[sid]
        target = rec["messages"][1]["content"]
        assert target.startswith("<evidence>") and "</answer>" in target
        assert rec["messages"][0]["content"] == native_user(src["question"])
        mixed.append({"id": sid, "source_group": "S", "source": "synthetic", "parent_chart_id": src["parent_chart_id"], "chart_id": src["chart_id"], "image": src["image"], "image_sha256": src["parent_chart_id"], "table_path": src["table_path"], "table_sha256": src["table_sha256"], "question": src["question"], "chart_type": src["chart_type"], "operation": src["operation"], "has_process_label": True, "assistant": target, "messages": rec["messages"], "images": rec["images"]})

    for r in n_records:
        image = r["image"]
        table_rel = str(Path(image).parent.parent / "tables" / (Path(image).stem + ".csv"))
        table_path = ROOT / "data" / table_rel
        if not table_path.exists():
            raise FileNotFoundError(table_path)
        target = f"<answer>{r['answer']}</answer>"
        mixed.append({"id": r["id"], "source_group": "N", "source": r.get("source", ""), "parent_chart_id": r["parent_chart_id"], "chart_id": r["chart_id"], "image": image, "image_sha256": r.get("image_sha256", ""), "table_path": table_rel, "table_sha256": sha_file(table_path), "question": r["question"], "chart_type": r["chart_type"], "operation": "", "has_process_label": False, "assistant": target, "messages": [{"role": "user", "content": native_user(r["question"])}, {"role": "assistant", "content": target}], "images": [str(ROOT / "data" / image)]})

    # Encode every record with the actual Qwen3-VL template.
    for r in mixed:
        enc = template.encode({"images": r["images"], "messages": r["messages"]})
        ids = [int(x) for x in enc["labels"] if int(x) != -100]
        input_ids = enc["input_ids"]
        seg = segment_from_labels(torch.tensor([enc["labels"]]), tokenizer, require_all=(r["source_group"] == "S"))[0]
        sup_seg = seg[seg >= 0]
        counts = [int((sup_seg == i).sum()) for i in range(3)]
        r["input_tokens"] = len(input_ids)
        r["supervised_tokens"] = len(ids)
        r["evidence_tokens"], r["expression_tokens"], r["answer_tokens"] = counts
        if len(input_ids) > MAX_LEN:
            raise ValueError(f"input exceeds max_length: {r['id']} {len(input_ids)}")
        if r["source_group"] == "S" and not all(counts):
            raise ValueError(f"S sample missing segment: {r['id']} {counts}")
        if r["source_group"] == "N" and (counts[0] or counts[1] or counts[2] == 0):
            raise ValueError(f"N sample has process/empty answer: {r['id']} {counts}")
        r["sample_hash"] = sha_obj({"images": r["images"], "messages": r["messages"]})

    random.Random(SEED).shuffle(mixed)
    for i, r in enumerate(mixed, 1):
        rec = {"images": r["images"], "messages": r["messages"]}
        index.append({"line_no": i, "id": r["id"], "source_group": r["source_group"], "source": r["source"], "parent_chart_id": r["parent_chart_id"], "chart_id": r["chart_id"], "image": r["image"], "image_sha256": r["image_sha256"], "table_path": r["table_path"], "table_sha256": r["table_sha256"], "chart_type": r["chart_type"], "operation": r["operation"], "has_process_label": r["has_process_label"], "sample_hash": r["sample_hash"], "input_tokens": r["input_tokens"], "supervised_tokens": r["supervised_tokens"], "evidence_tokens": r["evidence_tokens"], "expression_tokens": r["expression_tokens"], "answer_tokens": r["answer_tokens"]})

    with open(OUT_MIX, "w") as f:
        for r in mixed:
            f.write(json.dumps({"images": r["images"], "messages": r["messages"]}, ensure_ascii=False) + "\n")
    with open(OUT_INDEX, "w") as f:
        for x in index:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    smoke = None
    for group in ["S", "N"]:
        chosen = [r for r in mixed if r["source_group"] == group][:64]
        smoke = chosen if smoke is None else smoke + chosen
    random.Random(SEED).shuffle(smoke)
    with open(OUT_SMOKE, "w") as f:
        for r in smoke:
            f.write(json.dumps({"images": r["images"], "messages": r["messages"]}, ensure_ascii=False) + "\n")
    with open(OUT_SMOKE_INDEX, "w") as f:
        for i, r in enumerate(smoke, 1):
            f.write(json.dumps({"line_no": i, "id": r["id"], "source_group": r["source_group"], "source": r["source"], "has_process_label": r["has_process_label"], "sample_hash": r["sample_hash"], "input_tokens": r["input_tokens"], "evidence_tokens": r["evidence_tokens"], "expression_tokens": r["expression_tokens"], "answer_tokens": r["answer_tokens"]}, ensure_ascii=False) + "\n")

    S = [r for r in mixed if r["source_group"] == "S"]
    N = [r for r in mixed if r["source_group"] == "N"]
    def sets(rows):
        return {"parents": {r["parent_chart_id"] for r in rows}, "images": {r["image_sha256"] for r in rows}, "tables": {r["table_sha256"] for r in rows}}
    ss, nn = sets(S), sets(N)
    h = load(H_PATH)
    hh = {"parents": {r["parent_chart_id"] for r in h}, "tables": {r["table_sha256"] for r in h}}
    overlaps = {}
    for a, sa, b, sb in [
        ("N", nn, "S", ss), ("S", ss, "H", hh), ("N", nn, "H", hh)
    ]:
        overlaps[f"{a}_{b}_parents"] = len(sa["parents"] & sb["parents"])
        if "tables" in sa and "tables" in sb:
            overlaps[f"{a}_{b}_tables"] = len(sa["tables"] & sb["tables"])
        if "images" in sa and "images" in sb:
            overlaps[f"{a}_{b}_images"] = len(sa["images"] & sb["images"])
    # Eval image overlap metadata only
    eval_files = ["data/processed/dev_300/dev_300.jsonl", "data/processed/val_selection/selection_300.jsonl", "data/processed/test_eval/test_clean.jsonl", "data/processed/test_eval/test_official.jsonl", "data/processed/chartqapro_holdout/holdout_300.jsonl"]
    train_images = ss["images"] | nn["images"]
    eval_overlaps = {}
    for p in eval_files:
        hashes = {r.get("image_sha256") for r in load(ROOT / p) if r.get("image_sha256")}
        eval_overlaps[p] = len(train_images & hashes)
    integrity = {
        "n": len(mixed), "expected": 3448, "by_source_group": dict(Counter(r["source_group"] for r in mixed)),
        "replaced_n_for_h_isolation": replaced_n,
        "by_source": dict(Counter(r["source"] for r in mixed)),
        "by_chart_type": dict(Counter(r["chart_type"] for r in mixed)),
        "by_operation": dict(Counter(r["operation"] for r in mixed if r["source_group"] == "S")),
        "has_process_label": dict(Counter(str(r["has_process_label"]) for r in mixed)),
        "overlaps": overlaps, "eval_image_overlaps": eval_overlaps,
        "max_input_tokens": max(r["input_tokens"] for r in mixed), "truncated": sum(1 for r in mixed if r["input_tokens"] > MAX_LEN),
        "smoke_n": len(smoke), "smoke_by_source_group": dict(Counter(r["source_group"] for r in smoke)),
        "hashes": {"mix_sha256": sha_file(OUT_MIX), "index_sha256": sha_file(OUT_INDEX), "smoke_sha256": sha_file(OUT_SMOKE)},
    }
    dist = {"S": summarize_tokens(S), "N": summarize_tokens(N), "all": summarize_tokens(mixed),
            "S_segment_totals": {"evidence_tokens": sum(r["evidence_tokens"] for r in S), "expression_tokens": sum(r["expression_tokens"] for r in S), "answer_tokens": sum(r["answer_tokens"] for r in S)},
            "S_segment_shares": {k: sum(r[k] for r in S) / sum(r["supervised_tokens"] for r in S) for k in ["evidence_tokens", "expression_tokens", "answer_tokens"]}}
    (OUT_INTEGRITY).write_text(json.dumps(integrity, ensure_ascii=False, indent=2))
    (OUT_DIST).write_text(json.dumps(dist, ensure_ascii=False, indent=2))
    print(json.dumps({"integrity": integrity, "dist": dist}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
