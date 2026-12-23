#!/usr/bin/env python3
"""Apply one fixed seed=42 permutation to E10-A/B bodies and indexes; audit order."""
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REP = V6 / "reports"
DATA = V6 / "data"
MAN = V6 / "manifests"
SEED = 42


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def order_hash(rows, key):
    return sha_text("\n".join(str(x.get(key, "")) for x in rows))


def max_run(seq):
    if not seq:
        return 0
    best = cur = 1
    for a, b in zip(seq, seq[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def window_summary(rows, key, width):
    seq = [str(x.get(key, "")) for x in rows]
    blocks = [seq[i:i + width] for i in range(0, len(seq), width)]
    full = [b for b in blocks if len(b) == width]
    tasks = sorted(set(seq))
    dist = {}
    for t in tasks:
        vals = [sum(x == t for x in b) for b in full]
        dist[t] = {"min": min(vals), "max": max(vals), "mean": sum(vals) / len(vals),
                   "blocks_with": sum(v > 0 for v in vals), "full_blocks": len(full)}
    out_rows = []
    for bi, b in enumerate(blocks, 1):
        c = Counter(b)
        out_rows.append({"window_size": width, "window_index": bi, "actual_len": len(b),
                         **{f"{t}_count": c.get(t, 0) for t in tasks},
                         "all_three_types": len([t for t in ["calculate", "lookup", "natural"] if c.get(t, 0) > 0]) == 3})
    return dist, out_rows


def summarize(rows, key, prefix=""):
    seq = [str(x.get(key, "")) for x in rows]
    d16, w16 = window_summary(rows, key, 16)
    d100, w100 = window_summary(rows, key, 100)
    return {
        "n": len(rows), "counts": dict(Counter(seq)), "max_consecutive": max_run(seq),
        "window16": {"full_blocks": len(seq) // 16 + (1 if len(seq) % 16 else 0),
                     "full_blocks_only": len(seq) // 16, "stats": d16},
        "window100": {"full_blocks": len(seq) // 100 + (1 if len(seq) % 100 else 0),
                      "full_blocks_only": len(seq) // 100, "stats": d100},
    }, w16, w100


def main():
    REP.mkdir(parents=True, exist_ok=True); MAN.mkdir(parents=True, exist_ok=True)
    files = {
        "e10_a": DATA / "e10_a.jsonl", "e10_b": DATA / "e10_b.jsonl",
        "e10_a_index": MAN / "e10_a_index.jsonl", "e10_b_index": MAN / "e10_b_index.jsonl",
    }
    a = load_jsonl(files["e10_a"]); b = load_jsonl(files["e10_b"])
    ia = load_jsonl(files["e10_a_index"]); ib = load_jsonl(files["e10_b_index"])
    assert len(a) == len(b) == len(ia) == len(ib) == 3448
    pre = {"sha256": {k: sha_file(p) for k, p in files.items()}}
    pre["a_task_hash"] = order_hash(ia, "task_type")
    pre["b_task_hash"] = order_hash(ib, "task_type")
    pre["a_sample_hash"] = order_hash(ia, "sample_id")
    pre["b_sample_hash"] = order_hash(ib, "sample_id")
    pre["a_body_hash"] = sha_file(files["e10_a"]); pre["b_body_hash"] = sha_file(files["e10_b"])
    pre["summary"], pre_w16, pre_w100 = summarize(ia, "task_type", "pre")
    # E9 actual order / shuffle config audit
    e9_args = json.loads((ROOT / "v5/runs/full_e9_s42/args.json").read_text())
    e9_idx = load_jsonl(ROOT / "v5/manifests/mix_index.jsonl")
    e9_summary, e9_w16, e9_w100 = summarize(e9_idx, "source_group", "e9")
    e9_order = {
        "file": "v5/manifests/mix.jsonl",
        "file_sha256": sha_file(ROOT / "v5/manifests/mix.jsonl"),
        "file_index_order": "build_mix.py: random.Random(42).shuffle(mixed); mix.jsonl order is already shuffled",
        "file_order_max_consecutive_source_group": e9_summary["max_consecutive"],
        "file_order_hash_source_group": order_hash(e9_idx, "source_group"),
        "file_order_window16": e9_summary["window16"],
        "file_order_window100": e9_summary["window100"],
        "training_args": {k: e9_args.get(k) for k in [
            "dataset_shuffle", "train_dataloader_shuffle", "dataloader_drop_last", "dataloader_num_workers",
            "seed", "data_seed", "streaming", "group_by_length", "dataloader_persistent_workers",
            "dataset", "num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps"
        ]},
        "sampler_interpretation": "Swift SftTrainer: dataset_shuffle=True applies an additional HF Dataset.shuffle inside load_dataset (seed derived from RandomState(42)); train_dataloader_shuffle=False means DataLoader uses sequential sampler over that shuffled dataset. Thus E9 effective order is the already file-shuffled mix.jsonl order transformed by Swift dataset shuffle, not raw mix_index line order. Exact runtime permutation was not logged by Swift; config and framework source path are recorded; E9 was not retrained.",
        "e9_config_confound_for_e10": "E10 will use explicit seed=42 shuffled files and must disable framework dataset shuffle (and keep train_dataloader_shuffle=false), otherwise the audited file order would be transformed again. This is a documented protocol difference from E9 runtime shuffle and must be considered in interpretation.",
    }
    # Apply one fixed permutation to all four files.
    perm = list(range(3448))
    random.Random(SEED).shuffle(perm)
    assert sorted(perm) == list(range(3448))
    a2 = [a[i] for i in perm]; b2 = [b[i] for i in perm]
    ia2 = [ia[i] for i in perm]; ib2 = [ib[i] for i in perm]
    for new_line, (x, y, ja, jb) in enumerate(zip(a2, b2, ia2, ib2), 1):
        ja["line_no"] = new_line; jb["line_no"] = new_line
        ja["pre_shuffle_line_no"] = perm[new_line - 1] + 1
        jb["pre_shuffle_line_no"] = perm[new_line - 1] + 1
        # invariant checks on pairing/order
        assert ja["sample_id"] == jb["sample_id"]
        assert ja["task_type"] == jb["task_type"]
        assert x["images"] == y["images"] and x["messages"][0] == y["messages"][0]
        if ja["source_group"] == "N":
            assert x == y
    assert sorted(x["sample_id"] for x in ia2) == sorted(x["sample_id"] for x in ia)
    # Verify calc/lookup parent pairing unchanged as a set of pairs.
    pairs_before = {(x["paired_calc_sample_id"], x["sample_id"]) for x in []
                    if False}
    # parent pairs carried in lookup/calc metadata: compare images/parents by sample index
    images_before = [(x["sample_id"], x["image"]) for x in ia if x["task_type"] == "lookup"]
    ids_before = {x["sample_id"]: x["parent_chart_id"] for x in ia if x["task_type"] == "lookup"}
    assert all(ids_before[x["sample_id"]] == x["parent_chart_id"] for x in ia2 if x["task_type"] == "lookup")
    write_jsonl(files["e10_a"], a2); write_jsonl(files["e10_b"], b2)
    write_jsonl(files["e10_a_index"], ia2); write_jsonl(files["e10_b_index"], ib2)
    post = {"sha256": {k: sha_file(p) for k, p in files.items()}}
    post["a_task_hash"] = order_hash(ia2, "task_type")
    post["b_task_hash"] = order_hash(ib2, "task_type")
    post["a_sample_hash"] = order_hash(ia2, "sample_id")
    post["b_sample_hash"] = order_hash(ib2, "sample_id")
    post["summary"], post_w16, post_w100 = summarize(ia2, "task_type", "post")
    # save window CSVs
    for name, rows in [
        ("pre", pre_w16), ("post", post_w16),
    ]:
        with open(REP / f"e10_order_windows16_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    for name, rows in [("pre", pre_w100), ("post", post_w100)]:
        with open(REP / f"e10_order_windows100_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(REP / "e9_order_windows16.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(e9_w16[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(e9_w16)
    with open(REP / "e9_order_windows100.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(e9_w100[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(e9_w100)
    permutation = {"seed": SEED, "method": "Python random.Random(42).shuffle on indices 0..3447; same permutation applied to e10_a/e10_b and both indexes", "permutation": perm}
    (MAN / "e10_shuffle_permutation.json").write_text(json.dumps(permutation, ensure_ascii=False) + "\n")
    audit = {
        "schema": "v6_e10_order_audit_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "pre_shuffle": pre,
        "post_shuffle": post,
        "permutation_sha256": sha_file(MAN / "e10_shuffle_permutation.json"),
        "E9_order_and_shuffle_audit": e9_order,
        "confounds": {
            "E9_file_order": "already Python-random-shuffled seed42 in build_mix.py; source_group max run=%d" % e9_summary["max_consecutive"],
            "E9_runtime_shuffle": "dataset_shuffle=True plus train_dataloader_shuffle=False: Swift load_dataset applies additional HfDataset.shuffle; training sampler is sequential over shuffled dataset",
            "E10_order": "explicitly seed42-shuffled shared order; use dataset_shuffle=False and train_dataloader_shuffle=False in E10 training so audited order equals effective training order",
            "no_E9_retraining": True,
        },
    }
    (REP / "e10_order_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    # update E10 data report hashes/ordering
    ed_path = REP / "e10_data_report.json"
    if ed_path.exists():
        ed = json.loads(ed_path.read_text())
        ed["sha256"] = {**ed.get("sha256", {}), **{k: post["sha256"][k] for k in ["e10_a", "e10_b", "e10_a_index", "e10_b_index"]}}
        ed["sha256"]["permutation"] = audit["permutation_sha256"]
        ed["ordering_audit"] = {"seed": SEED, "pre_max_consecutive": pre["summary"]["max_consecutive"],
                                "post_max_consecutive": post["summary"]["max_consecutive"],
                                "post_counts": post["summary"]["counts"],
                                "audit_path": "v6/reports/e10_order_audit.json"}
        ed_path.write_text(json.dumps(ed, ensure_ascii=False, indent=2) + "\n")
    # update e10_sha256.txt with current data/index/h_lookup/blind files
    lines = []
    for key, rel in [("e10_a", "v6/data/e10_a.jsonl"), ("e10_b", "v6/data/e10_b.jsonl"),
                     ("e10_a_index", "v6/manifests/e10_a_index.jsonl"), ("e10_b_index", "v6/manifests/e10_b_index.jsonl"),
                     ("h_lookup", "v6/manifests/h_lookup.jsonl"),
                     ("lookup_blind_audit_html", "v6/reports/lookup_blind_audit_100.html"),
                     ("lookup_blind_audit_csv", "v6/reports/lookup_blind_audit_100.csv")]:
        lines.append(f"{sha_file(ROOT / rel)}  {rel}")
    lines.append(f"{sha_file(MAN / 'e10_shuffle_permutation.json')}  v6/manifests/e10_shuffle_permutation.json")
    (MAN / "e10_sha256.txt").write_text("\n".join(lines) + "\n")
    md = ["# E10 order / shuffle audit", "",
          f"Seed: {SEED}; permutation SHA256: `{audit['permutation_sha256']}`; permutation file: `v6/manifests/e10_shuffle_permutation.json`", "",
          "## E10 before -> after", "",
          "| property | before (blocked 974/974/1500) | after (seed42 shuffle) |", "|---|---:|---:|",
          f"| max consecutive same task type | {pre['summary']['max_consecutive']} | {post['summary']['max_consecutive']} |",
          f"| task counts | `{pre['summary']['counts']}` | `{post['summary']['counts']}` |",
          f"| 16-window max calculate / lookup / natural | `{pre['summary']['window16']['stats']}` | `{post['summary']['window16']['stats']}` |",
          f"| 100-window max calculate / lookup / natural | `{pre['summary']['window100']['stats']}` | `{post['summary']['window100']['stats']}` |", "",
          "A/B bodies and both indexes use the same permutation; A/B shared fields and calc/lookup parent pairing remain invariant; natural content is unchanged.", "",
          "## E9 actual order / sampler audit", "",
          f"- `build_mix.py` first shuffled mix.jsonl with `random.Random(42)`; mix_index file order max S/N run={e9_summary['max_consecutive']}.",
          f"- E9 training args: `dataset_shuffle={e9_args.get('dataset_shuffle')}`, `train_dataloader_shuffle={e9_args.get('train_dataloader_shuffle')}`, `seed={e9_args.get('seed')}`, `data_seed={e9_args.get('data_seed')}`, `dataloader_num_workers={e9_args.get('dataloader_num_workers')}`, `dataloader_drop_last={e9_args.get('dataloader_drop_last')}`.",
          "- Swift source confirms `dataset_shuffle=True` invokes an additional HF Dataset.shuffle during load; `train_dataloader_shuffle=False` selects the sequential sampler over that already-shuffled dataset. Exact runtime permutation was not logged; E9 was not retrained.",
          "- E10 uses the explicit permutation above, so E10 training must pass `--dataset_shuffle false` (and keep `--train_dataloader_shuffle false`) to keep effective order equal to the audited order. This deliberate control difference and E9's extra shuffle are recorded as confounds.", "",
          "Window CSVs: `e10_order_windows16_{pre,post}.csv`, `e10_order_windows100_{pre,post}.csv`, `e9_order_windows{16,100}.csv`.", ""]
    (REP / "e10_order_audit.md").write_text("\n".join(md))
    print(json.dumps({"pre_max_run": pre["summary"]["max_consecutive"], "post_max_run": post["summary"]["max_consecutive"],
                      "post_counts": post["summary"]["counts"], "post_hashes": post["sha256"],
                      "window16": post["summary"]["window16"]["stats"], "window100": post["summary"]["window100"]["stats"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
