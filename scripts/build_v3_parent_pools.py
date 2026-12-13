#!/usr/bin/env python3
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
E4_META = DATA_ROOT / "processed" / "sft_e4_large" / "e4_large_train_meta.jsonl"
OUT_DIR = Path("/mnt/hdd/lhy/mianshi/v3/manifests")
SEED = 42
S_PARENTS = 1000
H_PARENTS = 150
N_QUESTIONS = 1500
N_MAX_PER_PARENT = 2
CHART_TYPES = ["bar", "line", "pie"]
OPERATIONS = ["difference", "sum", "average", "ratio"]

TEMPLATES = {
    "difference": {
        "seen": [
            {"id": "diff_s1", "template": "What is the difference between {a} and {b} in {context}?"},
            {"id": "diff_s2", "template": "How much more is {a} than {b} in {context}?"},
        ],
        "unseen": [
            {"id": "diff_u1", "template": "What is the gap between {a} and {b} for {context}?"},
            {"id": "diff_u2", "template": "By how much does {a} exceed {b} in {context}?"},
        ],
    },
    "sum": {
        "seen": [
            {"id": "sum_s1", "template": "What is the sum of {a} and {b} in {context}?"},
            {"id": "sum_s2", "template": "What do {a} and {b} add up to in {context}?"},
        ],
        "unseen": [
            {"id": "sum_u1", "template": "What is the combined value of {a} and {b} in {context}?"},
            {"id": "sum_u2", "template": "If you add {a} and {b} in {context}, what is the total?"},
        ],
    },
    "average": {
        "seen": [
            {"id": "avg_s1", "template": "What is the average of {a} and {b} in {context}?"},
            {"id": "avg_s2", "template": "What is the mean of {a} and {b} in {context}?"},
        ],
        "unseen": [
            {"id": "avg_u1", "template": "What value lies halfway between {a} and {b} in {context}?"},
            {"id": "avg_u2", "template": "What is the midpoint value of {a} and {b} for {context}?"},
        ],
    },
    "ratio": {
        "seen": [
            {"id": "ratio_s1", "template": "What is the ratio of {a} to {b} in {context}?"},
            {"id": "ratio_s2", "template": "How many times is {a} compared with {b} in {context}?"},
        ],
        "unseen": [
            {"id": "ratio_u1", "template": "What is {a} divided by {b} in {context}?"},
            {"id": "ratio_u2", "template": "What is the quotient of {a} and {b} in {context}?"},
        ],
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_rng(tag):
    digest = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def parse_num(x):
    if x is None:
        return None
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None
    s = s.strip("%").replace(",", "")
    s = re.sub(r"[$€£¥]", "", s)
    s = re.sub(r"(?i)\s*(billion|million|thousand)$", "", s)
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*[GgMmBbKk]$", s)
    if m:
        s = m.group(1)
    try:
        return float(s)
    except ValueError:
        return None


def table_info(path):
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return None
    if df.shape[0] == 0 or df.shape[1] < 2 or df.shape[0] > 30 or df.shape[1] > 12:
        return None
    values = []
    for col in df.columns[1:]:
        for raw in df[col].tolist():
            v = parse_num(raw)
            if v is not None:
                values.append(v)
    if len(values) < 2:
        return None
    nonzero = [v for v in values if v != 0]
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "numeric_cells": len(values),
        "has_nonzero_pair": len(nonzero) >= 2,
        "table_sha256": sha256_file(path),
    }


def allocate(counts, total):
    raw = {k: v / sum(counts.values()) * total for k, v in counts.items()}
    base = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(base.values())
    order = sorted(raw, key=lambda k: (raw[k] - base[k], counts[k]), reverse=True)
    for k in order[:remainder]:
        base[k] += 1
    return base


def main():
    rows = [json.loads(line) for line in open(CLEAN_INDEX) if line.strip()]
    eval_shas = {
        r["image_sha256"]
        for r in rows
        if r.get("dataset") == "chartqa" and r.get("split") in ("val", "test") and r.get("image_sha256")
    }
    train = [
        r
        for r in rows
        if r.get("dataset") == "chartqa"
        and r.get("split") == "train"
        and r.get("usable")
        and r.get("image_sha256")
        and r["image_sha256"] not in eval_shas
    ]
    e4_shas = {
        r["image_sha256"]
        for r in (json.loads(line) for line in open(E4_META) if line.strip())
        if r.get("image_sha256")
    }

    by_parent = defaultdict(list)
    for r in train:
        by_parent[r["image_sha256"]].append(r)

    parent_info = {}
    for sha, rs in by_parent.items():
        rs_sorted = sorted(rs, key=lambda r: r["record_id"])
        r0 = rs_sorted[0]
        chart_id = r0["chart_id"]
        table_rel = str(Path("ChartQA") / "ChartQA Dataset" / "train" / "tables" / f"{chart_id}.csv")
        info = table_info(DATA_ROOT / table_rel)
        parent_info[sha] = {
            "parent_chart_id": sha,
            "image_sha256": sha,
            "image": r0["image"],
            "chart_id": chart_id,
            "chart_type": r0["chart_type"],
            "table_path": table_rel,
            "table": info,
            "n_questions": len(rs),
            "e4l600_training_image": sha in e4_shas,
        }

    eligible = {sha: p for sha, p in parent_info.items() if p["table"] is not None}
    by_type = defaultdict(list)
    for sha, p in eligible.items():
        by_type[p["chart_type"]].append(sha)

    h_pool = {
        ct: [
            sha
            for sha in shas
            if ct == "pie" or not parent_info[sha]["e4l600_training_image"]
        ]
        for ct, shas in by_type.items()
    }
    pie_n = min(10, len(h_pool.get("pie", [])))
    line_n = min(10, len(h_pool.get("line", [])))
    bar_n = H_PARENTS - pie_n - line_n
    h_alloc = {"bar": bar_n, "line": line_n, "pie": pie_n}
    for ct in CHART_TYPES:
        if len(h_pool.get(ct, [])) < h_alloc.get(ct, 0):
            raise SystemExit(f"H insufficient {ct}: {len(h_pool.get(ct, []))} < {h_alloc.get(ct, 0)}")
    h_selected = []
    for ct in CHART_TYPES:
        need = h_alloc.get(ct, 0)
        rng = make_rng(f"v3:H:{ct}")
        available = sorted(h_pool.get(ct, []))
        if len(available) < need:
            raise SystemExit(f"H insufficient {ct}: {len(available)} < {need}")
        if ct == "pie":
            clean_pie = [sha for sha in available if not parent_info[sha]["e4l600_training_image"]]
            overlap_pie = [sha for sha in available if parent_info[sha]["e4l600_training_image"]]
            picked_clean = clean_pie[: min(len(clean_pie), need)]
            remaining = need - len(picked_clean)
            if remaining > len(overlap_pie):
                raise SystemExit(f"H pie overlap insufficient: {len(overlap_pie)} < {remaining}")
            h_selected.extend(picked_clean + rng.sample(overlap_pie, remaining))
        else:
            h_selected.extend(rng.sample(available, need))

    h_set = set(h_selected)
    s_pool = {
        ct: [sha for sha in shas if sha not in h_set]
        for ct, shas in by_type.items()
    }
    s_counts = {ct: len(v) for ct, v in s_pool.items() if len(v) > 0}
    s_alloc = allocate(s_counts, S_PARENTS)
    s_selected = []
    for ct in CHART_TYPES:
        need = s_alloc.get(ct, 0)
        rng = make_rng(f"v3:S:{ct}")
        available = sorted(s_pool.get(ct, []))
        if len(available) < need:
            raise SystemExit(f"S insufficient {ct}: {len(available)} < {need}")
        s_selected.extend(rng.sample(available, need))

    s_set = set(s_selected)
    n_selected_records = []
    n_used_parents = set()
    n_parent_questions = defaultdict(list)
    candidate_parents = [
        sha
        for sha in by_parent
        if sha not in s_set and sha not in h_set
    ]
    rng = make_rng("v3:N")
    rng.shuffle(candidate_parents)
    for sha in candidate_parents:
        if len(n_selected_records) >= N_QUESTIONS:
            break
        rs = sorted(by_parent[sha], key=lambda r: r["record_id"])
        take = rs[:N_MAX_PER_PARENT]
        room = N_QUESTIONS - len(n_selected_records)
        take = take[:room]
        for r in take:
            n_selected_records.append(r)
            n_parent_questions[sha].append(r["record_id"])
        n_used_parents.add(sha)

    operations_by_parent = {}
    for sha, p in eligible.items():
        ops = ["difference", "sum", "average"]
        if p["table"]["has_nonzero_pair"]:
            ops.append("ratio")
        operations_by_parent[sha] = ops

    allocation = []
    for sha in sorted(s_set):
        p = parent_info[sha]
        allocation.append(
            {
                "parent_chart_id": sha,
                "pool": "S",
                "image": p["image"],
                "image_sha256": sha,
                "chart_id": p["chart_id"],
                "chart_type": p["chart_type"],
                "table_path": p["table_path"],
                "table_sha256": p["table"]["table_sha256"],
                "table_rows": p["table"]["rows"],
                "table_cols": p["table"]["cols"],
                "numeric_cells": p["table"]["numeric_cells"],
                "operations_feasible": operations_by_parent[sha],
                "e4l600_training_image": p["e4l600_training_image"],
            }
        )

    for i, sha in enumerate(sorted(h_set)):
        p = parent_info[sha]
        ops = operations_by_parent[sha]
        op = OPERATIONS[i % len(OPERATIONS)]
        if op not in ops:
            op = "difference"
        seen = TEMPLATES[op]["seen"][i % len(TEMPLATES[op]["seen"])]
        unseen = TEMPLATES[op]["unseen"][i % len(TEMPLATES[op]["unseen"])]
        allocation.append(
            {
                "parent_chart_id": sha,
                "pool": "H",
                "image": p["image"],
                "image_sha256": sha,
                "chart_id": p["chart_id"],
                "chart_type": p["chart_type"],
                "table_path": p["table_path"],
                "table_sha256": p["table"]["table_sha256"],
                "table_rows": p["table"]["rows"],
                "table_cols": p["table"]["cols"],
                "numeric_cells": p["table"]["numeric_cells"],
                "operations_feasible": ops,
                "e4l600_training_image": p["e4l600_training_image"],
                "h_clean_eligible": not p["e4l600_training_image"],
                "h_pair_id": f"H{i + 1:04d}",
                "h_operation": op,
                "h_seen_family_id": seen["id"],
                "h_unseen_family_id": unseen["id"],
            }
        )

    for sha in sorted(n_used_parents):
        p = parent_info[sha]
        allocation.append(
            {
                "parent_chart_id": sha,
                "pool": "N",
                "image": p["image"],
                "image_sha256": sha,
                "chart_id": p["chart_id"],
                "chart_type": p["chart_type"],
                "table_path": p["table_path"],
                "table_sha256": p["table"]["table_sha256"] if p["table"] else None,
                "natural_question_ids": n_parent_questions[sha],
                "e4l600_training_image": p["e4l600_training_image"],
            }
        )

    n_ids = {r["record_id"] for r in n_selected_records}
    natural_questions = [
        {
            "id": r["record_id"],
            "parent_chart_id": r["image_sha256"],
            "chart_id": r["chart_id"],
            "image": r["image"],
            "image_sha256": r["image_sha256"],
            "question": r["question"],
            "answer": r["answer"],
            "source": r["source"],
            "chart_type": r["chart_type"],
        }
        for r in sorted(n_selected_records, key=lambda x: x["record_id"])
    ]

    s_ids = {p["parent_chart_id"] for p in allocation if p["pool"] == "S"}
    h_ids = {p["parent_chart_id"] for p in allocation if p["pool"] == "H"}
    h_clean = [p for p in allocation if p["pool"] == "H" and p.get("h_clean_eligible")]
    h_clean_ids = {p["parent_chart_id"] for p in h_clean}
    n_ids_set = {p["parent_chart_id"] for p in allocation if p["pool"] == "N"}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "allocation": OUT_DIR / "parent_allocation.jsonl",
        "natural": OUT_DIR / "natural_questions.jsonl",
        "templates": OUT_DIR / "template_families.json",
    }
    for p in paths.values():
        if p.exists():
            os.chmod(p, 0o644)
    with open(paths["allocation"], "w") as f:
        for x in allocation:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(paths["natural"], "w") as f:
        for x in natural_questions:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    template_doc = {
        "version": "v3.0",
        "seen_allowed_in_training": True,
        "unseen_allowed_in_training": False,
        "operations": TEMPLATES,
    }
    paths["templates"].write_text(json.dumps(template_doc, ensure_ascii=False, indent=2))

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_v3_parent_pools.py",
        "seed": SEED,
        "clean_index_sha256": sha256_file(CLEAN_INDEX),
        "e4_meta_sha256": sha256_file(E4_META),
        "available_parents": len(parent_info),
        "synthesis_eligible_parents": len(eligible),
        "pools": {
            "S": {
                "parents": len(s_ids),
                "planned_questions": S_PARENTS * 2,
                "by_chart_type": dict(Counter(parent_info[p]["chart_type"] for p in s_ids)),
            },
            "H": {
                "parents": len(h_ids),
                "planned_questions": len(h_ids) * 2,
                "by_chart_type": dict(Counter(parent_info[p]["chart_type"] for p in h_ids)),
                "by_operation": dict(Counter(p["h_operation"] for p in allocation if p["pool"] == "H")),
                "clean_parents": len(h_clean_ids),
                "clean_planned_questions": len(h_clean_ids) * 2,
                "clean_by_chart_type": dict(Counter(parent_info[p]["chart_type"] for p in h_clean_ids)),
            },
            "N": {
                "parents": len(n_ids_set),
                "questions": len(natural_questions),
                "by_chart_type_questions": dict(Counter(x["chart_type"] for x in natural_questions)),
                "by_source_questions": dict(Counter(x["source"] for x in natural_questions)),
            },
        },
        "intersections": {
            "S_N": len(s_ids & n_ids_set),
            "S_H": len(s_ids & h_ids),
            "N_H": len(n_ids_set & h_ids),
        },
        "eval_image_overlap": {
            "S": len(s_ids & eval_shas),
            "N": len(n_ids_set & eval_shas),
            "H": len(h_ids & eval_shas),
        },
        "e4l600_training_overlap": {
            "S_parents": sum(1 for p in s_ids if parent_info[p]["e4l600_training_image"]),
            "N_parents": sum(1 for p in n_ids_set if parent_info[p]["e4l600_training_image"]),
            "H_parents": sum(1 for p in h_ids if parent_info[p]["e4l600_training_image"]),
            "H_clean_parents": sum(1 for p in h_clean_ids if parent_info[p]["e4l600_training_image"]),
        },
        "e4l600_synthetic_eval_eligible_full": not any(
            parent_info[p]["e4l600_training_image"] for p in h_ids
        ),
        "e4l600_synthetic_eval_eligible_clean": not any(
            parent_info[p]["e4l600_training_image"] for p in h_clean_ids
        ),
        "files": {
            "allocation": {
                "path": str(paths["allocation"]),
                "sha256": sha256_file(paths["allocation"]),
            },
            "natural": {
                "path": str(paths["natural"]),
                "sha256": sha256_file(paths["natural"]),
            },
            "templates": {
                "path": str(paths["templates"]),
                "sha256": sha256_file(paths["templates"]),
            },
        },
        "checks": {
            "S_parents_ok": len(s_ids) == S_PARENTS,
            "H_parents_ok": len(h_ids) == H_PARENTS,
            "N_questions_ok": len(natural_questions) == N_QUESTIONS,
            "pools_disjoint": not (s_ids & n_ids_set) and not (s_ids & h_ids) and not (n_ids_set & h_ids),
            "no_eval_overlap": not (s_ids & eval_shas) and not (n_ids_set & eval_shas) and not (h_ids & eval_shas),
        },
    }
    summary["passed"] = all(summary["checks"].values())
    summary_path = OUT_DIR / "pool_summary.json"
    if summary_path.exists():
        os.chmod(summary_path, 0o644)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    h_clean_path = OUT_DIR / "h_clean_allocation.jsonl"
    if h_clean_path.exists():
        os.chmod(h_clean_path, 0o644)
    with open(h_clean_path, "w") as f:
        for x in h_clean:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.chmod(h_clean_path, 0o444)
    summary["files"]["h_clean"] = {
        "path": str(h_clean_path),
        "sha256": sha256_file(h_clean_path),
    }
    checksum_path = OUT_DIR / "checksums.sha256"
    if checksum_path.exists():
        os.chmod(checksum_path, 0o644)
    checksum_path.write_text(
        "\n".join(
            f"{sha256_file(p)}  {p.name}"
            for p in [paths["allocation"], paths["natural"], paths["templates"], h_clean_path, summary_path]
        )
        + "\n"
    )
    for p in [paths["allocation"], paths["natural"], paths["templates"], h_clean_path, summary_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
