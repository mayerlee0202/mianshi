#!/usr/bin/env python3
import csv
import importlib.util
import json
import os
import random
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
V3 = Path("/mnt/hdd/lhy/mianshi/v3")
DEV = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
ANN = DATA_ROOT / "processed" / "interventions" / "annotations_merged.csv"
OUT_DIR = V3 / "diagnostics" / "d1_d2"
SEED = 42

PILOT = Path("/mnt/hdd/lhy/mianshi/scripts/build_v3_synthesis_pilot.py")
spec = importlib.util.spec_from_file_location("pilotgen", PILOT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def evidence_text(evidence):
    lines = []
    for e in evidence:
        parts = [f"id={e['id']}"]
        for k in ["series", "category", "year", "value", "unit"]:
            if e.get(k) not in (None, ""):
                parts.append(f"{k}={e[k]}")
        lines.append("- " + "; ".join(parts))
    return "\n".join(lines)


def prompt_d1(question, evidence, mode):
    if mode == "full_table":
        return (
            "The chart image and its complete underlying data table are provided. "
            "Answer the question using the chart. Give the final answer only.\n\n"
            f"Data table:\n{evidence}\n\nQuestion: {question}\nAnswer:"
        )
    if mode == "distractor":
        return (
            "The chart image and a candidate evidence list are provided. Some entries may be irrelevant. "
            "Use only the relevant evidence and the chart to answer. Give the final answer only.\n\n"
            f"Candidate evidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"
        )
    if mode == "wrong":
        return (
            "The chart image and a candidate evidence list are provided. "
            "Use them and the chart to answer. Give the final answer only.\n\n"
            f"Candidate evidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"
        )
    raise ValueError(mode)


def main():
    dev = {r["id"]: r for r in (json.loads(line) for line in open(DEV) if line.strip())}
    ann = {
        r["id"]: r
        for r in csv.DictReader(open(ANN))
        if r["verified_computation"] == "yes"
    }
    ids = sorted(ann)
    rng = random.Random(SEED)
    manifests = {
        "d1_full_table": [],
        "d1_d2": [],
        "d1_d4": [],
        "d1_d8": [],
        "d1_wrong": [],
        "d2_evidence": [],
        "d2_expression": [],
    }
    for qid in ids:
        r = dev[qid]
        a = ann[qid]
        evidence = json.loads(a["evidence_json"])
        table_path = DATA_ROOT / a["table_path"]
        table_text = table_path.read_text(errors="ignore").strip()
        base = {
            "base_id": qid,
            "chart_id": r["chart_id"],
            "image": r["image"],
            "question": r["question"],
            "answer": r["answer"],
            "source": r["source"],
            "chart_type": r["chart_type"],
        }
        manifests["d1_full_table"].append(
            {
                **base,
                "id": f"d1_full_{qid}",
                "condition": "d1_full_table",
                "prompt": prompt_d1(r["question"], table_text, "full_table"),
            }
        )
        cells = mod.read_cells(table_path) or []
        correct_values = {round(e["value"], 6) for e in evidence}
        donor_pool = [
            c
            for c in cells
            if round(c["value"], 6) not in correct_values
        ]
        for n in [2, 4, 8]:
            picked = rng.sample(donor_pool, min(n, len(donor_pool))) if donor_pool else []
            extra = []
            for i, c in enumerate(picked):
                extra.append(
                    {
                        "id": f"d{i + 1}",
                        "category": c["row"],
                        "series": c["col"],
                        "value": c["value"],
                        "unit": c["unit"],
                    }
                )
            combined = evidence + extra
            rng.shuffle(combined)
            manifests[f"d1_d{n}"].append(
                {
                    **base,
                    "id": f"d1_d{n}_{qid}",
                    "condition": f"d1_d{n}",
                    "prompt": prompt_d1(r["question"], evidence_text(combined), "distractor"),
                }
            )
        donor = rng.choice(donor_pool) if donor_pool else None
        wrong_evidence = [dict(e) for e in evidence]
        if donor:
            wrong_evidence[0] = {
                "id": "a",
                "category": evidence[0].get("category", ""),
                "series": evidence[0].get("series", ""),
                "value": donor["value"],
                "unit": donor["unit"],
            }
        manifests["d1_wrong"].append(
            {
                **base,
                "id": f"d1_wrong_{qid}",
                "condition": "d1_wrong",
                "prompt": prompt_d1(r["question"], evidence_text(wrong_evidence), "wrong"),
            }
        )
        manifests["d2_evidence"].append(
            {
                **base,
                "id": f"d2_ev_{qid}",
                "condition": "d2_evidence",
                "prompt": (
                    "Answer the question based on the chart. First list the relevant evidence, "
                    "then give the final answer. Use the format "
                    "<evidence>...</evidence><answer>...</answer>.\n\n"
                    f"Question: {r['question']}\nAnswer:"
                ),
            }
        )
        manifests["d2_expression"].append(
            {
                **base,
                "id": f"d2_ex_{qid}",
                "condition": "d2_expression",
                "prompt": (
                    "Answer the question based on the chart. First list the relevant evidence, "
                    "then a short expression using evidence ids, then the final answer. Use the format "
                    "<evidence>...</evidence><expression>...</expression><answer>...</answer>.\n\n"
                    f"Question: {r['question']}\nAnswer:"
                ),
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in manifests.items():
        p = OUT_DIR / f"{name}.jsonl"
        if p.exists():
            os.chmod(p, 0o644)
        with open(p, "w") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        os.chmod(p, 0o444)
        files[name] = {"path": str(p), "sha256": mod.sha256_file(p), "n": len(rows)}
    config = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_v3_d1_d2_manifests.py",
        "seed": SEED,
        "n_verified": len(ids),
        "files": files,
    }
    cfg = OUT_DIR / "manifest_config.json"
    cfg.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    os.chmod(cfg, 0o444)
    print(json.dumps(config, ensure_ascii=False))


if __name__ == "__main__":
    main()
