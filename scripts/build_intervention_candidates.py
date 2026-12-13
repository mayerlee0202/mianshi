#!/usr/bin/env python3
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
DEV = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
E0 = DATA_ROOT / "processed" / "runs" / "E0" / "predictions.jsonl"
FLAGS = DATA_ROOT / "processed" / "dev_quality" / "dev300_quality_flags.csv"
OUT_DIR = DATA_ROOT / "processed" / "interventions"
SEED = 20261209
COMPUTE_RE = re.compile(
    r"difference|more than|less than|greater|higher|lower|compared|ratio|average|mean|sum|total|"
    r"percent|percentage|share|proportion|fraction|increase|decrease|change|times|per capita|rate",
    re.IGNORECASE,
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    dev = [json.loads(line) for line in open(DEV) if line.strip()]
    e0 = {r["id"]: r for r in (json.loads(line) for line in open(E0))}
    flags = {r["id"]: r for r in csv.DictReader(open(FLAGS))}

    human = [r for r in dev if r["source"] == "human"]
    comp = []
    controls = []
    for r in human:
        f = flags.get(r["id"], {})
        flag_list = f.get("flags", "").split(";")
        non_direct = "non_direct_lookup" in flag_list
        compute_kw = bool(COMPUTE_RE.search(r["question"]))
        pred = e0[r["id"]]
        item = {
            "id": r["id"],
            "chart_id": r["chart_id"],
            "source": r["source"],
            "chart_type": r["chart_type"],
            "question": r["question"],
            "answer": r["answer"],
            "image": r["image"],
            "table_path": str(Path("ChartQA") / "ChartQA Dataset" / "val" / "tables" / f"{r['chart_id']}.csv"),
            "e0_prediction": pred["parsed_answer"],
            "e0_raw": pred["raw_output"],
            "e0_correct": bool(pred["relaxed_correct"]),
            "non_direct_lookup": non_direct,
            "compute_keyword": compute_kw,
        }
        if non_direct or compute_kw:
            item["category"] = "computation_candidate"
            item["reason"] = (
                "non_direct_lookup+compute_keyword"
                if non_direct and compute_kw
                else "non_direct_lookup"
                if non_direct
                else "compute_keyword"
            )
            comp.append(item)
        else:
            item["category"] = "direct_control"
            item["reason"] = "direct_lookup"
            controls.append(item)

    comp.sort(key=lambda x: x["id"])
    controls.sort(key=lambda x: x["id"])
    rng = random.Random(SEED)
    incorrect = [x for x in controls if not x["e0_correct"]]
    correct = [x for x in controls if x["e0_correct"]]
    picked_controls = incorrect + rng.sample(correct, min(21, len(correct)))
    picked_controls.sort(key=lambda x: x["id"])

    selected = comp + picked_controls
    selected.sort(key=lambda x: (x["category"], x["id"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates_path = OUT_DIR / "i0_i4_candidates.jsonl"
    template_jsonl = OUT_DIR / "annotation_template.jsonl"
    template_csv = OUT_DIR / "annotation_template.csv"
    config_path = OUT_DIR / "selection_config.json"
    checksum_path = OUT_DIR / "checksums.sha256"
    for p in [candidates_path, template_jsonl, template_csv, config_path, checksum_path]:
        if p.exists():
            os.chmod(p, 0o644)

    with open(candidates_path, "w") as f:
        for x in selected:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    template_fields = [
        "id",
        "category",
        "reason",
        "e0_correct",
        "chart_type",
        "question",
        "answer",
        "e0_prediction",
        "table_path",
        "table_text",
        "verified_computation",
        "evidence_json",
        "operation",
        "expression",
        "notes",
    ]
    with open(template_jsonl, "w") as f, open(template_csv, "w", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=template_fields)
        w.writeheader()
        for x in selected:
            table_path = DATA_ROOT / x["table_path"]
            try:
                table_text = table_path.read_text(errors="ignore").strip()
            except Exception:
                table_text = ""
            row = {
                "id": x["id"],
                "category": x["category"],
                "reason": x["reason"],
                "e0_correct": x["e0_correct"],
                "chart_type": x["chart_type"],
                "question": x["question"],
                "answer": x["answer"],
                "e0_prediction": x["e0_prediction"],
                "table_path": x["table_path"],
                "table_text": table_text,
                "verified_computation": "",
                "evidence_json": "",
                "operation": "",
                "expression": "",
                "notes": "",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            w.writerow(row)

    cat_counts = Counter(x["category"] for x in selected)
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_intervention_candidates.py",
        "dev_300": str(DEV.relative_to(DATA_ROOT)),
        "dev_300_sha256": sha256_file(DEV),
        "e0_predictions": str(E0.relative_to(DATA_ROOT)),
        "e0_sha256": sha256_file(E0),
        "flags": str(FLAGS.relative_to(DATA_ROOT)),
        "flags_sha256": sha256_file(FLAGS),
        "seed": SEED,
        "n_selected": len(selected),
        "by_category": dict(cat_counts),
        "computation_candidates": {
            "n": len(comp),
            "correct": sum(1 for x in comp if x["e0_correct"]),
            "incorrect": sum(1 for x in comp if not x["e0_correct"]),
            "by_reason": dict(Counter(x["reason"] for x in comp)),
        },
        "direct_controls": {
            "n": len(picked_controls),
            "correct": sum(1 for x in picked_controls if x["e0_correct"]),
            "incorrect": sum(1 for x in picked_controls if not x["e0_correct"]),
        },
        "notes": [
            "computation_candidate includes all 67 non_direct_lookup human questions plus 31 direct questions with compute keywords",
            "manual verification must set verified_computation and fill evidence/operation/expression",
            "controls are direct lookup questions, all 9 incorrect plus 21 correct",
            "I3/I4 only apply to verified computation rows",
        ],
        "files": {
            "candidates": "i0_i4_candidates.jsonl",
            "annotation_jsonl": "annotation_template.jsonl",
            "annotation_csv": "annotation_template.csv",
        },
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    checksum_path.write_text(
        "\n".join(
            f"{sha256_file(p)}  {p.name}"
            for p in [candidates_path, template_jsonl, template_csv, config_path]
        )
        + "\n"
    )
    for p in [candidates_path, config_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps(config, ensure_ascii=False))


if __name__ == "__main__":
    main()
