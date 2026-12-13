#!/usr/bin/env python3
import csv
import json
from collections import Counter
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
ANNOTATIONS = DATA_ROOT / "processed" / "interventions" / "annotations_merged.csv"
OUT_DIR = DATA_ROOT / "processed" / "interventions" / "i3_i4_analysis_37"
RUNS = {
    "E0_I0": DATA_ROOT / "processed" / "runs" / "E0",
    "E0_I3": DATA_ROOT / "processed" / "runs" / "I3_E0_37",
    "E0_I4": DATA_ROOT / "processed" / "runs" / "I4_E0_37",
    "E4L600_I0": DATA_ROOT / "processed" / "runs" / "E4",
    "E4L600_I3": DATA_ROOT / "processed" / "runs" / "I3_E4L600_37",
    "E4L600_I4": DATA_ROOT / "processed" / "runs" / "I4_E4L600_37",
}


def load(path):
    return {r["id"]: r for r in (json.loads(line) for line in open(str(path) + "/predictions.jsonl"))}


def main():
    ann = {
        r["id"]: r
        for r in csv.DictReader(open(ANNOTATIONS))
        if r["verified_computation"] == "yes"
    }
    ids = list(ann)
    preds = {name: load(path) for name, path in RUNS.items()}

    def acc(d, subset=None):
        xs = [k for k in ids if subset is None or ann[k]["operation"] == subset]
        return {
            "n": len(xs),
            "correct": sum(d[k]["relaxed_correct"] for k in xs),
            "accuracy": sum(d[k]["relaxed_correct"] for k in xs) / len(xs),
        }

    summary = {}
    for name, d in preds.items():
        summary[name] = {
            "all": acc(d),
            "by_operation": {op: acc(d, op) for op in sorted({ann[k]["operation"] for k in ids})},
        }

    transitions = {}
    for model, i0, i3, i4 in [
        ("E0", "E0_I0", "E0_I3", "E0_I4"),
        ("E4L600", "E4L600_I0", "E4L600_I3", "E4L600_I4"),
    ]:
        for target, d in [("I3", preds[i3]), ("I4", preds[i4])]:
            c = Counter((preds[i0][k]["relaxed_correct"], d[k]["relaxed_correct"]) for k in ids)
            transitions[f"{model}_I0_to_{target}"] = {
                "both_correct": c[(True, True)],
                "correct_to_wrong": c[(True, False)],
                "wrong_to_correct": c[(False, True)],
                "both_wrong": c[(False, False)],
            }

    wrong_cases = {}
    for name in ["E0_I3", "E0_I4", "E4L600_I3", "E4L600_I4"]:
        wrong_cases[name] = [
            {
                "id": k,
                "operation": ann[k]["operation"],
                "gold": ann[k]["answer"],
                "prediction": preds[name][k]["parsed_answer"],
                "raw_head": (preds[name][k]["raw_output"] or "")[:200],
            }
            for k in ids
            if not preds[name][k]["relaxed_correct"]
        ]

    out = {
        "n": len(ids),
        "summary": summary,
        "transitions": transitions,
        "wrong_cases": wrong_cases,
        "notes": [
            "I3/I4 runs used max_new_tokens=512 and final-number parsing for E0 reasoning outputs",
            "E4L600 outputs short answers natively",
            "I0 is the existing dev_300 E0/E4L600 prediction subset",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: summary[k]["all"] for k in summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
