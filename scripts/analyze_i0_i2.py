#!/usr/bin/env python3
import json
from collections import Counter
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CANDIDATES = DATA_ROOT / "processed" / "interventions" / "i0_i4_candidates.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "interventions" / "i0_i2_analysis"


def load(p):
    return {r["id"]: r for r in (json.loads(line) for line in open(str(p) + "/predictions.jsonl"))}


def summarize(d, ids, cand, subset=None):
    xs = [k for k in ids if subset is None or cand[k]["category"] == subset]
    n = len(xs)
    return {
        "n": n,
        "accuracy": sum(d[k]["relaxed_correct"] for k in xs) / n if n else None,
        "correct": sum(d[k]["relaxed_correct"] for k in xs),
    }


def main():
    cand = {r["id"]: r for r in (json.loads(line) for line in open(CANDIDATES))}
    ids = list(cand)
    runs = {
        "E0_I0": DATA_ROOT / "processed" / "runs" / "E0",
        "E0_I1": DATA_ROOT / "processed" / "runs" / "I1_E0",
        "E0_I2": DATA_ROOT / "processed" / "runs" / "I2_E0",
        "E4L600_I0": DATA_ROOT / "processed" / "runs" / "E4",
        "E4L600_I1": DATA_ROOT / "processed" / "runs" / "I1_E4L600",
        "E4L600_I2": DATA_ROOT / "processed" / "runs" / "I2_E4L600",
    }
    preds = {name: load(path) for name, path in runs.items()}

    summary = {}
    for name, d in preds.items():
        entry = {
            "all": summarize(d, ids, cand),
            "computation_candidate": summarize(d, ids, cand, "computation_candidate"),
            "direct_control": summarize(d, ids, cand, "direct_control"),
            "by_chart_type": {},
        }
        for ct in sorted({cand[k]["chart_type"] for k in ids}):
            xs = [k for k in ids if cand[k]["chart_type"] == ct]
            entry["by_chart_type"][ct] = summarize(d, xs, cand)
        summary[name] = entry

    def tcount(a, b):
        c = Counter((int(a[k]["relaxed_correct"]), int(b[k]["relaxed_correct"])) for k in ids)
        return {f"{x}->{y}": n for (x, y), n in c.items()}

    transitions = {}
    for model, i0, i1, i2 in [
        ("E0", "E0_I0", "E0_I1", "E0_I2"),
        ("E4L600", "E4L600_I0", "E4L600_I1", "E4L600_I2"),
    ]:
        transitions[model] = {
            "I0_to_I1": tcount(preds[i0], preds[i1]),
            "I0_to_I2": tcount(preds[i0], preds[i2]),
        }

    comparisons = {}
    for model, i0 in [("E0", "E0_I0"), ("E4L600", "E4L600_I0")]:
        xs_comp = [k for k in ids if cand[k]["category"] == "computation_candidate"]
        xs_ctrl = [k for k in ids if cand[k]["category"] == "direct_control"]
        comparisons[model] = {
            "computation": {
                "I0": summarize(preds[i0], xs_comp, cand),
                "I1": summarize(preds[i0.replace("_I0", "_I1")], xs_comp, cand),
                "I2": summarize(preds[i0.replace("_I0", "_I2")], xs_comp, cand),
            },
            "control": {
                "I0": summarize(preds[i0], xs_ctrl, cand),
                "I1": summarize(preds[i0.replace("_I0", "_I1")], xs_ctrl, cand),
                "I2": summarize(preds[i0.replace("_I0", "_I2")], xs_ctrl, cand),
            },
        }

    out = {
        "n": len(ids),
        "runs": summary,
        "transitions": transitions,
        "comparisons": comparisons,
        "notes": [
            "I1 removes the image; I2 replaces it with a same-chart-type donor image",
            "computation_candidate is the broad 100-question candidate set; direct_control is 30 lookup questions",
            "E4L600_I0 uses existing dev_300 predictions, not a new run",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "summary.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: out["runs"][k]["all"] for k in out["runs"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
