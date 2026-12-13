#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402

DEFAULT_SOURCE = ROOT / "data/processed/val_selection/selection_300.jsonl"


def load_source(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def load_candidates(args):
    if args.candidates:
        data = json.loads(Path(args.candidates).read_text())
        return [{"step": int(x["step"]), "path": str(x["path"])} for x in data]
    if args.pred_dir:
        out = []
        for p in sorted(Path(args.pred_dir).glob("*.jsonl")):
            m = re.search(r"(?:step|checkpoint[-_]?)(\d+)", p.stem)
            if m:
                out.append({"step": int(m.group(1)), "path": str(p)})
        return out
    raise SystemExit("provide --candidates or --pred-dir")


def eval_one(path, source, prompt):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    expected = set(source)
    if len(rows) != 300:
        raise ValueError(f"expected 300 predictions, got {len(rows)}")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != 300:
        raise ValueError("prediction IDs are not unique")
    if set(ids) != expected:
        missing = sorted(expected - set(ids))
        extra = sorted(set(ids) - expected)
        raise ValueError(f"ID set mismatch; missing={missing[:5]} extra={extra[:5]}")
    human = sum(1 for i in expected if source[i].get("source") == "human")
    augmented = sum(1 for i in expected if source[i].get("source") == "augmented")
    if human != 150 or augmented != 150:
        raise ValueError(f"source split mismatch: human={human} augmented={augmented}")
    total = 0
    human_total = 0
    answer = 0
    human_answer = 0
    fmt = 0
    missing = []
    for r in rows:
        sid = r.get("id")
        gold = source.get(sid)
        if gold is None:
            missing.append(sid)
            continue
        m = evaluate(r.get("raw_output") or "", gold, prompt=prompt)
        total += 1
        answer += int(m["answer_accuracy"])
        fmt += int(m["format_validity"])
        if gold.get("source") == "human" or r.get("source") == "human":
            human_total += 1
            human_answer += int(m["answer_accuracy"])
    return {
        "eligible": True,
        "n": total,
        "n_human": human_total,
        "n_augmented": total - human_total,
        "answer_accuracy": answer / total if total else None,
        "human_answer_accuracy": human_answer / human_total if human_total else None,
        "format_validity": fmt / total if total else None,
        "missing_ids": missing,
    }


def select_best(results):
    valid = [r for r in results if r.get("eligible")]
    valid.sort(key=lambda x: (-(x["answer_accuracy"] or -1), -(x["human_answer_accuracy"] or -1), x["step"]))
    return valid[0] if valid else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--pred-dir")
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--prompt", default="P0", choices=["P0", "P1", "P2"])
    ap.add_argument("--out", default=str(ROOT / "v4/reports/checkpoint_selection.json"))
    args = ap.parse_args()
    source = load_source(args.source)
    candidates = load_candidates(args)
    if not candidates:
        raise SystemExit("no candidates")
    results = []
    for c in candidates:
        try:
            m = eval_one(c["path"], source, args.prompt)
        except Exception as e:
            m = {"eligible": False, "error": str(e)}
        results.append({**c, **m})
    selected = select_best(results)
    report = {
        "source": str(args.source),
        "prompt": args.prompt,
        "candidates": results,
        "selected": selected,
        "selection_rule": "Overall Answer Accuracy desc; Human Accuracy desc; earlier step",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
