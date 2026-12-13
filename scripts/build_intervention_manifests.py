#!/usr/bin/env python3
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
ANNOTATIONS = DATA_ROOT / "processed" / "interventions" / "annotations_merged.csv"
DEV = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "interventions" / "manifests"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evidence_lines(evidence):
    lines = []
    for e in evidence:
        parts = [f"id={e.get('id')}"]
        for key in ["series", "category", "year", "value", "unit"]:
            if e.get(key) not in (None, ""):
                parts.append(f"{key}={e[key]}")
        lines.append("- " + "; ".join(parts))
    return "\n".join(lines)


def build_prompt(question, evidence, operation, expression, condition):
    text = (
        "The chart image and verified evidence relevant to the question are provided.\n\n"
        f"Verified evidence:\n{evidence}\n\n"
    )
    if condition == "I4":
        text += f"Verified operation: {operation}\nVerified expression: {expression}\n\n"
        text += (
            "Use the verified evidence and the verified expression to compute the answer. "
            "Give the final answer only.\n\n"
        )
    else:
        text += (
            "Use the chart and the verified evidence to answer. "
            "Give the final answer only.\n\n"
        )
    text += f"Question: {question}\nAnswer:"
    return text


def main():
    rows = list(csv.DictReader(open(ANNOTATIONS)))
    verified = [r for r in rows if r.get("verified_computation") == "yes"]
    dev = {r["id"]: r for r in (json.loads(line) for line in open(DEV) if line.strip())}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    for condition in ["I3", "I4"]:
        path = OUT_DIR / f"{condition.lower()}_manifest.jsonl"
        if path.exists():
            os.chmod(path, 0o644)
        with open(path, "w") as f:
            for r in verified:
                evidence = json.loads(r["evidence_json"])
                prompt = build_prompt(
                    r["question"],
                    evidence_lines(evidence),
                    r["operation"],
                    r["expression"],
                    condition,
                )
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "chart_id": dev[r["id"]]["chart_id"],
                            "image": dev[r["id"]]["image"],
                            "question": r["question"],
                            "answer": r["answer"],
                            "source": "human",
                            "chart_type": r["chart_type"],
                            "prompt": prompt,
                            "condition": condition,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        os.chmod(path, 0o444)
        files[condition] = {
            "path": str(path.relative_to(DATA_ROOT)),
            "sha256": sha256_file(path),
            "n": len(verified),
        }
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_intervention_manifests.py",
        "annotations": str(ANNOTATIONS.relative_to(DATA_ROOT)),
        "annotations_sha256": sha256_file(ANNOTATIONS),
        "dev_300": str(DEV.relative_to(DATA_ROOT)),
        "dev_300_sha256": sha256_file(DEV),
        "n_verified": len(verified),
        "files": files,
        "notes": [
            "I3 adds verified evidence only",
            "I4 adds verified operation and expression, not the computed result",
        ],
    }
    cfg = OUT_DIR / "manifest_config.json"
    if cfg.exists():
        os.chmod(cfg, 0o644)
    cfg.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print(json.dumps(config, ensure_ascii=False))


if __name__ == "__main__":
    main()
