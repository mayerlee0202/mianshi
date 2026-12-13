#!/usr/bin/env python3
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CANDIDATES = DATA_ROOT / "processed" / "interventions" / "i0_i4_candidates.jsonl"
DEV = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "interventions"
SEED = 20261209


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cand = [json.loads(line) for line in open(CANDIDATES) if line.strip()]
    dev = [json.loads(line) for line in open(DEV) if line.strip()]
    by_type = defaultdict(list)
    for r in dev:
        by_type[r["chart_type"]].append(r)

    rng = random.Random(SEED)
    out = []
    for r in cand:
        pool = [
            d
            for d in by_type[r["chart_type"]]
            if d["image_sha256"] != r.get("image_sha256")
            and d["chart_id"] != r["chart_id"]
        ]
        if not pool:
            raise SystemExit(f"no donor for {r['id']}")
        d = pool[rng.randrange(len(pool))]
        out.append(
            {
                "id": r["id"],
                "chart_id": r["chart_id"],
                "original_chart_id": r["chart_id"],
                "original_image": r["image"],
                "image": d["image"],
                "donor_chart_id": d["chart_id"],
                "donor_image_sha256": d["image_sha256"],
                "question": r["question"],
                "answer": r["answer"],
                "source": r["source"],
                "chart_type": r["chart_type"],
            }
        )

    path = OUT_DIR / "wrong_image_manifest.jsonl"
    if path.exists():
        os.chmod(path, 0o644)
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(path, 0o444)

    config = {
        "script": "scripts/build_wrong_image_manifest.py",
        "candidates": str(CANDIDATES.relative_to(DATA_ROOT)),
        "candidates_sha256": sha256_file(CANDIDATES),
        "dev_300": str(DEV.relative_to(DATA_ROOT)),
        "dev_300_sha256": sha256_file(DEV),
        "seed": SEED,
        "n": len(out),
        "donor_rule": "same chart type, different chart id and image sha, random with fixed seed",
        "by_source_type": {f"{s}|{t}": n for (s, t), n in Counter((r["source"], r["chart_type"]) for r in out).items()},
        "file": "wrong_image_manifest.jsonl",
        "sha256": sha256_file(path),
    }
    config_path = OUT_DIR / "wrong_image_config.json"
    if config_path.exists():
        os.chmod(config_path, 0o644)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print(json.dumps(config, ensure_ascii=False))


if __name__ == "__main__":
    main()
