#!/usr/bin/env python3
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
SRC = DATA_ROOT / "processed" / "ChartQAPro" / "metadata_full.jsonl"
SEEN = DATA_ROOT / "processed" / "chartqapro_eval" / "sample_300.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "chartqapro_holdout"
SEED = 20261209
N_SAMPLES = 300


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_rng(tag):
    digest = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def allocate(counts, total):
    raw = {k: v / sum(counts.values()) * total for k, v in counts.items()}
    base = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(base.values())
    order = sorted(raw, key=lambda k: (raw[k] - base[k], counts[k]), reverse=True)
    for k in order[:remainder]:
        base[k] += 1
    return base


def main():
    rows = [json.loads(line) for line in open(SRC) if line.strip()]
    seen = [json.loads(line) for line in open(SEEN) if line.strip()]
    seen_shas = {r["image_sha256"] for r in seen}
    remaining = [r for r in rows if r["image_sha256"] not in seen_shas]
    by_type = defaultdict(list)
    for r in remaining:
        by_type[r["question_type"]].append(r)
    counts = {k: len(v) for k, v in by_type.items()}
    alloc = allocate(counts, N_SAMPLES)

    pools = defaultdict(lambda: defaultdict(list))
    for r in remaining:
        pools[r["question_type"]][r["image_sha256"]].append(r)

    used = set()
    selected = []
    strata = []
    for qt in sorted(alloc, key=lambda k: len(pools[k])):
        need = alloc[qt]
        available = [sha for sha in pools[qt] if sha not in used]
        rng = make_rng(f"holdout:{qt}")
        if len(available) < need:
            raise SystemExit(f"insufficient unique images for {qt}: {len(available)} < {need}")
        picked = rng.sample(sorted(available), need)
        for sha in picked:
            candidates = sorted(pools[qt][sha], key=lambda r: r["id"])
            r = candidates[rng.randrange(len(candidates))]
            selected.append(r)
            used.add(sha)
        strata.append(
            {
                "question_type": qt,
                "requested": need,
                "available_unique_images": len(available),
                "selected": len(picked),
            }
        )

    selected.sort(key=lambda r: (r["question_type"], r["id"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "holdout_300.jsonl"
    if path.exists():
        os.chmod(path, 0o644)
    with open(path, "w") as f:
        for r in selected:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "chart_id": r["chart_id"],
                        "image": r["image"],
                        "questions": r["questions"],
                        "answers": r["answers"],
                        "question_type": r["question_type"],
                        "year": r["year"],
                        "paragraph": r["paragraph"],
                        "image_sha256": r["image_sha256"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_external_holdout.py",
        "source": str(SRC.relative_to(DATA_ROOT)),
        "source_sha256": sha256_file(SRC),
        "seen_sample": str(SEEN.relative_to(DATA_ROOT)),
        "seen_sample_sha256": sha256_file(SEEN),
        "seed": SEED,
        "n_samples": len(selected),
        "question_type_counts": dict(Counter(r["question_type"] for r in selected)),
        "unique_images": len({r["image_sha256"] for r in selected}),
        "seen_images_excluded": len(seen_shas),
        "remaining_images": len({r["image_sha256"] for r in remaining}),
        "remaining_questions": len(remaining),
        "strata": strata,
        "frozen": True,
        "notes": [
            "external holdout; do not inspect until final model selection is complete",
            "all images appearing in the seen 300-chart sample are excluded",
            "one question per unique chart image",
        ],
    }
    config_path = OUT_DIR / "freeze_config.json"
    if config_path.exists():
        os.chmod(config_path, 0o644)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    checksum_path = OUT_DIR / "checksums.sha256"
    if checksum_path.exists():
        os.chmod(checksum_path, 0o644)
    checksum_path.write_text(
        f"{sha256_file(path)}  holdout_300.jsonl\n{sha256_file(config_path)}  freeze_config.json\n"
    )
    for p in [path, config_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps(config, ensure_ascii=False))


if __name__ == "__main__":
    main()
