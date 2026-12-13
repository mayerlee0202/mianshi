#!/usr/bin/env python3
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
DEV = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "val_selection"
SEED = 20261209
ALLOC = {
    "human": {"bar": 87, "line": 50, "pie": 13},
    "augmented": {"bar": 116, "line": 30, "pie": 4},
}
CHART_TYPES = ["bar", "line", "pie"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_rng(tag):
    digest = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def main():
    rows = [json.loads(line) for line in open(CLEAN_INDEX) if line.strip()]
    dev = [json.loads(line) for line in open(DEV) if line.strip()]
    dev_shas = {r["image_sha256"] for r in dev}
    val = [
        r
        for r in rows
        if r["dataset"] == "chartqa"
        and r["split"] == "val"
        and r["usable"]
        and r["image_sha256"]
        and r["image_sha256"] not in dev_shas
    ]

    rows_by_source_type = defaultdict(lambda: defaultdict(list))
    for r in val:
        rows_by_source_type[r["source"]][r["chart_type"]].append(r)

    shas_by_source_type = {}
    for src in ["human", "augmented"]:
        shas_by_source_type[src] = {}
        for ct in CHART_TYPES:
            shas_by_source_type[src][ct] = {
                r["image_sha256"] for r in rows_by_source_type[src][ct]
            }

    human_only = {
        ct: shas_by_source_type["human"][ct] - shas_by_source_type["augmented"][ct]
        for ct in CHART_TYPES
    }
    aug_only = {
        ct: shas_by_source_type["augmented"][ct] - shas_by_source_type["human"][ct]
        for ct in CHART_TYPES
    }
    overlap = {
        ct: shas_by_source_type["human"][ct] & shas_by_source_type["augmented"][ct]
        for ct in CHART_TYPES
    }

    used = set()
    selected = []

    def take(shas, source, chart_type, need, tag):
        pool = sorted(shas - used)
        rng = make_rng(tag)
        if len(pool) < need:
            raise SystemExit(f"insufficient pool {tag}: {len(pool)} < {need}")
        picked = rng.sample(pool, need)
        for sha in picked:
            candidates = sorted(
                rows_by_source_type[source][chart_type],
                key=lambda r: r["record_id"],
            )
            candidates = [r for r in candidates if r["image_sha256"] == sha]
            r = candidates[rng.randrange(len(candidates))]
            selected.append(r)
            used.add(sha)

    take(human_only["bar"], "human", "bar", ALLOC["human"]["bar"], "sel:human:bar")
    take(human_only["pie"], "human", "pie", ALLOC["human"]["pie"], "sel:human:pie")
    take(human_only["line"], "human", "line", 47, "sel:human:line:only")
    take(overlap["line"], "human", "line", 3, "sel:human:line:overlap")
    take(overlap["pie"], "augmented", "pie", ALLOC["augmented"]["pie"], "sel:augmented:pie")
    take(aug_only["line"], "augmented", "line", 21, "sel:augmented:line:only")
    take(overlap["line"], "augmented", "line", 9, "sel:augmented:line:overlap")
    take(aug_only["bar"], "augmented", "bar", ALLOC["augmented"]["bar"], "sel:augmented:bar")

    selected.sort(
        key=lambda r: (
            ["human", "augmented"].index(r["source"]),
            CHART_TYPES.index(r["chart_type"]),
            r["record_id"],
        )
    )
    counts = Counter((r["source"], r["chart_type"]) for r in selected)
    unique_shas = len({r["image_sha256"] for r in selected})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "selection_300.jsonl"
    if path.exists():
        os.chmod(path, 0o644)
    with open(path, "w") as f:
        for r in selected:
            f.write(
                json.dumps(
                    {
                        "id": r["record_id"],
                        "chart_id": r["chart_id"],
                        "image": r["image"],
                        "question": r["question"],
                        "answer": r["answer"],
                        "source": r["source"],
                        "chart_type": r["chart_type"],
                        "image_sha256": r["image_sha256"],
                        "split": "val_selection",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_val_selection.py",
        "clean_index": str(CLEAN_INDEX.relative_to(DATA_ROOT)),
        "clean_index_sha256": sha256_file(CLEAN_INDEX),
        "dev_300": str(DEV.relative_to(DATA_ROOT)),
        "dev_300_sha256": sha256_file(DEV),
        "seed": SEED,
        "n_samples": len(selected),
        "by_source_type": {
            f"{s}|{t}": counts.get((s, t), 0) for s in ["human", "augmented"] for t in CHART_TYPES
        },
        "unique_images": unique_shas,
        "dev_overlap": len({r["image_sha256"] for r in selected} & dev_shas),
        "allocation": ALLOC,
        "pool_sizes": {
            "human_only": {ct: len(human_only[ct]) for ct in CHART_TYPES},
            "aug_only": {ct: len(aug_only[ct]) for ct in CHART_TYPES},
            "overlap": {ct: len(overlap[ct]) for ct in CHART_TYPES},
        },
        "notes": [
            "independent selection split; dev_300 images excluded",
            "one question per unique chart image",
            "pie quota limited by remaining val charts",
            "use for checkpoint selection only; final comparisons remain on dev_300",
        ],
        "frozen": True,
    }
    config_path = OUT_DIR / "freeze_config.json"
    if config_path.exists():
        os.chmod(config_path, 0o644)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    checksum_path = OUT_DIR / "checksums.sha256"
    if checksum_path.exists():
        os.chmod(checksum_path, 0o644)
    checksum_path.write_text(
        f"{sha256_file(path)}  selection_300.jsonl\n{sha256_file(config_path)}  freeze_config.json\n"
    )
    for p in [path, config_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps(config, ensure_ascii=False))


if __name__ == "__main__":
    main()
