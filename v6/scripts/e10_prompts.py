#!/usr/bin/env python3
"""Frozen prompt loaders for E10 evaluation protocols (Direct/P2 unchanged; P3 diagnostic)."""
import hashlib
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
P3_PATH = ROOT / "v6/prompts/P3.txt"
P2_PATH = ROOT / "v4/prompts/v3/P2.txt"
DIRECT_SUFFIX = "Answer the question using the chart."
P3_TEMPLATE = P3_PATH.read_text()
P2_TEMPLATE = P2_PATH.read_text()
assert "{question}" in P3_TEMPLATE and "{question}" in P2_TEMPLATE


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_direct_prompt(record):
    return f"{record['question']}\n{DIRECT_SUFFIX}"


def build_p2_prompt(record):
    return P2_TEMPLATE.replace("{question}", str(record["question"]))


def build_p3_prompt(record):
    return P3_TEMPLATE.replace("{question}", str(record["question"]))


def prompt_metadata():
    return {
        "direct": {"builder": "v6/scripts/e10_prompts.py::build_direct_prompt", "suffix": DIRECT_SUFFIX},
        "p2": {"path": "v4/prompts/v3/P2.txt", "sha256": sha256_file(P2_PATH), "builder": "v6/scripts/e10_prompts.py::build_p2_prompt"},
        "p3": {"path": "v6/prompts/P3.txt", "sha256": sha256_file(P3_PATH), "builder": "v6/scripts/e10_prompts.py::build_p3_prompt"},
    }
