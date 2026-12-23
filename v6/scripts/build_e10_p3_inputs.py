#!/usr/bin/env python3
"""Freeze P3 development-only diagnostic prompts/inputs and record prompt SHA256."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
sys.path.insert(0, str(ROOT / "v6/scripts"))
from e10_prompts import build_p3_prompt, prompt_metadata, sha256_file  # noqa: E402


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_records(dataset):
    if dataset == "dev300":
        return load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
    if dataset == "h_lookup":
        return load_jsonl(V6 / "manifests/h_lookup.jsonl")
    if dataset == "h_full":
        return load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
    raise ValueError(dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="p3", choices=["p3"])
    args = ap.parse_args()
    assert args.protocol == "p3"
    out_dir = V6 / "manifests/eval_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for ds in ["dev300", "h_lookup", "h_full"]:
        src = load_records(ds)
        rows = []
        for r in src:
            rows.append({
                "id": r["id"], "chart_id": r.get("chart_id", ""), "image": r.get("image", ""),
                "question": r.get("question", ""), "answer": r.get("answer", ""),
                "source": r.get("source", ""), "chart_type": r.get("chart_type", ""),
                "prompt": build_p3_prompt(r),
            })
        path = out_dir / f"{ds}_p3.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        records[ds] = {"path": str(path.relative_to(ROOT)), "n": len(rows), "sha256": sha256_file(path)}
    meta = prompt_metadata()
    p3_meta = meta["p3"]
    frozen = {
        "schema": "v6_e10_eval_protocol_frozen_v2",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "scope": "Direct and original P2 remain primary comparison protocols; P3 is a development-only supplementary planning diagnostic; no final test/holdout access.",
        "main_protocols": {
            "direct": {"status": "primary comparison", "builder": meta["direct"]["builder"], "suffix": meta["direct"]["suffix"], "prompt_for_model": "same for E9, E10-A, E10-B"},
            "p2": {"status": "primary structured comparison (original P2 preserved unchanged)", "path": meta["p2"]["path"], "sha256": meta["p2"]["sha256"], "builder": meta["p2"]["builder"], "prompt_for_model": "same for E9, E10-A, E10-B"},
        },
        "diagnostic_protocol": {
            "p3": {
                "status": "development-only supplementary planning diagnostic",
                "path": p3_meta["path"],
                "sha256": p3_meta["sha256"],
                "builder": p3_meta["builder"],
                "same_prompt_for_models": ["E9-432", "E10-A", "E10-B"],
                "required_tags_in_order": ["plan", "evidence", "expression", "answer"],
                "allowed_plan_labels": ["lookup", "calculate"],
                "no_calculation_rule": "use <plan>lookup</plan> and empty <expression></expression>",
                "calculation_rule": "use <plan>calculate</plan> and an arithmetic expression using evidence variable names",
                "prompt_text": Path(ROOT / p3_meta["path"]).read_text(),
                "predictions_generated_in_this_fix": False,
            }
        },
        "p3_eval_inputs": records,
        "note": "P3 prompt is frozen verbatim; prompt SHA256 is over exact file bytes. P3 manifests are frozen for future E9/E10-A/E10-B development evaluation; existing historical Direct/P2 predictions and scores remain untouched.",
    }
    cfg_dir = V6 / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "e10_eval_protocol_frozen.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    md = [
        "# E10 frozen evaluation protocol (v2)", "",
        f"Frozen at: {frozen['frozen_at']}", "",
        "**Scope:** Direct and original P2 remain the primary comparison protocols. P3 is a development-only supplementary planning-diagnostic protocol. No final test/holdout access. Existing historical E9/report results are preserved unchanged; corrected v2 metrics are recomputed from the same existing predictions.", "",
        "## Primary protocols (unchanged)", "",
        "| protocol | status | prompt | SHA256 |", "|---|---|---|---|",
        f"| Direct | primary comparison | `{meta['direct']['builder']}` (suffix: `{meta['direct']['suffix']}`) | n/a (native question + suffix) |",
        f"| P2 | primary structured comparison (original) | `{meta['p2']['path']}` / `{meta['p2']['builder']}` | `{meta['p2']['sha256']}` |", "",
        "Direct and P2 prompts are identical for E9, E10-A, and E10-B. No P2/Direct prompt or historical prediction was changed.", "",
        "## P3 diagnostic protocol (frozen)", "",
        f"- Prompt file: `{p3_meta['path']}`",
        f"- Prompt SHA256: `{p3_meta['sha256']}`",
        f"- Builder: `{p3_meta['builder']}`",
        "- Same P3 prompt for E9-432, E10-A, and E10-B; development sets only.",
        "- Required tags, in order: `<plan>lookup|calculate</plan>`, `<evidence>...</evidence>`, `<expression>...</expression>`, `<answer>...</answer>`.",
        "- If no calculation is needed: `<plan>lookup</plan>` and explicitly empty `<expression></expression>`.",
        "- If a calculation is needed: `<plan>calculate</plan>` and a legal arithmetic expression using evidence variable names.", "",
        "Frozen P3 template (verbatim):", "", "```text", frozen["diagnostic_protocol"]["p3"]["prompt_text"], "```", "",
        "Frozen P3 development inputs (no inference run in this fix):", "",
        "| dataset | n | path | SHA256 |", "|---|---:|---|---|",
    ]
    for ds, info in records.items():
        md.append(f"| {ds} | {info['n']} | `{info['path']}` | `{info['sha256']}` |")
    md += ["", "Machine record: `v6/configs/e10_eval_protocol_frozen.json`.", ""]
    (cfg_dir / "e10_eval_protocol_frozen.md").write_text("\n".join(md))
    print(json.dumps({"prompt_sha256": p3_meta["sha256"], "inputs": records, "protocol": str(cfg_dir / "e10_eval_protocol_frozen.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
