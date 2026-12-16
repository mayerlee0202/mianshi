#!/usr/bin/env python3
"""Build the frozen D6.2 counterfactual evaluation manifest and protocol."""
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
DATA_ROOT = ROOT / "data"
FROZEN_COMMIT = "e9f2cc5"
EXPECTED_P2_SHA = "33cb97b9f76adc69b17041f1274f8db46a9c1b83c95a61e58373f67493fe3e23"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    assert head == FROZEN_COMMIT, f"HEAD is {head}, expected frozen {FROZEN_COMMIT}"
    tracked_dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip()
    assert not tracked_dirty, f"tracked working tree is dirty before D6.2 freeze:\n{tracked_dirty}"

    manifest_path = D6 / "counterfactual_manifest.jsonl"
    manifest = [json.loads(l) for l in open(manifest_path) if l.strip()]
    assert len(manifest) == 40 and len({r["pair_id"] for r in manifest}) == 40
    assert {op: sum(r["operation"] == op for r in manifest) for op in ["sum", "difference", "average", "ratio"]} == {
        "sum": 10, "difference": 10, "average": 10, "ratio": 10
    }
    audit = json.loads((D6 / "counterfactual_audit.json").read_text())
    assert audit.get("all_pass") is True

    p2_path = ROOT / "v4/prompts/v3/P2.txt"
    p2_template = p2_path.read_text()
    p2_sha = sha256_file(p2_path)
    assert p2_sha == EXPECTED_P2_SHA, (p2_sha, EXPECTED_P2_SHA)
    assert "{question}" in p2_template

    models = [
        {
            "name": "E7-150", "key": "e7_150",
            "adapter": "v4/runs/full_E7_s42/checkpoint-150",
            "adapter_sha256": "a19f871a80ac48235c0394f34bb28e0787501d45bb36860ea280e192cad30718",
            "checkpoint_step": 150, "selection_reference": "v4/reports/selection_subset_E7.json",
        },
        {
            "name": "Mix", "key": "mix",
            "adapter": "v5/runs/full_mix_s42/checkpoint-432",
            "adapter_sha256": "f2829d1e41a19f93146e0746f03202e4daee22821e716fe96b5d15db2476db0f",
            "checkpoint_step": 432, "selection_reference": "v5/reports/d4/eval_manifest.json",
        },
        {
            "name": "E8", "key": "e8",
            "adapter": "v5/runs/full_e8_s42/checkpoint-432",
            "adapter_sha256": "828c0ecd101a36aad12daf74d1f902083e3010272274f41fff9250b85d13c50d",
            "checkpoint_step": 432, "selection_reference": "v5/reports/d4/eval_manifest.json",
        },
        {
            "name": "E9-432", "key": "e9_432",
            "adapter": "v5/runs/full_e9_s42/checkpoint-432",
            "adapter_sha256": "0037e21b2b1e6b1f29b174db78ae8e9340198a6cfc8c08534d9422aada767449",
            "checkpoint_step": 432, "selection_reference": "v5/reports/e9/eval/evaluation_integrity.json",
        },
    ]
    adapter_checks = []
    for m in models:
        ad = ROOT / m["adapter"]
        adapter_file = ad / "adapter_model.safetensors"
        config_file = ad / "adapter_config.json"
        assert adapter_file.is_file() and config_file.is_file(), f"missing adapter: {ad}"
        actual_sha = sha256_file(adapter_file)
        assert actual_sha == m["adapter_sha256"], (m["name"], actual_sha, m["adapter_sha256"])
        cfg = json.loads(config_file.read_text())
        assert cfg.get("base_model_name_or_path") == str(ROOT / "qwen/Qwen3-VL-2B-Instruct")
        adapter_checks.append({
            "name": m["name"], "key": m["key"], "adapter": m["adapter"],
            "adapter_model_sha256": actual_sha, "adapter_config_sha256": sha256_file(config_file),
            "adapter_exists": True, "sha256_matches_frozen": True,
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        })

    eval_rows = []
    for r in manifest:
        for variant in ["original", "counterfactual"]:
            img_rel = r[f"{variant}_image"]
            answer = r[f"{variant}_answer"]
            prompt = p2_template.replace("{question}", r["question"])
            assert prompt == r["question"] + p2_template[len("{question}"):]
            assert str(answer) not in prompt
            eval_rows.append({
                "id": f"{r['pair_id']}__{variant}",
                "pair_id": r["pair_id"],
                "variant": variant,
                "chart_id": r["parent_chart_id"],
                "image": "../" + img_rel,
                "image_sha256": sha256_file(DATA_ROOT / ("../" + img_rel)),
                "question": r["question"],
                "answer": answer,
                "source": f"d6_counterfactual_{variant}",
                "chart_type": "bar",
                "operation": r["operation"],
                "prompt": prompt,
            })
    eval_manifest = D6 / "d62_eval_manifest.jsonl"
    with open(eval_manifest, "w") as f:
        for x in eval_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    assert len(eval_rows) == 80
    assert len({r["id"] for r in eval_rows}) == 80
    assert len({r["image_sha256"] for r in eval_rows}) == 80
    assert sum(r["variant"] == "original" for r in eval_rows) == 40
    assert sum(r["variant"] == "counterfactual" for r in eval_rows) == 40
    assert all((DATA_ROOT / r["image"]).is_file() for r in eval_rows)
    assert all(r["prompt"].startswith(r["question"] + "\n") for r in eval_rows)
    assert all("Data table" not in r["prompt"] and "<table>" not in r["prompt"] for r in eval_rows)

    protocol = {
        "schema": "v5_d6_2_protocol_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "frozen_commit": FROZEN_COMMIT,
        "counterfactual_manifest": "v5/d6/counterfactual_manifest.jsonl",
        "counterfactual_manifest_sha256": sha256_file(manifest_path),
        "counterfactual_audit_sha256": sha256_file(D6 / "counterfactual_audit.json"),
        "eval_manifest": "v5/d6/d62_eval_manifest.jsonl",
        "eval_manifest_sha256": sha256_file(eval_manifest),
        "pairs": {"n": 40, "operations": {"sum": 10, "difference": 10, "average": 10, "ratio": 10}},
        "evaluation_records": {"n": 80, "original": 40, "counterfactual": 40, "inferences": 320},
        "models": [{k: v for k, v in m.items() if k != "adapter_sha256"} for m in models],
        "adapter_checks": adapter_checks,
        "prompt": {
            "name": "P2", "path": "v4/prompts/v3/P2.txt", "sha256": p2_sha,
            "template": p2_template, "record_prompt": True,
            "model_input_fields": ["image", "prompt"],
            "forbidden_model_inputs": ["gold", "answer", "table", "evidence values", "operands list", "standard answer"],
        },
        "inference": {
            "script": "scripts/run_inference.py",
            "prompt": "P2", "decoding": "greedy", "do_sample": False,
            "max_new_tokens": 512, "max_pixels": 16777216, "min_pixels": 65536,
            "attn_implementation": "sdpa", "model_dtype": "bfloat16",
            "evidence": "none", "no_image": False, "crop_manifest": None,
            "record_prompt": True, "parse_final": False,
            "batch_size": 1, "device": "cuda:0",
            "original_counterfactual_independent": True,
            "shared_context": False,
            "total_inferences": 4 * 80,
        },
        "scoring": {
            "script": "v5/d6/evaluate_counterfactual.py (frozen at e9f2cc5)",
            "script_sha256": sha256_file(D6 / "evaluate_counterfactual.py"),
            "answer_scorer": "scripts/chart_eval.py::evaluate(raw, {'answer': gold}, prompt='P0') via evaluate_counterfactual.answer_ok",
            "evidence_scorer": "evidence_value_matches tolerance 1e-9 * max(1, abs(gold))",
            "evidence_parse_success": "complete <evidence>...</evidence> tag with non-empty content that parse_evidence parses into >=1 item",
            "truncation": "run_inference strict truncated flag (output_tokens >= max_new_tokens and no EOS)",
        },
        "boundaries": {
            "no_retraining": True, "no_scoring_changes": True, "no_checkpoint_reselection": True,
            "clean_test_not_run": True, "official_test_not_run": True, "chartqapro_holdout_not_run": True,
        },
    }
    protocol_path = D6 / "d62_protocol.json"
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"head": head, "eval_records": len(eval_rows), "eval_manifest_sha256": protocol["eval_manifest_sha256"], "adapters": adapter_checks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
