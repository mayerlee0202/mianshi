#!/usr/bin/env python3
"""Freeze and verify D6.4 final-evaluation protocol before any final inference."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
REPORT_DIR = ROOT / "v5/reports/d6/d64"
MODEL_PATH = ROOT / "qwen/Qwen3-VL-2B-Instruct"
P2_PATH = ROOT / "v4/prompts/v3/P2.txt"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_ids(path):
    return [json.loads(l)["id"] for l in open(path) if l.strip()]


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    protocol_md = D6 / "d64_protocol.md"
    report_template = REPORT_DIR / "report_template.md"
    prompts_py = D6 / "d64_prompts.py"
    policy_py = D6 / "execution_policy.py"
    policy_manifest = ROOT / "v5/reports/d6/d63/policy_v2_manifest.json"
    assert protocol_md.exists() and report_template.exists() and prompts_py.exists()
    assert policy_py.exists() and policy_manifest.exists()
    # Verify current D6.3 policy hash against frozen manifest.
    pol_man = json.loads(policy_manifest.read_text())
    assert sha256_file(policy_py) == pol_man["policy_sha256"]
    assert pol_man["policy_version"] == "v5_d63_execution_policy_v2"

    # Base model files (hashed, not loaded).
    base_files = []
    for name in ["config.json", "generation_config.json", "model.safetensors"]:
        p = MODEL_PATH / name
        assert p.is_file(), p
        base_files.append({"path": str(p.relative_to(ROOT)), "size": p.stat().st_size, "sha256": sha256_file(p)})

    models = [
        {
            "key": "E0", "label": "E0", "role": "original Qwen3-VL-2B-Instruct base model",
            "model": str(MODEL_PATH), "adapter": None, "adapter_sha256": None,
            "checkpoint": None, "checkpoint_step": None, "base_files": base_files,
        },
        {
            "key": "E7", "label": "E7-150", "role": "ordinary LoRA baseline (structured SFT, standard token CE)",
            "model": str(MODEL_PATH), "adapter": "v4/runs/full_E7_s42/checkpoint-150",
            "adapter_sha256": "a19f871a80ac48235c0394f34bb28e0787501d45bb36860ea280e192cad30718",
            "checkpoint": "v4/runs/full_E7_s42/checkpoint-150", "checkpoint_step": 150,
            "selection_reference": "v4/reports/selection_subset_E7.json",
        },
        {
            "key": "Mix", "label": "Mix-432", "role": "mixed S+N training baseline, standard token CE",
            "model": str(MODEL_PATH), "adapter": "v5/runs/full_mix_s42/checkpoint-432",
            "adapter_sha256": "f2829d1e41a19f93146e0746f03202e4daee22821e716fe96b5d15db2476db0f",
            "checkpoint": "v5/runs/full_mix_s42/checkpoint-432", "checkpoint_step": 432,
            "selection_reference": "v5/reports/d4/eval_manifest.json",
        },
        {
            "key": "E8", "label": "E8-432", "role": "mixed S+N training baseline, segment-weighted E8",
            "model": str(MODEL_PATH), "adapter": "v5/runs/full_e8_s42/checkpoint-432",
            "adapter_sha256": "828c0ecd101a36aad12daf74d1f902083e3010272274f41fff9250b85d13c50d",
            "checkpoint": "v5/runs/full_e8_s42/checkpoint-432", "checkpoint_step": 432,
            "selection_reference": "v5/reports/d4/eval_manifest.json",
        },
        {
            "key": "E9", "label": "E9-432", "role": "mixed S+N training, field-aware E9 main method",
            "model": str(MODEL_PATH), "adapter": "v5/runs/full_e9_s42/checkpoint-432",
            "adapter_sha256": "0037e21b2b1e6b1f29b174db78ae8e9340198a6cfc8c08534d9422aada767449",
            "checkpoint": "v5/runs/full_e9_s42/checkpoint-432", "checkpoint_step": 432,
            "selection_reference": "v5/reports/e9/eval/evaluation_integrity.json",
        },
    ]
    for m in models:
        if m["adapter"]:
            ad = ROOT / m["adapter"]
            ap = ad / "adapter_model.safetensors"
            cfgp = ad / "adapter_config.json"
            assert ap.is_file() and cfgp.is_file()
            actual = sha256_file(ap)
            assert actual == m["adapter_sha256"], (m["key"], actual, m["adapter_sha256"])
            cfg = json.loads(cfgp.read_text())
            assert cfg.get("base_model_name_or_path") == str(MODEL_PATH)
            m["adapter_config_sha256"] = sha256_file(cfgp)
            m["adapter_model_sha256"] = actual

    datasets = []
    specs = [
        ("official", "ChartQA Official Test", "data/processed/test_eval/test_official.jsonl", 2500),
        ("clean", "ChartQA Clean Test", "data/processed/test_eval/test_clean.jsonl", 2471),
        ("chartqapro_holdout", "ChartQAPro Holdout", "data/processed/chartqapro_holdout/holdout_300.jsonl", 300),
    ]
    ids = {}
    for key, label, rel, expected_n in specs:
        p = ROOT / rel
        ids[key] = load_ids(p)
        assert len(ids[key]) == expected_n and len(set(ids[key])) == expected_n
        datasets.append({"key": key, "label": label, "path": rel, "n": len(ids[key]), "sha256": sha256_file(p)})
    clean_subset = set(ids["clean"]) <= set(ids["official"])
    overlap_holdout = len(set(ids["official"]) & set(ids["chartqapro_holdout"])) + len(set(ids["clean"]) & set(ids["chartqapro_holdout"]))
    assert clean_subset and overlap_holdout == 0
    # Verify shared clean/official records are exactly equal.
    official = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / specs[0][2]) if l.strip()}
    clean = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / specs[1][2]) if l.strip()}
    clean_records_equal = all(official[i] == clean[i] for i in clean)
    qpro_rows = [json.loads(l) for l in open(ROOT / specs[2][2]) if l.strip()]
    from collections import Counter
    qpro_question_types = dict(Counter(r["question_type"] for r in qpro_rows))
    assert clean_records_equal

    scripts = {}
    for rel in [
        "v5/d6/d64_prompts.py", "v5/d6/execution_policy.py", "v5/d6/run_final_eval.py",
        "v5/d6/evaluate_counterfactual.py", "scripts/chart_eval.py", "scripts/scoring.py",
        "scripts/run_chartqapro_eval.py", "scripts/run_inference.py",
    ]:
        p = ROOT / rel
        scripts[rel] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    p2_hash = sha256_file(P2_PATH)
    assert p2_hash == "33cb97b9f76adc69b17041f1274f8db46a9c1b83c95a61e58373f67493fe3e23"
    prompt_specs = {
        "direct_chartqa": {
            "name": "native_direct", "builder": "v5/d6/d64_prompts.py::build_chartqa_direct_prompt",
            "suffix": "Answer the question using the chart.",
            "template": "{question}\nAnswer the question using the chart.",
        },
        "structured_chartqa": {
            "name": "P2_structured", "builder": "v5/d6/d64_prompts.py::build_chartqa_p2_prompt",
            "path": "v4/prompts/v3/P2.txt", "sha256": p2_hash,
            "template": P2_PATH.read_text(),
        },
        "direct_chartqapro": {
            "name": "official_chartqapro_prompt", "builder": "v5/d6/d64_prompts.py::build_qpro_direct_prompt",
            "source": "scripts/run_chartqapro_eval.py::prompt_for", "include_paragraph_extra": True,
        },
        "structured_chartqapro": {
            "name": "P2_structured_with_frozen_context_builder",
            "builder": "v5/d6/d64_prompts.py::build_qpro_p2_prompt",
            "context": "paragraph + Conversational previous Q/A history + final question; then P2 template",
            "p2_sha256": p2_hash,
        },
    }
    protocol = {
        "schema": "v5_d6_4_final_protocol_v1",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "status": "frozen_before_final_inference",
        "final_inference_started": False,
        "frozen_from_commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip(),
        "models": models,
        "datasets": datasets,
        "reuse": {
            "official_is_inference_superset": True,
            "clean_is_exact_subset_of_official": clean_subset,
            "clean_records_equal_official_subset": clean_records_equal,
            "clean_inference_reuse": "filter official predictions by test_clean IDs; no duplicate inference",
            "holdout_overlap_with_chartqa": overlap_holdout,
            "holdout_official_question_type_counts": qpro_question_types,
        },
        "protocols": {
            "direct": {
                "description": "ordinary direct answer; no structured execution",
                "chartqa_prompt": "build_chartqa_direct_prompt (native suffix)",
                "chartqapro_prompt": "build_qpro_direct_prompt (official ChartQAPro prompt_for; paragraph extra block)",
                "answer_extraction": "ChartQA: frozen chart_eval.evaluate(..., prompt='P0') content answer extraction; ChartQAPro: official qpro answer extraction",
                "primary_metric": "ChartQA content_answer_accuracy; ChartQAPro official Overall",
            },
            "structured_answer": {
                "description": "P2 structured output, score <answer> directly, no execution",
                "chartqa_prompt": "build_chartqa_p2_prompt (P2 template)",
                "chartqapro_prompt": "build_qpro_p2_prompt (P2 template over frozen context builder)",
                "answer_extraction": "P2 <answer> tag with frozen fallback; no expression evaluation",
                "primary_metric": "same frozen answer scorer; ChartQAPro official Overall",
            },
            "structured_execution": {
                "description": "same P2 output; frozen D6.3 v2 safe deterministic execution with fallback",
                "policy_version": "v5_d63_execution_policy_v2",
                "policy_sha256": pol_man["policy_sha256"],
                "final_answer": "policy final answer; direct_fallback on execution failure; no_answer if absent; full denominator retained",
                "primary_metric": "same frozen answer scorer applied to policy final answer; ChartQAPro official Overall",
            },
        },
        "prompts": prompt_specs,
        "scoring": {
            "chartqa": {
                "primary": "content_answer_accuracy from scripts/chart_eval.py::evaluate",
                "direct_prompt_flag": "P0",
                "structured_prompt_flag": "P2",
                "secondary": ["strict_answer_accuracy", "unit_aware_accuracy", "answer_tag_valid", "format_validity", "evidence_f1/execution diagnostics where gold structure exists"],
                "execution_diagnostics": ["execution_coverage", "direct_fallback_rate", "no_answer_rate", "execution_error_counts"],
                "full_denominator_rule": "all IDs, errors, unexecutable and fallback outputs retained in dataset denominators",
            },
            "chartqapro": {
                "official_scorer": "scripts/run_chartqapro_eval.py::evaluate_predictions_chartqapro",
                "primary": "official Overall and by Question Type; prediction is final answer for final question",
                "question_type_rules": "official question-type and Year rules; Conversational uses final turn; no custom replacement metric",
                "full_denominator_rule": "all 300 records, errors/unexecutable/empty predictions retained",
            },
            "paired_comparison": {
                "bootstrap_resamples": 1000,
                "seed": 20261209,
                "ci": "95% percentile paired bootstrap by evaluation ID",
                "claim_rule": "report negative/non-significant results; no holdout/tuning selection",
            },
        },
        "inference": {
            "model_dtype": "bfloat16", "do_sample": False, "max_new_tokens": 512,
            "attn_implementation": "sdpa", "image_max_pixels": 16777216, "image_min_pixels": 65536,
            "batch_size": 1, "device": "cuda:0", "record_prompt": True,
            "model_inputs": ["image", "prompt"], "forbidden_inputs": ["gold answer", "table", "evidence/operands beyond frozen prompt"],
            "unique_records_per_prompt": 2800,
            "prompt_runs_per_model": 2,
            "models": 5,
            "expected_total_inference_calls": 5 * 2 * 2800,
            "clean_reused_from_official": True,
            "holdout_runs": "single frozen run after protocol freeze; no tuning",
        },
        "report_template": {
            "path": "v5/reports/d6/d64/report_template.md",
            "sha256": sha256_file(report_template),
        },
        "artifact_paths": {
            "protocol": "v5/d6/d64_protocol.json",
            "protocol_markdown": "v5/d6/d64_protocol.md",
            "freeze_manifest": "v5/reports/d6/d64/freeze_manifest.json",
            "report_template": "v5/reports/d6/d64/report_template.md",
            "final_report": "v5/reports/d6/d64/final_report.md",
            "predictions_root": "v5/predictions/d64_{dataset}_{prompt}_{model}",
        },
        "verification": {
            "clean_subset_official": clean_subset,
            "clean_records_equal_official_subset": clean_records_equal,
            "holdout_overlap_with_chartqa": overlap_holdout,
            "p2_sha256_matches_frozen": p2_hash == "33cb97b9f76adc69b17041f1274f8db46a9c1b83c95a61e58373f67493fe3e23",
            "policy_v2_hash_matches_manifest": sha256_file(policy_py) == pol_man["policy_sha256"],
            "all_adapter_hashes_match_frozen": True,
        },
        "script_hashes": scripts,
        "previous_d63_policy_manifest": {"path": "v5/reports/d6/d63/policy_v2_manifest.json", "sha256": sha256_file(policy_manifest)},
    }
    protocol_path = D6 / "d64_protocol.json"
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    freeze = {
        "schema": "v5_d6_4_freeze_manifest_v1",
        "frozen_at": protocol["frozen_at"],
        "freeze_status": "frozen",
        "final_inference_started": False,
        "protocol_path": "v5/d6/d64_protocol.json",
        "protocol_sha256": sha256_file(protocol_path),
        "protocol_markdown_sha256": sha256_file(protocol_md),
        "report_template_sha256": sha256_file(report_template),
        "prompt_builder_sha256": sha256_file(prompts_py),
        "policy_sha256": protocol["protocols"]["structured_execution"]["policy_sha256"],
        "model_hashes": {m["key"]: {"adapter": m.get("adapter"), "adapter_sha256": m.get("adapter_sha256"), "base_files": m.get("base_files")} for m in models},
        "dataset_hashes": {d["key"]: {"path": d["path"], "n": d["n"], "sha256": d["sha256"]} for d in datasets},
        "script_hashes": scripts,
        "previous_d63_policy_manifest_sha256": sha256_file(policy_manifest),
        "verification": protocol["verification"],
    }
    (REPORT_DIR / "freeze_manifest.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"protocol_sha256": freeze["protocol_sha256"], "template_sha256": freeze["report_template_sha256"], "expected_total_inference_calls": protocol["inference"]["expected_total_inference_calls"], "verification": protocol["verification"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
