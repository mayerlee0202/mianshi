#!/usr/bin/env python3
"""D6.4 pre-inference hash verification and Holdout image-isolation audit.

Does not read or inspect Holdout answer/question content for analysis.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
REPORT = ROOT / "v5/reports/d6/d64"
sys.path.insert(0, str(ROOT / "scripts"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    freeze = load_json(REPORT / "freeze_manifest.json")
    protocol = load_json(D6 / "d64_protocol.json")
    checks = {}

    checks["protocol_hash_matches_freeze"] = sha256_file(D6 / "d64_protocol.json") == freeze["protocol_sha256"]
    checks["protocol_md_hash_matches_freeze"] = sha256_file(D6 / "d64_protocol.md") == freeze["protocol_markdown_sha256"]
    checks["template_hash_matches_freeze"] = sha256_file(REPORT / "report_template.md") == freeze["report_template_sha256"]
    checks["prompt_builder_hash_matches_freeze"] = sha256_file(D6 / "d64_prompts.py") == freeze["prompt_builder_sha256"]
    checks["policy_hash_matches_freeze"] = sha256_file(D6 / "execution_policy.py") == freeze["policy_sha256"]
    checks["policy_manifest_hash_matches_freeze"] = sha256_file(ROOT / "v5/reports/d6/d63/policy_v2_manifest.json") == freeze["previous_d63_policy_manifest_sha256"]
    checks["p2_hash_matches_freeze"] = sha256_file(ROOT / "v4/prompts/v3/P2.txt") == protocol["prompts"]["structured_chartqa"]["sha256"]

    model_checks = {}
    for m in protocol["models"]:
        d = {}
        if m.get("adapter"):
            ad = ROOT / m["adapter"]
            d["adapter_model_sha256"] = sha256_file(ad / "adapter_model.safetensors") == m["adapter_sha256"] == m.get("adapter_model_sha256")
            d["adapter_config_exists"] = (ad / "adapter_config.json").is_file()
            d["adapter_config_sha256"] = sha256_file(ad / "adapter_config.json") == m.get("adapter_config_sha256")
        else:
            d["adapter_none"] = m.get("adapter") is None
        for bf in m.get("base_files", []):
            d[f"base_{Path(bf['path']).name}_sha256"] = sha256_file(ROOT / bf["path"]) == bf["sha256"]
        model_checks[m["key"]] = d
        checks[f"model_{m['key']}"] = all(d.values())

    dataset_checks = {}
    for d in protocol["datasets"]:
        p = ROOT / d["path"]
        dataset_checks[d["key"]] = {"exists": p.is_file(), "sha256_matches": sha256_file(p) == d["sha256"], "n": d["n"]}
        checks[f"dataset_{d['key']}"] = dataset_checks[d["key"]]["exists"] and dataset_checks[d["key"]]["sha256_matches"]
    script_checks = {rel: sha256_file(ROOT / rel) == meta["sha256"] for rel, meta in protocol["script_hashes"].items()}
    checks["all_script_hashes_match"] = all(script_checks.values())

    # Holdout image isolation: only access id/image/image_sha256 fields, not answers.
    def image_hashes_from_records(rows, data_root=ROOT / "data", image_key="image"):
        out = {}
        for r in rows:
            img = r.get(image_key) or (r.get("images") or [None])[0]
            if img is None:
                continue
            p = Path(img)
            if not p.is_absolute():
                p = data_root / img
            p = p.resolve()
            if p.is_file():
                out.setdefault(str(p), sha256_file(p))
        return out

    holdout = []
    holdout_answer_keys_accessed = False
    for line in open(ROOT / protocol["datasets"][2]["path"]):
        if not line.strip():
            continue
        r = json.loads(line)
        # Deliberately do not read answers/questions/paragraph for this audit.
        holdout.append({"id": r["id"], "image": r["image"], "image_sha256": r.get("image_sha256")})
    holdout_by_path = {}
    stored_match = []
    for r in holdout:
        p = (ROOT / "data" / r["image"]).resolve()
        assert p.is_file(), p
        actual = sha256_file(p)
        holdout_by_path[str(p)] = actual
        if r.get("image_sha256"):
            stored_match.append(actual == r["image_sha256"])
    train_rows = [json.loads(l) for l in open(ROOT / "v5/manifests/mix.jsonl") if l.strip()]
    train_hashes = {}
    for r in train_rows:
        for img in r.get("images", []):
            p = Path(img)
            if not p.is_absolute():
                p = ROOT / "data" / img
            p = p.resolve()
            if p.is_file():
                train_hashes.setdefault(str(p), sha256_file(p))
    hist_rows = []
    for line in open(ROOT / "data/processed/chartqapro_eval/sample_300.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        hist_rows.append({"id": r["id"], "image": r["image"], "image_sha256": r.get("image_sha256")})
    hist_hashes = {}
    for r in hist_rows:
        p = (ROOT / "data" / r["image"]).resolve()
        if p.is_file():
            hist_hashes[str(p)] = sha256_file(p)
    holdout_paths = [str((ROOT / "data" / r["image"]).resolve()) for r in holdout]
    holdout_hash_set = set(holdout_by_path.values())
    overlap_train_paths = set(holdout_paths) & set(train_hashes)
    overlap_train_hashes = holdout_hash_set & set(train_hashes.values())
    overlap_hist_paths = set(holdout_paths) & set(hist_hashes)
    overlap_hist_hashes = holdout_hash_set & set(hist_hashes.values())
    isolation = {
        "holdout_records": len(holdout),
        "holdout_unique_image_paths": len(set(holdout_paths)),
        "holdout_unique_image_sha256": len(holdout_hash_set),
        "holdout_all_300_unique": len(holdout) == 300 and len(set(holdout_paths)) == 300 and len(holdout_hash_set) == 300,
        "holdout_stored_image_sha256_matches_actual": all(stored_match) and len(stored_match) == 300,
        "training_records_used_for_mix": len(train_rows),
        "training_unique_images": len(train_hashes),
        "historical_chartqapro_eval_records": len(hist_rows),
        "historical_unique_images": len(hist_hashes),
        "holdout_train_path_overlap": len(overlap_train_paths),
        "holdout_train_sha256_overlap": len(overlap_train_hashes),
        "holdout_historical_eval_path_overlap": len(overlap_hist_paths),
        "holdout_historical_eval_sha256_overlap": len(overlap_hist_hashes),
        "holds_out_answer_values_read": holdout_answer_keys_accessed,
    }
    checks["holdout_all_300_unique"] = isolation["holdout_all_300_unique"]
    checks["holdout_stored_image_sha256_matches"] = isolation["holdout_stored_image_sha256_matches_actual"]
    checks["holdout_no_train_overlap"] = isolation["holdout_train_path_overlap"] == 0 and isolation["holdout_train_sha256_overlap"] == 0
    checks["holdout_no_historical_chartqapro_eval_overlap"] = isolation["holdout_historical_eval_path_overlap"] == 0 and isolation["holdout_historical_eval_sha256_overlap"] == 0
    checks["holdout_answers_not_read_for_isolation"] = holdout_answer_keys_accessed is False

    result = {
        "schema": "v5_d64_preflight_v1",
        "freeze_manifest_sha256": sha256_file(REPORT / "freeze_manifest.json"),
        "all_preflight_checks_pass": all(checks.values()),
        "checks": checks,
        "model_checks": model_checks,
        "dataset_checks": dataset_checks,
        "script_checks": script_checks,
        "holdout_image_isolation": isolation,
        "final_inference_started": False,
    }
    (REPORT / "preflight.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# D6.4 Preflight Verification", "", f"All checks pass: `{result['all_preflight_checks_pass']}`", "", "## Hash checks", ""]
    for k, v in checks.items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", "## Holdout image isolation", ""]
    for k, v in isolation.items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", "No Holdout answer values were read during this preflight audit; only id/image/image_sha256 fields were used.", ""]
    (REPORT / "preflight.md").write_text("\n".join(lines))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
