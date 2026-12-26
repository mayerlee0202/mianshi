#!/usr/bin/env python3
"""Build unified E10 stage-1 eval manifests (750 items each protocol) and validate E9 reuse."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
OUT = V6 / "reports/e10_stage1_eval"
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(V6 / "scripts"))
from e10_prompts import build_direct_prompt, build_p2_prompt, build_p3_prompt, prompt_metadata  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dataset_rows(name):
    if name == "dev300":
        rows = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
    elif name == "h_lookup":
        rows = load_jsonl(V6 / "manifests/h_lookup.jsonl")
    elif name == "h_full":
        rows = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
    else:
        raise ValueError(name)
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "chart_id": r.get("chart_id", ""), "image": r["image"],
            "question": r["question"], "answer": r["answer"], "source": r.get("source", ""),
            "chart_type": r.get("chart_type", ""),
        })
    assert len(out) == {"dev300": 300, "h_lookup": 150, "h_full": 300}[name]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mans = OUT / "manifests"; mans.mkdir(parents=True, exist_ok=True)
    datasets = ["dev300", "h_full", "h_lookup"]
    recs = {ds: dataset_rows(ds) for ds in datasets}
    prompt_fns = {"direct": build_direct_prompt, "p2": build_p2_prompt, "p3": build_p3_prompt}
    meta = {"p2": prompt_metadata()["p2"], "p3": prompt_metadata()["p3"], "direct": prompt_metadata()["direct"]}
    manifest_info = {}
    combined_rows = {}
    for proto in ["direct", "p2", "p3"]:
        combined = []
        manifest_info[proto] = {"datasets": {}}
        for ds in datasets:
            rows = []
            for r in recs[ds]:
                rows.append({
                    "id": r["id"], "chart_id": r["chart_id"], "image": r["image"], "question": r["question"],
                    "answer": r["answer"], "source": r["source"], "chart_type": r["chart_type"],
                    "prompt": prompt_fns[proto](r),
                })
            path = mans / f"{ds}_{proto}.jsonl"
            write_jsonl(path, rows); combined += rows
            manifest_info[proto]["datasets"][ds] = {"n": len(rows), "path": str(path.relative_to(ROOT)), "sha256": sha(path)}
        cpath = mans / f"all_{proto}.jsonl"
        write_jsonl(cpath, combined)
        manifest_info[proto]["combined"] = {"n": len(combined), "path": str(cpath.relative_to(ROOT)), "sha256": sha(cpath)}
    # validate existing frozen eval_input manifests where present (all existing prompts must match)
    existing_checks = {}
    for proto in ["direct", "p2", "p3"]:
        for ds in datasets:
            p = V6 / f"manifests/eval_inputs/{ds}_{proto}.jsonl"
            if not p.exists(): continue
            ex = {r["id"]: r for r in load_jsonl(p)}
            cur = {r["id"]: r for r in load_jsonl(mans / f"{ds}_{proto}.jsonl")}
            same_ids = set(ex) == set(cur)
            same_prompt = same_ids and all(ex[i].get("prompt") == cur[i]["prompt"] for i in ex)
            same_q = same_ids and all(ex[i].get("question") == cur[i]["question"] and str(ex[i].get("answer")) == str(cur[i]["answer"]) for i in ex)
            existing_checks[f"{ds}_{proto}"] = {"path": str(p.relative_to(ROOT)), "sha256": sha(p), "same_ids": same_ids, "same_prompt": same_prompt, "same_question_answer": same_q}
            assert same_ids and same_prompt and same_q, (ds, proto)
    # verify E9 existing predictions exact compatibility for possible reuse
    e9_base = {
        "dev300_direct": "v6/predictions/e9_dev300_direct",
        "dev300_p2": "v6/predictions/e9_dev300_p2",
        "h_lookup_direct": "v6/predictions/e9_hlookup_direct",
        "h_lookup_p2": "v6/predictions/e9_hlookup_p2",
        "h_full_p2": "v5/predictions/e9eval_hfull_p2_e9432",
    }
    e9_reuse = {}
    e9_keys = {
        "dev300_direct": ("dev300", "direct"), "dev300_p2": ("dev300", "p2"),
        "h_lookup_direct": ("h_lookup", "direct"), "h_lookup_p2": ("h_lookup", "p2"),
        "h_full_p2": ("h_full", "p2"),
    }
    for key, rel in e9_base.items():
        ds, proto = e9_keys[key]
        d = ROOT / rel
        rc = json.loads((d / "run_config.json").read_text())
        pred_path = d / "predictions.jsonl"
        preds = load_jsonl(pred_path)
        cur = load_jsonl(mans / f"{ds}_{proto}.jsonl")
        cur_by = {r["id"]: r for r in cur}
        checks = {
            "n_ids_match": len(preds) == len(cur) and {p["id"] for p in preds} == set(cur_by),
            "model_base_match": Path(rc["model"]).resolve() == (ROOT / "qwen/Qwen3-VL-2B-Instruct").resolve(),
            "adapter_match": rc.get("adapter_sha256") == sha(ROOT / "v5/runs/full_e9_s42/checkpoint-432/adapter_model.safetensors"),
            "max_new_tokens_512": int(rc.get("max_new_tokens")) == 512,
            "do_sample_false": rc.get("do_sample") is False,
            "attn_sdpa": rc.get("attn_implementation") == "sdpa",
            "image_pixels_match": int(rc.get("image_max_pixels")) == 16777216 and int(rc.get("image_min_pixels")) == 65536,
            "record_prompt_true": rc.get("record_prompt") is True,
            "evidence_none": rc.get("evidence") == "none" and rc.get("no_image") is False,
        }
        # compare old manifest prompts if manifest still exists
        old_mp = rc.get("manifest")
        if old_mp and not str(old_mp).startswith("/"):
            old_mp = ROOT / old_mp
        elif old_mp:
            old_mp = Path(old_mp)
        prompt_match = False
        if old_mp and old_mp.exists() and sha(old_mp) == rc.get("manifest_sha256"):
            old_rows = {r["id"]: r for r in load_jsonl(old_mp)}
            prompt_match = set(old_rows) == set(cur_by) and all(old_rows[i].get("prompt") == cur_by[i]["prompt"] for i in cur_by)
        checks["old_manifest_prompt_exact_match"] = prompt_match
        checks["question_answer_fields_match"] = all(p.get("question") == cur_by.get(p["id"], {}).get("question") and str(p.get("gold")) == str(cur_by.get(p["id"], {}).get("answer")) and p.get("image") == cur_by.get(p["id"], {}).get("image") for p in preds)
        checks["no_inference_errors"] = all(not p.get("error") for p in preds)
        ok = all(checks.values())
        e9_reuse[key] = {"dataset": ds, "protocol": proto, "dir": rel, "predictions_sha256": sha(pred_path), "run_config": rc, "checks": checks, "reusable": ok}
    prep = {
        "schema": "v6_e10_stage1_manifest_prep_v1", "generated_at": datetime.now().isoformat(timespec="seconds"),
        "datasets": {ds: len(recs[ds]) for ds in datasets}, "total_per_protocol": 750,
        "prompte_metadata": meta,
        "manifests": manifest_info, "existing_eval_input_checks": existing_checks,
        "e9_reuse_validation": e9_reuse,
    }
    (OUT / "manifest_prep.json").write_text(json.dumps(prep, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"manifests": manifest_info, "e9_reuse": {k: v["reusable"] for k, v in e9_reuse.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
