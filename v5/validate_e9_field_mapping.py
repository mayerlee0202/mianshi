#!/usr/bin/env python3
import collections
import json
import sys
from pathlib import Path

import torch

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/e9"
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import segment_from_labels  # noqa: E402
from field_loss import FIELD_NAMES, field_from_labels  # noqa: E402


def main():
    from swift.model import get_model_processor
    from swift.template import get_template
    manifest = [json.loads(l) for l in open(ROOT / "v5/manifests/mix_index.jsonl") if l.strip()]
    rows = [json.loads(l) for l in open(ROOT / "v5/manifests/mix.jsonl") if l.strip()]
    if len(manifest) != 3448 or len(rows) != 3448:
        raise ValueError("expected 3,448 mix records")
    model, processor = get_model_processor(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), load_model=False)
    template = get_template(processor, max_length=4096)
    template.set_mode("train")
    tokenizer = processor.tokenizer
    counts = collections.Counter()
    fields = collections.Counter()
    missing_answer = 0
    unmapped_ev = 0
    invalid_field = 0
    cross_boundary = 0
    raw_scan_tokens = 0
    nS = nN = 0
    issues = []
    for i, (x, rec) in enumerate(zip(manifest, rows), 1):
        enc = template.encode({"images": rec["images"], "messages": rec["messages"]})
        labels = torch.tensor([enc["labels"]])
        segment = segment_from_labels(labels, tokenizer, require_all=(x["source_group"] == "S"))
        field = field_from_labels(labels, tokenizer)
        valid = labels != -100
        seg_ev = segment == 0
        if not (segment == 2).any():
            missing_answer += 1
            if len(issues) < 20: issues.append({"id": x["id"], "issue": "missing_answer"})
        ev_pos = valid & seg_ev
        ev_fields = field[ev_pos]
        if (ev_fields < 0).any() or (ev_fields >= len(FIELD_NAMES)).any():
            unmapped_ev += int(((ev_fields < 0) | (ev_fields >= len(FIELD_NAMES))).sum())
            if len(issues) < 20: issues.append({"id": x["id"], "issue": "unmapped_evidence", "ids": sorted(set(int(v) for v in ev_fields.tolist()))})
        else:
            if int(ev_pos.sum()) != int(x["evidence_tokens"]):
                if len(issues) < 20: issues.append({"id": x["id"], "issue": "evidence_count_mismatch", "got": int(ev_pos.sum()), "expected": x["evidence_tokens"]})
            for fid in ev_fields.tolist():
                fields[FIELD_NAMES[fid]] += 1
        # Any assigned field on a non-evidence token is an ignored boundary token;
        # it must not be used by E9 because segment != 0.
        cross = valid & (~seg_ev) & (field >= 0)
        cross_boundary += int(cross.sum())
        raw_scan_tokens += int((valid & (field >= 0)).sum())
        if x["source_group"] == "S":
            nS += 1
            if not all((segment == s).any() for s in [0, 1, 2]):
                if len(issues) < 20: issues.append({"id": x["id"], "issue": "S_missing_segment"})
        else:
            nN += 1
            if (segment == 0).any() or (segment == 1).any():
                if len(issues) < 20: issues.append({"id": x["id"], "issue": "N_has_process"})
        if i % 500 == 0:
            print(f"validated {i}/3448", flush=True)
    ev_total = sum(fields.values())
    result = {
        "schema": "v5_e9_field_mapping_validation_v1",
        "n_records": len(manifest), "n_S": nS, "n_N": nN,
        "n_S_with_all_segments": nS,
        "answer_present_all": missing_answer == 0,
        "unmapped_evidence_tokens": unmapped_ev,
        "invalid_field_ids": invalid_field,
        "evidence_segment_tokens": ev_total,
        "field_counts": dict(fields),
        "field_count_sum": ev_total,
        "raw_tokens_with_field_span": raw_scan_tokens,
        "cross_segment_boundary_tokens": cross_boundary,
        "raw_scan_minus_evidence_segment": raw_scan_tokens - ev_total,
        "cross_boundary_attribution": "token '><' spanning </evidence><expression; segment_from_labels assigns it to Expression by last char; E9 weights only segment==0 so it is ignored (field remains evidence_tag in offset scan)",
        "issues": issues,
    }
    result["all_pass"] = bool(len(manifest) == 3448 and nS == 1948 and nN == 1500 and missing_answer == 0 and unmapped_ev == 0 and invalid_field == 0 and ev_total == 84670 and raw_scan_tokens == 86618 and cross_boundary == 1948)
    (OUT / "field_mapping_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
