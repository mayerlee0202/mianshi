#!/usr/bin/env python3
"""End-to-end smoke checks on dev_300 two-record predictions and synthetic prompts."""
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
REPORT_DIR = ROOT / "v5/reports/d6/d64"
sys.path.insert(0, str(D6)); sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402
from execution_policy import resolve_final_answer  # noqa: E402
from d64_score import structured_format_ok, extract_qpro_prediction, qpro_record_score, expected_prompt, score_record  # noqa: E402
from d64_prompts import build_chartqa_direct_prompt, build_chartqa_p2_prompt, build_qpro_direct_prompt, build_qpro_p2_prompt, qpro_paragraph_extra  # noqa: E402


def load(p): return [json.loads(l) for l in open(p) if l.strip()]


def main():
    src = load(ROOT / "data/processed/dev_300/dev_300.jsonl")[:2]
    by = {r["id"]: r for r in src}
    direct = {r["id"]: r for r in load("/tmp/opencode/d64_smoke_direct/predictions.jsonl")}
    p2 = {r["id"]: r for r in load("/tmp/opencode/d64_smoke_p2/predictions.jsonl")}
    out = {"schema": "v5_d64_smoke_v1", "dev_records": []}
    for rid, rec in by.items():
        assert direct[rid]["prompt"] == build_chartqa_direct_prompt(rec)
        assert p2[rid]["prompt"] == build_chartqa_p2_prompt(rec)
        md = evaluate(direct[rid]["raw_output"] or "", rec, prompt="P0")
        ma = evaluate(p2[rid]["raw_output"] or "", rec, prompt="P2")
        pol = resolve_final_answer(p2[rid]["raw_output"] or "")
        synth = f"<answer>{pol['answer']}</answer>" if pol["mode"] != "no_answer" else ""
        me = evaluate(synth, rec, prompt="P0")
        s_direct = score_record("dev_smoke", "E0", "direct", rec, direct[rid])
        s_answer = score_record("dev_smoke", "E0", "structured_answer", rec, p2[rid])
        s_exec = score_record("dev_smoke", "E0", "structured_execution", rec, p2[rid])
        out["dev_records"].append({
            "id": rid, "direct_content_correct": bool(md["content_answer_accuracy"]),
            "structured_answer_content_correct": bool(ma["content_answer_accuracy"]),
            "format_valid": bool(structured_format_ok(p2[rid]["raw_output"] or "")),
            "execution_mode": pol["mode"], "execution_content_correct": bool(me["content_answer_accuracy"]),
            "score_record_direct": s_direct["score"], "score_record_answer": s_answer["score"],
            "score_record_execution": s_exec["score"],
            "raw_direct": direct[rid]["raw_output"], "raw_p2": p2[rid]["raw_output"],
        })
    # Synthetic ChartQAPro direct/P2 prompt checks: paragraph carried; no final-turn answer in prompt.
    qrec = {
        "id": "synthetic_qpro", "question_type": "Conversational",
        "questions": ["Which category is largest?", "How much larger is it?"],
        "answers": ["Alpha", "7.5"], "year": ["NO", "NO"],
        "paragraph": "Paragraph context: alpha is 12.5 and beta is 5.0.",
    }
    pd = build_qpro_direct_prompt(qrec); pp = build_qpro_p2_prompt(qrec)
    assert "A: Alpha" in pd and "7.5 units" not in pd
    assert "Paragraph context" in qpro_paragraph_extra(qrec)
    assert "7.5" not in pp and "Paragraph context" in pp and "<evidence>" in pp and "<expression>" in pp
    # Synthetic QPro scoring path.
    syn_pred, pol = extract_qpro_prediction("<answer>7.5</answer>", qrec, "structured_answer")
    assert syn_pred == "7.5"
    syn_score = qpro_record_score(qrec, syn_pred)
    out["synthetic_qpro"] = {"direct_prompt_has_prev_answer_no_final_gold": True, "structured_prompt_has_paragraph_no_final_gold": True, "structured_answer_prediction": syn_pred, "synthetic_score": syn_score}
    out["all_smoke_pass"] = (
        len(out["dev_records"]) == 2
        and all(r["execution_mode"] in ("structured_execution", "direct_fallback", "no_answer") for r in out["dev_records"])
        and all(r["error"] is None for r in direct.values()) and all(r["error"] is None for r in p2.values())
        and out["synthetic_qpro"]["direct_prompt_has_prev_answer_no_final_gold"] is True
        and out["synthetic_qpro"]["structured_prompt_has_paragraph_no_final_gold"] is True
        and out["synthetic_qpro"]["structured_answer_prediction"] == "7.5"
        and abs(out["synthetic_qpro"]["synthetic_score"] - 1.0) < 1e-12
    )
    (REPORT_DIR / "smoke_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
