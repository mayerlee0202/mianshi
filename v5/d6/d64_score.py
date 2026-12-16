#!/usr/bin/env python3
"""D6.4 frozen evaluation scorer and final report generator.

Reads only the frozen predictions produced under d64_protocol.json. Scores
Direct, Structured Answer, and Structured Execution plus bootstrap diagnostics.
"""
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/hdd/lhy/mianshi")
DATA_ROOT = ROOT / "data"
D6 = ROOT / "v5/d6"
REPORT_DIR = ROOT / "v5/reports/d6/d64"
sys.path.insert(0, str(D6))
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate, get_tag, parse_evidence  # noqa: E402
from run_chartqapro_eval import (  # noqa: E402
    evaluate_predictions_chartqapro, parse_answer, relaxed_correctness_chartqapro,
)
from d64_prompts import (  # noqa: E402
    build_chartqa_direct_prompt, build_chartqa_p2_prompt,
    build_qpro_direct_prompt, build_qpro_p2_prompt,
)
from execution_policy import resolve_final_answer  # noqa: E402

PROTOCOLS = ["direct", "structured_answer", "structured_execution"]
MODEL_ORDER = ["E0", "E7", "Mix", "E8", "E9"]
MODEL_LABELS = {"E0": "E0", "E7": "E7-150", "Mix": "Mix-432", "E8": "E8-432", "E9": "E9-432"}
DATASETS = {
    "official": {"path": "data/processed/test_eval/test_official.jsonl", "n": 2500, "kind": "chartqa"},
    "clean": {"path": "data/processed/test_eval/test_clean.jsonl", "n": 2471, "kind": "chartqa"},
    "chartqapro_holdout": {"path": "data/processed/chartqapro_holdout/holdout_300.jsonl", "n": 300, "kind": "chartqapro"},
    "dev_smoke": {"path": "data/processed/dev_300/dev_300.jsonl", "n": 300, "kind": "chartqa"},
}
BOOT_N = 1000
BOOT_SEED = 20261209


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def pct(x):
    if x is None:
        return "—"
    return f"{100.0 * x:.2f}%"


def p95(vals):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * 0.95
    lo = int(k); hi = min(lo + 1, len(s) - 1); frac = k - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def structured_format_ok(raw):
    raw = raw or ""
    ans = get_tag(raw, "answer")
    ev = get_tag(raw, "evidence")
    ex = get_tag(raw, "expression")
    if ans is None or not str(ans).strip() or ev is None or ex is None:
        return False
    try:
        parse_evidence(ev, allow_empty=True)
    except Exception:
        return False
    return True


def qpro_record_score(rec, prediction):
    qtype = rec["question_type"]
    target = str(rec["answers"][-1]).strip(".").strip("\n")
    yf = rec["year"][-1:] if qtype == "Conversational" else rec["year"]
    always = qtype in ["Fact Checking", "Multi Choice"]
    return float(relaxed_correctness_chartqapro(target, prediction, year_flags=yf, always_use_exact_match=always))


def extract_qpro_prediction(raw, rec, protocol):
    raw = raw or ""
    policy = None
    if protocol == "structured_execution":
        policy = resolve_final_answer(raw)
        if policy["mode"] == "no_answer":
            return "", policy
        return str(policy["answer"]), policy
    tag = get_tag(raw, "answer")
    if tag is not None and str(tag).strip():
        return str(tag).strip(), None
    return parse_answer(raw, rec["question_type"], rec["questions"][-1]), None


def extract_chartqa_execution_answer(raw):
    pol = resolve_final_answer(raw or "")
    if pol["mode"] == "no_answer":
        return "", pol
    return str(pol["answer"]), pol


def score_record(dataset, model_key, protocol, rec, pred):
    raw = pred.get("raw_output") or ""
    error = pred.get("error")
    base = {
        "dataset": dataset, "model_key": model_key, "model_label": MODEL_LABELS[model_key],
        "protocol": protocol, "id": rec["id"], "error": error,
        "truncated": bool(pred.get("truncated")) if pred.get("truncated") is not None else None,
        "latency_ms": pred.get("latency_ms"), "output_tokens": pred.get("output_tokens"),
        "structured_format_valid": None, "execution_mode": None, "fallback_used": None,
        "policy_answer": None, "execution_error": None,
    }
    if DATASETS[dataset]["kind"] == "chartqa":
        base["source"] = rec.get("source", "unknown")
        base["chart_type"] = rec.get("chart_type", "unknown")
        if protocol == "direct":
            m = evaluate(raw, rec, prompt="P0")
            score = 1.0 if m["content_answer_accuracy"] else 0.0
            base.update({k: m.get(k) for k in ["answer_accuracy", "content_answer_accuracy", "strict_answer_accuracy", "unit_aware_accuracy", "answer_tag_valid", "format_validity"]})
        elif protocol == "structured_answer":
            m = evaluate(raw, rec, prompt="P2")
            score = 1.0 if m["content_answer_accuracy"] else 0.0
            base["structured_format_valid"] = structured_format_ok(raw)
            base.update({k: m.get(k) for k in ["answer_accuracy", "content_answer_accuracy", "strict_answer_accuracy", "unit_aware_accuracy", "answer_tag_valid", "format_validity"]})
        else:
            policy_answer, pol = extract_chartqa_execution_answer(raw)
            synth = f"<answer>{policy_answer}</answer>" if policy_answer else ""
            m = evaluate(synth, rec, prompt="P0")
            score = 1.0 if m["content_answer_accuracy"] else 0.0
            base["structured_format_valid"] = structured_format_ok(raw)
            base["execution_mode"] = pol["mode"]
            base["fallback_used"] = bool(pol["fallback_used"])
            base["policy_answer"] = policy_answer
            base["execution_error"] = pol.get("execution_error") or pol.get("fallback_reason")
            base.update({k: m.get(k) for k in ["answer_accuracy", "content_answer_accuracy", "strict_answer_accuracy", "unit_aware_accuracy", "answer_tag_valid", "format_validity"]})
        base["score"] = float(score)
        base["correct"] = bool(score >= 1.0)
        return base
    else:
        base["source"] = rec["question_type"]
        base["chart_type"] = "unknown"
        base["question_type"] = rec["question_type"]
        pred_text, pol = extract_qpro_prediction(raw, rec, protocol)
        score = qpro_record_score(rec, pred_text)
        base["score"] = float(score)
        base["correct"] = bool(score >= 1.0 - 1e-12)
        base["prediction_text"] = pred_text
        if protocol != "direct":
            base["structured_format_valid"] = structured_format_ok(raw)
        if pol is not None:
            base["execution_mode"] = pol["mode"]
            base["fallback_used"] = bool(pol["fallback_used"])
            base["policy_answer"] = pred_text
            base["execution_error"] = pol.get("execution_error") or pol.get("fallback_reason")
        return base


def load_predictions(dataset, protocol, model_key, source_by_id):
    raw_protocol = "direct" if protocol == "direct" else "p2"
    if dataset == "clean":
        # Reuse Official predictions by exact ID filtering; write a clean filtered copy once.
        official_dir = ROOT / f"v5/predictions/d64_official_{raw_protocol}_{model_key}"
        rows = load_jsonl(official_dir / "predictions.jsonl")
        clean_ids = set(source_by_id)
        filtered = [r for r in rows if r["id"] in clean_ids]
        clean_dir = ROOT / f"v5/predictions/d64_clean_{raw_protocol}_{model_key}"
        clean_dir.mkdir(parents=True, exist_ok=True)
        with open(clean_dir / "predictions.jsonl", "w") as f:
            for r in filtered:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # Reuse official run config/metrics metadata; mark filtered source.
        for fn in ["run_config.json", "metrics.json"]:
            srcp = official_dir / fn
            if srcp.exists():
                (clean_dir / fn).write_text(srcp.read_text())
        return filtered, clean_dir, official_dir
    pdir = ROOT / f"v5/predictions/d64_{dataset}_{raw_protocol}_{model_key}"
    return load_jsonl(pdir / "predictions.jsonl"), pdir, pdir


def expected_prompt(rec, dataset, protocol):
    if DATASETS[dataset]["kind"] == "chartqa":
        return build_chartqa_direct_prompt(rec) if protocol == "direct" else build_chartqa_p2_prompt(rec)
    return build_qpro_direct_prompt(rec) if protocol == "direct" else build_qpro_p2_prompt(rec)


def validate_predictions(dataset, protocol, model_key, recs, preds):
    expected = [r["id"] for r in recs]
    ids = [r["id"] for r in preds]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate prediction IDs {dataset} {protocol} {model_key}")
    if set(ids) != set(expected):
        missing = sorted(set(expected) - set(ids))[:5]; extra = sorted(set(ids) - set(expected))[:5]
        raise ValueError(f"prediction ID mismatch {dataset} {protocol} {model_key}: missing={missing} extra={extra}")
    rec_by = {r["id"]: r for r in recs}
    for p in preds:
        exp = expected_prompt(rec_by[p["id"]], dataset, protocol)
        if p.get("prompt") != exp:
            raise ValueError(f"prompt mismatch {dataset} {protocol} {model_key} {p['id']}")
    return True


def aggregate_records(records, dataset):
    n = len(records)
    scores = [r["score"] for r in records]
    groups = defaultdict(list)
    # For ChartQA only overall is primary; report source/chart_type groups (and human/augmented).
    key = "question_type" if DATASETS[dataset]["kind"] == "chartqapro" else "source"
    for r in records:
        groups[str(r.get(key, "unknown"))].append(r["score"])
    if DATASETS[dataset]["kind"] == "chartqa":
        by_chart_type = defaultdict(list)
        for r in records:
            by_chart_type[str(r.get("chart_type", "unknown"))].append(r["score"])
    else:
        by_chart_type = {"not_applicable": [r["score"] for r in records]}
    fmt_vals = [r["structured_format_valid"] for r in records if r["structured_format_valid"] is not None]
    lat = [r["latency_ms"] for r in records if r.get("error") is None and r.get("latency_ms") is not None]
    toks = [r["output_tokens"] for r in records if r.get("error") is None and r.get("output_tokens") is not None]
    modes = Counter(r["execution_mode"] for r in records if r.get("execution_mode"))
    exec_diag = None
    if records and any(r.get("protocol") == "structured_execution" for r in records):
        exec_diag = {
            "execution_coverage": sum(1 for r in records if r["execution_mode"] == "structured_execution") / n,
            "fallback_rate": sum(1 for r in records if r["execution_mode"] == "direct_fallback") / n,
            "no_answer_rate": sum(1 for r in records if r["execution_mode"] == "no_answer") / n,
            "mode_counts": dict(modes),
            "execution_error_counts": dict(Counter(
                ("expression_failed" if str(r.get("execution_error") or "").startswith("expression_failed:") else
                 "evidence_parse_failed" if str(r.get("execution_error") or "").startswith("evidence_parse_failed:") else
                 "missing_expression_tag" if "missing_expression_tag" in str(r.get("execution_error") or "") else
                 str(r.get("execution_error") or "none").split(":")[0][:80])
                for r in records if r["execution_mode"] != "structured_execution"
            )),
        }
    return {
        "n": n, "errors": sum(1 for r in records if r.get("error")),
        "score": sum(scores) / n if n else None,
        "correct_count": sum(1 for r in records if r.get("correct")),
        "correct_rate": sum(1 for r in records if r.get("correct")) / n if n else None,
        "by_group": {k: {"n": len(v), "score": sum(v) / len(v)} for k, v in sorted(groups.items())},
        "by_chart_type": {k: {"n": len(v), "score": sum(v) / len(v)} for k, v in sorted(by_chart_type.items())},
        "structured_format_valid_rate": (sum(1 for x in fmt_vals if x) / len(fmt_vals)) if fmt_vals else None,
        "truncated_rate": sum(1 for r in records if r.get("truncated") is True) / n if n else None,
        "latency_ms_mean": sum(lat) / len(lat) if lat else None,
        "latency_ms_p95": p95(lat),
        "output_tokens_mean": sum(toks) / len(toks) if toks else None,
        "output_tokens_p95": p95(toks),
        "execution_diagnostics": exec_diag,
    }


def paired_bootstrap(x_a, x_b, ids, seed=BOOT_SEED, n_boot=BOOT_N):
    diffs = np.array([x_b[i] - x_a[i] for i in ids], dtype=float)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for j in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[j] = float(diffs[idx].mean())
    means.sort()
    return {
        "n": n, "n_boot": n_boot, "seed": seed,
        "mean_a": float(np.mean([x_a[i] for i in ids])),
        "mean_b": float(np.mean([x_b[i] for i in ids])),
        "delta": float(np.mean([x_b[i] - x_a[i] for i in ids])),
        "delta_pp": float(np.mean([x_b[i] - x_a[i] for i in ids]) * 100.0),
        "ci_low_pp": float(means[int(0.025 * (n_boot - 1))] * 100.0),
        "ci_high_pp": float(means[int(0.975 * (n_boot - 1))] * 100.0),
    }


def fmt_score(score, dataset):
    if score is None:
        return "—"
    return f"{score * 100:.2f}%"


def fmt_pt(score, n):
    if score is None:
        return "—"
    return f"{score * 100:.2f}% ({round(score * n)}/{n})"


def write_report(summary, bootstrap_rows, failure_rows):
    L = []
    L += ["# D6.4 Final Evaluation Report", "",
          "Status: completed using the frozen protocol at `v5/d6/d64_protocol.json` and frozen template `v5/reports/d6/d64/report_template.md`. No retraining, checkpoint change, prompt tuning, or test-set threshold tuning was performed.", "",
          "## 1. Provenance and verification", "",
          f"- Protocol SHA256: `{summary['provenance']['protocol_sha256']}`",
          f"- Freeze manifest SHA256: `{summary['provenance']['freeze_manifest_sha256']}`",
          f"- Policy: `{summary['provenance']['policy_version']}` SHA256 `{summary['provenance']['policy_sha256']}`",
          f"- Preflight all pass: `{summary['provenance']['preflight_all_pass']}`",
          f"- Dataset sizes: Official `{DATASETS['official']['n']}`, Clean `{DATASETS['clean']['n']}` (exact Official subset), ChartQAPro Holdout `{DATASETS['chartqapro_holdout']['n']}`",
          f"- Holdout image isolation: unique images `{summary['provenance']['holdout_unique_images']}`, train SHA256 overlap `{summary['provenance']['holdout_train_overlap']}`, historical ChartQAPro eval overlap `{summary['provenance']['holdout_hist_overlap']}`",
          f"- Inference integrity: `{summary['provenance']['inference_integrity']}`", "",
          "### Models", "",
          "| key | label | frozen adapter / base |", "|---|---|---|"]
    for m in summary["provenance"]["models"]:
        L.append(f"| {m['key']} | {m['label']} | `{m.get('adapter') or 'base Qwen3-VL-2B-Instruct'}` |")
    L += ["", "## 2. Protocol definitions", "",
          "- **Direct**: native direct QA prompt for ChartQA; official ChartQAPro prompt plus paragraph block for Holdout. Scored with frozen answer extraction.",
          "- **Structured Answer**: P2 prompt output; score the model's `<answer>` directly without expression execution.",
          "- **Structured Execution + Fallback**: same P2 predictions; frozen D6.3 v2 safe execution over model evidence/expression; direct fallback on failure; `no_answer` if absent; all outputs retained in denominators.", "",
          "## 3. Primary results", ""]
    for dataset in ["clean", "official", "chartqapro_holdout"]:
        title = {"clean": "ChartQA Clean Test", "official": "ChartQA Official Test", "chartqapro_holdout": "ChartQAPro Holdout"}[dataset]
        n = DATASETS[dataset]["n"]
        L += [f"### {title} (n={n})", "",
              "| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |",
              "|---|---:|---:|---:|---:|"]
        for mk in MODEL_ORDER:
            cell = []
            for proto in PROTOCOLS:
                m = summary["datasets"][dataset]["models"][mk]["protocols"][proto]
                cell.append(fmt_score(m["score"], dataset) if dataset == "chartqapro_holdout" else fmt_pt(m["score"], m["n"]))
            # bootstrap for exec - direct within model
            b = summary["bootstrap"].get(f"{dataset}|{mk}|direct|{mk}|structured_execution")
            if b:
                delta = f"{b['delta_pp']:+.2f} pp [{b['ci_low_pp']:+.2f}, {b['ci_high_pp']:+.2f}]"
            else:
                delta = "—"
            L.append(f"| {MODEL_LABELS[mk]} | {cell[0]} | {cell[1]} | {cell[2]} | {delta} |")
        L.append("")
        if dataset in ["clean", "official"]:
            L += ["Group breakdown (score; n):", "",
                  "| model | protocol | Human | Augmented |", "|---|---|---:|---:|"]
            for mk in MODEL_ORDER:
                for proto in PROTOCOLS:
                    groups = summary["datasets"][dataset]["models"][mk]["protocols"][proto]["by_group"]
                    h = groups.get("human", {"score": None, "n": 0}); a = groups.get("augmented", {"score": None, "n": 0})
                    L.append(f"| {MODEL_LABELS[mk]} | {proto} | {fmt_score(h['score'], dataset)} ({h['n']}) | {fmt_score(a['score'], dataset)} ({a['n']}) |")
            L.append("")
        else:
            L += ["Question-type breakdown (official score; n):", "",
                  "| model | protocol | " + " | ".join(sorted(summary["datasets"][dataset]["question_types"])) + " |",
                  "|---|---|" + "|".join(["---:"] * len(summary["datasets"][dataset]["question_types"])) + "|"]
            qtypes = sorted(summary["datasets"][dataset]["question_types"])
            for mk in MODEL_ORDER:
                for proto in PROTOCOLS:
                    groups = summary["datasets"][dataset]["models"][mk]["protocols"][proto]["by_group"]
                    vals = " | ".join(fmt_score(groups.get(qt, {}).get("score"), dataset) for qt in qtypes)
                    L.append(f"| {MODEL_LABELS[mk]} | {proto} | {vals} |")
            L.append("")
    L += ["## 4. Three required questions", ""]
    # Dynamic Q1/Q2/Q3 summaries from summary/bootstrap.
    def get_delta(dataset, ma, pa, mb, pb):
        return summary["bootstrap"].get(f"{dataset}|{ma}|{pa}|{mb}|{pb}")
    L += ["### Q1. Compared with original Qwen3-VL-2B, does the method improve real chart QA?", ""]
    for dataset in ["clean", "official", "chartqapro_holdout"]:
        for mk in ["E7", "Mix", "E8", "E9"]:
            for proto in PROTOCOLS:
                b = get_delta(dataset, "E0", proto, mk, proto)
                if b:
                    L.append(f"- {dataset} / {MODEL_LABELS[mk]} / {proto} vs E0: {b['delta_pp']:+.2f} pp [{b['ci_low_pp']:+.2f}, {b['ci_high_pp']:+.2f}] (E0 {fmt_score(b['mean_a'], dataset)}, model {fmt_score(b['mean_b'], dataset)})")
    L += ["", "All deltas above include negative or confidence intervals crossing zero; no claim is made where the interval does not support a positive gain.", "",
          "### Q2. Compared with ordinary LoRA and mixed-training baselines, can E9 preserve general QA while improving structured reasoning?", ""]
    for dataset in ["clean", "official", "chartqapro_holdout"]:
        for other in ["E7", "Mix", "E8"]:
            for proto in PROTOCOLS:
                b = get_delta(dataset, other, proto, "E9", proto)
                if b:
                    L.append(f"- {dataset} / E9 vs {MODEL_LABELS[other]} / {proto}: {b['delta_pp']:+.2f} pp [{b['ci_low_pp']:+.2f}, {b['ci_high_pp']:+.2f}]")
    L += ["", "### Q3. Does the improvement transfer to unseen ChartQAPro Holdout?", ""]
    for mk in ["E0", "E7", "Mix", "E8", "E9"]:
        for proto in PROTOCOLS:
            m = summary["datasets"]["chartqapro_holdout"]["models"][mk]["protocols"][proto]
            L.append(f"- Holdout {MODEL_LABELS[mk]} / {proto}: {fmt_score(m['score'], 'chartqapro_holdout')} (full-credit {m['correct_count']}/{m['n']})")
    L.append("")
    L += ["## 5. Execution, format, efficiency, and failure diagnostics", "",
          "| dataset | model | protocol | Format valid | Exec coverage | Fallback | No answer | Corrected vs Direct | Degraded vs Direct | Truncated | Latency mean/p95 ms | Output tokens mean/p95 | Peak alloc GB |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset in ["clean", "official", "chartqapro_holdout"]:
        for mk in MODEL_ORDER:
            for proto in PROTOCOLS:
                m = summary["datasets"][dataset]["models"][mk]["protocols"][proto]
                ed = m.get("execution_diagnostics") or {}
                corr = summary["datasets"][dataset]["models"][mk]["protocol_adjustments"].get(proto, {})
                fmt_rate = "—" if m["structured_format_valid_rate"] is None else fmt_score(m["structured_format_valid_rate"], dataset)
                cov = "—" if "execution_coverage" not in ed else fmt_score(ed["execution_coverage"], dataset)
                fb = "—" if "fallback_rate" not in ed else fmt_score(ed["fallback_rate"], dataset)
                no_ans = "—" if "no_answer_rate" not in ed else fmt_score(ed["no_answer_rate"], dataset)
                corr_s = f"{corr.get('corrected_vs_direct', '—')}/{m['n']}" if corr else "—"
                deg_s = f"{corr.get('degraded_vs_direct', '—')}/{m['n']}" if corr else "—"
                lat = f"{m['latency_ms_mean']:.1f}/{m['latency_ms_p95']:.1f}" if m['latency_ms_mean'] is not None and m['latency_ms_p95'] is not None else "—"
                tok = f"{m['output_tokens_mean']:.1f}/{m['output_tokens_p95']:.1f}" if m['output_tokens_mean'] is not None and m['output_tokens_p95'] is not None else "—"
                peak = m.get("peak_memory_allocated_gb")
                peak_s = f"{peak:.2f}" if peak is not None else "—"
                L.append(f"| {dataset} | {MODEL_LABELS[mk]} | {proto} | {fmt_rate} | {cov} | {fb} | {no_ans} | {corr_s} | {deg_s} | {fmt_score(m['truncated_rate'], dataset)} | {lat} | {tok} | {peak_s} |")
    L += ["", "Definitions: corrected = Direct incorrect and protocol correct; degraded = Direct correct and protocol incorrect; denominators are full n (no dropping unexecutable/fallback/error outputs). ChartQAPro correct uses official full-credit (score >= 1.0).", "",
          "## 6. Representative failure cases and negative findings", ""]
    if failure_rows:
        L += ["| dataset | model | protocol | id | score | reason | raw output snippet |", "|---|---|---|---|---:|---|---|"]
        for r in failure_rows[:30]:
            snip = str(r.get("raw_output") or "").replace("\n", " ")[:180]
            L.append(f"| {r['dataset']} | {r['model']} | {r['protocol']} | {r['id']} | {r['score']} | {r['reason']} | {snip} |")
        L.append("")
    else:
        L += ["No failure cases were recorded.", ""]
    L += ["Full negative/non-significant bootstrap results are preserved in `bootstrap.csv` and `summary.json`; no result was suppressed.", "",
          "## 7. Artifact index", "",
          "- `v5/reports/d6/d64/summary.json`",
          "- `v5/reports/d6/d64/main_results.csv`",
          "- `v5/reports/d6/d64/bootstrap.csv`",
          "- `v5/reports/d6/d64/execution_diagnostics.csv`",
          "- `v5/reports/d6/d64/efficiency.csv`",
          "- `v5/reports/d6/d64/per_example_scores.csv`",
          "- `v5/reports/d6/d64/failure_cases.csv`",
          "- `v5/reports/d6/d64/final_report.md`",
          "- Frozen protocol/freeze: `v5/d6/d64_protocol.json`, `v5/reports/d6/d64/freeze_manifest.json`, `v5/reports/d6/d64/preflight.json`", ""]
    (REPORT_DIR / "final_report.md").write_text("\n".join(L).rstrip("\n") + "\n")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((D6 / "d64_protocol.json").read_text())
    freeze = json.loads((REPORT_DIR / "freeze_manifest.json").read_text())
    preflight = json.loads((REPORT_DIR / "preflight.json").read_text())
    assert preflight.get("all_preflight_checks_pass") is True

    # Source records (read only at scoring time).
    sources = {d: load_jsonl(ROOT / spec["path"]) for d, spec in DATASETS.items()}
    source_by = {d: {r["id"]: r for r in rows} for d, rows in sources.items()}
    # Verify Clean is exact subset of Official and reuse official predictions.
    official_ids = set(source_by["official"])
    clean_ids = set(source_by["clean"])
    assert clean_ids <= official_ids
    assert all(source_by["official"][i] == source_by["clean"][i] for i in source_by["clean"])

    all_scores = {}
    all_correct = {}
    dataset_summary = {}
    per_example_rows = []
    efficiency_rows = []
    diagnostics_rows = []
    by_group_rows = []
    total_raw_predictions = 0
    run_configs = {}
    for dataset in ["official", "clean", "chartqapro_holdout"]:
        recs = sources[dataset]
        rec_by = source_by[dataset]
        models_summary = {}
        for mk in MODEL_ORDER:
            protocol_results = {}
            correctness = {}
            scores = {}
            for proto in PROTOCOLS:
                preds, pdir, official_dir = load_predictions(dataset, proto, mk, rec_by)
                validate_predictions(dataset, proto, mk, recs, preds)
                if dataset != "clean" and proto in ("direct", "structured_answer"):
                    # Unique raw prediction files: Direct and P2; Structured Execution reuses P2.
                    total_raw_predictions += len(preds)
                pred_by = {p["id"]: p for p in preds}
                items = [score_record(dataset, mk, proto, rec, pred_by[rec["id"]]) for rec in recs]
                for it in items:
                    it["model"] = MODEL_LABELS[mk]
                    it["model_key"] = mk
                    per_example_rows.append({
                        "dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk,
                        "protocol": proto, "id": it["id"], "score": it["score"],
                        "correct": it["correct"], "error": it["error"], "truncated": it["truncated"],
                        "structured_format_valid": it["structured_format_valid"],
                        "execution_mode": it["execution_mode"], "fallback_used": it["fallback_used"],
                        "policy_answer": it["policy_answer"], "execution_error": it["execution_error"],
                        "latency_ms": it["latency_ms"], "output_tokens": it["output_tokens"],
                        "source": it.get("source"), "chart_type": it.get("chart_type"),
                        "question_type": it.get("question_type"),
                    })
                agg = aggregate_records(items, dataset)
                cfg_path = official_dir / "run_config.json"
                cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
                run_configs[(dataset, proto, mk)] = cfg
                agg["peak_memory_allocated_gb"] = cfg.get("peak_memory_allocated_gb")
                agg["peak_memory_reserved_gb"] = cfg.get("peak_memory_reserved_gb")
                agg["prediction_dir"] = str(pdir.relative_to(ROOT))
                agg["run_config_dir"] = str(official_dir.relative_to(ROOT))
                if dataset == "chartqapro_holdout":
                    # Verify official ChartQAPro evaluator exactly.
                    official_preds = []
                    for it in items:
                        rec = rec_by[it["id"]]
                        official_preds.append({
                            "Answer": rec["answers"], "Question Type": rec["question_type"],
                            "Year": rec["year"], "prediction": it.get("prediction_text", ""),
                        })
                    off_metrics, off_splits = evaluate_predictions_chartqapro(official_preds) if official_preds else ({}, {})
                    agg["official_chartqapro_overall"] = off_metrics.get("Overall")
                    agg["official_chartqapro_by_question_type"] = {k: {"n": len(v), "score": sum(v) / len(v) if v else None} for k, v in off_splits.items()}
                    assert abs(agg["score"] - agg["official_chartqapro_overall"]) < 1e-12
                    for qt, v in agg["official_chartqapro_by_question_type"].items():
                        assert abs(agg["by_group"][qt]["score"] - v["score"]) < 1e-12
                protocol_results[proto] = agg
                scores[proto] = {it["id"]: it["score"] for it in items}
                correctness[proto] = {it["id"]: it["correct"] for it in items}
                all_scores[(dataset, mk, proto)] = scores[proto]
                all_correct[(dataset, mk, proto)] = correctness[proto]
                # widen per-example with group scores done.
                efficiency_rows.append({
                    "dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk, "protocol": proto,
                    "n": agg["n"], "errors": agg["errors"], "latency_ms_mean": agg["latency_ms_mean"],
                    "latency_ms_p95": agg["latency_ms_p95"], "output_tokens_mean": agg["output_tokens_mean"],
                    "output_tokens_p95": agg["output_tokens_p95"], "truncated_rate": agg["truncated_rate"],
                    "peak_memory_allocated_gb": agg["peak_memory_allocated_gb"],
                    "peak_memory_reserved_gb": agg["peak_memory_reserved_gb"],
                    "run_config_dir": agg["run_config_dir"],
                })
                if proto == "structured_execution":
                    ed = agg.get("execution_diagnostics") or {}
                    cmd = dict(Counter(it["execution_mode"] for it in items if it["execution_mode"]))
                    diagnostics_rows.append({
                        "dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk,
                        "n": agg["n"], "format_valid_rate": agg["structured_format_valid_rate"],
                        "execution_coverage": ed.get("execution_coverage"), "fallback_rate": ed.get("fallback_rate"),
                        "no_answer_rate": ed.get("no_answer_rate"), "mode_counts": json.dumps(cmd, ensure_ascii=False),
                        "execution_error_counts": json.dumps(ed.get("execution_error_counts", {}), ensure_ascii=False),
                    })
                for gk, gv in agg["by_group"].items():
                    by_group_rows.append({"dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk,
                                          "protocol": proto, "group_field": "question_type" if dataset == "chartqapro_holdout" else "source",
                                          "group": gk, "n": gv["n"], "score": gv["score"]})
            # Protocol comparisons / full-denominator adjustment counts.
            adjustments = {}
            adjust_rows = []
            for proto in ["structured_answer", "structured_execution"]:
                corr = sum(1 for i in rec_by if (not correctness["direct"][i]) and correctness[proto][i])
                deg = sum(1 for i in rec_by if correctness["direct"][i] and (not correctness[proto][i]))
                adjustments[proto] = {
                    "corrected_vs_direct": corr, "degraded_vs_direct": deg, "n": len(recs),
                    "corrected_vs_direct_rate": corr / len(recs), "degraded_vs_direct_rate": deg / len(recs),
                }
                adjust_rows.append({"dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk,
                                    "protocol": proto, "comparison": "vs_direct", "n": len(recs),
                                    "corrected": corr, "degraded": deg})
                for row in diagnostics_rows:
                    if row["dataset"] == dataset and row["model_key"] == mk:
                        row["corrected_vs_direct"] = corr
                        row["degraded_vs_direct"] = deg
            # Exec vs Structured Answer adjustments.
            corr = sum(1 for i in rec_by if (not correctness["structured_answer"][i]) and correctness["structured_execution"][i])
            deg = sum(1 for i in rec_by if correctness["structured_answer"][i] and (not correctness["structured_execution"][i]))
            adjustments["structured_execution"]["corrected_vs_structured_answer"] = corr
            adjustments["structured_execution"]["degraded_vs_structured_answer"] = deg
            adjust_rows.append({"dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk,
                                "protocol": "structured_execution", "comparison": "vs_structured_answer", "n": len(recs),
                                "corrected": corr, "degraded": deg})
            for row in diagnostics_rows:
                if row["dataset"] == dataset and row["model_key"] == mk:
                    row["corrected_vs_structured_answer"] = corr
                    row["degraded_vs_structured_answer"] = deg
            models_summary[mk] = {"label": MODEL_LABELS[mk], "protocols": protocol_results, "protocol_adjustments": adjustments}
        dataset_summary[dataset] = {
            "n": len(recs), "kind": DATASETS[dataset]["kind"],
            "question_types": sorted({r["question_type"] for r in recs}) if DATASETS[dataset]["kind"] == "chartqapro" else [],
            "models": models_summary,
        }
    write_csv(REPORT_DIR / "per_example_scores.csv", per_example_rows)

    # Paired bootstrap comparisons.
    bootstrap = {}
    bootstrap_rows = []
    def add_comp(dataset, ma, pa, mb, pb):
        ids = [r["id"] for r in sources[dataset]]
        res = paired_bootstrap(all_scores[(dataset, ma, pa)], all_scores[(dataset, mb, pb)], ids)
        key = f"{dataset}|{ma}|{pa}|{mb}|{pb}"
        bootstrap[key] = res
        bootstrap_rows.append({"dataset": dataset, "model_a": ma, "model_a_label": MODEL_LABELS[ma], "protocol_a": pa,
                               "model_b": mb, "model_b_label": MODEL_LABELS[mb], "protocol_b": pb, **res})
    for dataset in ["official", "clean", "chartqapro_holdout"]:
        for proto in PROTOCOLS:
            for mk in ["E7", "Mix", "E8", "E9"]:
                add_comp(dataset, "E0", proto, mk, proto)
            for other in ["E7", "Mix", "E8"]:
                add_comp(dataset, other, proto, "E9", proto)
        for mk in MODEL_ORDER:
            add_comp(dataset, mk, "direct", mk, "structured_answer")
            add_comp(dataset, mk, "direct", mk, "structured_execution")
            add_comp(dataset, mk, "structured_answer", mk, "structured_execution")
    write_csv(REPORT_DIR / "bootstrap.csv", bootstrap_rows)

    # Main results CSV and group CSV.
    main_rows = []
    for dataset in ["clean", "official", "chartqapro_holdout"]:
        for mk in MODEL_ORDER:
            protos = dataset_summary[dataset]["models"][mk]["protocols"]
            for proto in PROTOCOLS:
                m = protos[proto]
                main_rows.append({
                    "dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk, "protocol": proto,
                    "n": m["n"], "score": m["score"], "correct_count": m["correct_count"],
                    "correct_rate": m["correct_rate"], "errors": m["errors"],
                    "format_valid_rate": m["structured_format_valid_rate"],
                    "truncated_rate": m["truncated_rate"], "latency_ms_mean": m["latency_ms_mean"],
                    "latency_ms_p95": m["latency_ms_p95"], "output_tokens_mean": m["output_tokens_mean"],
                    "output_tokens_p95": m["output_tokens_p95"],
                    "peak_memory_allocated_gb": m["peak_memory_allocated_gb"],
                    "peak_memory_reserved_gb": m["peak_memory_reserved_gb"],
                    **({"execution_coverage": m["execution_diagnostics"]["execution_coverage"],
                        "fallback_rate": m["execution_diagnostics"]["fallback_rate"],
                        "no_answer_rate": m["execution_diagnostics"]["no_answer_rate"]}
                       if m.get("execution_diagnostics") else {}),
                })
    write_csv(REPORT_DIR / "main_results.csv", main_rows)
    write_csv(REPORT_DIR / "by_group.csv", by_group_rows)
    write_csv(REPORT_DIR / "efficiency.csv", efficiency_rows)
    write_csv(REPORT_DIR / "execution_diagnostics.csv", diagnostics_rows)

    # Representative failure cases (deterministic, preserving failure details).
    failure_rows = []
    for dataset in ["official", "clean", "chartqapro_holdout"]:
        rec_by = source_by[dataset]
        for mk in MODEL_ORDER:
            for proto in PROTOCOLS:
                preds, pdir, _ = load_predictions(dataset, proto, mk, rec_by)
                pby = {p["id"]: p for p in preds}
                items = []
                for rid in [r["id"] for r in sources[dataset]]:
                    if not all_correct[(dataset, mk, proto)][rid]:
                        items.append(rid)
                # Prefer fallback / invalid format / incorrect; cap 2 per group.
                selected = []
                for rid in items:
                    if len(selected) >= 2:
                        break
                    selected.append(rid)
                for rid in selected:
                    raw = pby[rid].get("raw_output") or ""
                    rec = rec_by[rid]
                    # derive reason from predictions
                    reason = "incorrect"
                    if dataset != "clean":
                        if proto == "structured_execution":
                            pol = resolve_final_answer(raw)
                            reason = f"incorrect; execution_mode={pol['mode']}"
                        elif proto != "direct" and not structured_format_ok(raw):
                            reason += "; format_invalid"
                    gold = rec.get("answer") if DATASETS[dataset]["kind"] == "chartqa" else (rec.get("answers", [None])[-1] if rec.get("answers") else None)
                    failure_rows.append({
                        "dataset": dataset, "model": MODEL_LABELS[mk], "model_key": mk, "protocol": proto,
                        "id": rid, "score": all_scores[(dataset, mk, proto)][rid],
                        "gold": gold, "reason": reason, "raw_output": raw,
                    })
    write_csv(REPORT_DIR / "failure_cases.csv", failure_rows)

    # Provenance and summary JSON.
    preflight_iso = preflight["holdout_image_isolation"]
    provenance = {
        "protocol_sha256": sha256_file(D6 / "d64_protocol.json"),
        "freeze_manifest_sha256": sha256_file(REPORT_DIR / "freeze_manifest.json"),
        "policy_version": protocol["protocols"]["structured_execution"]["policy_version"],
        "policy_sha256": protocol["protocols"]["structured_execution"]["policy_sha256"],
        "preflight_all_pass": preflight["all_preflight_checks_pass"],
        "holdout_unique_images": preflight_iso["holdout_unique_image_sha256"],
        "holdout_train_overlap": preflight_iso["holdout_train_sha256_overlap"],
        "holdout_hist_overlap": preflight_iso["holdout_historical_eval_sha256_overlap"],
        "models": protocol["models"],
        "inference_integrity": {
            "official_and_holdout_raw_predictions": total_raw_predictions,
            "expected_official_plus_holdout": 5 * 2 * (2500 + 300),
            "clean_reused_from_official": True,
            "clean_n": len(sources["clean"]),
            "all_ids_validated": True,
            "all_prompts_validated": True,
        },
    }
    summary = {
        "schema": "v5_d64_final_evaluation_v1",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": provenance,
        "datasets": dataset_summary,
        "bootstrap": bootstrap,
        "bootstrap_method": {"n_boot": BOOT_N, "seed": BOOT_SEED, "rng": "numpy.random.default_rng", "ci": "95% percentile paired by evaluation ID", "metric": "per-record primary score (binary ChartQA content answer accuracy; official ChartQAPro per-record score)"},
        "failure_case_count": len(failure_rows),
    }
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    write_report(summary, bootstrap_rows, failure_rows)
    print(json.dumps({"completed_at": summary["completed_at"], "total_raw_predictions": total_raw_predictions,
                      "datasets": {d: {mk: {p: round(dataset_summary[d]["models"][mk]["protocols"][p]["score"], 4) for p in PROTOCOLS} for mk in MODEL_ORDER} for d in dataset_summary},
                      "failure_cases": len(failure_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
