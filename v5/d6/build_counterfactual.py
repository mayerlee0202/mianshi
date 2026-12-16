#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import random
import re
import textwrap
from decimal import Decimal
from pathlib import Path

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("/mnt/hdd/lhy/mianshi")
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import display_tolerance  # noqa: E402


def disjoint_5pct(ans0, ans1):
    x, y = float(ans0), float(ans1)
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    def radius(v):
        return 1e-9 if v == 0 else 0.05 * abs(v)
    return abs(x - y) > radius(x) + radius(y) + 1e-9
OUT = ROOT / "v5/d6"
IMG_DIR = OUT / "counterfactual_images"
TRAIN_IMG = DATA / "ChartQA/ChartQA Dataset/train/png"
TRAIN_TABLE = DATA / "ChartQA/ChartQA Dataset/train/tables"
OPERATIONS = ["sum", "difference", "average", "ratio"]
OPS_NEEDED = {op: 10 for op in OPERATIONS}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_lines(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def excluded_sources():
    ex_images = set()
    ex_shas = set()
    for p in ROOT.glob("v5/manifests/mix_index.jsonl"):
        for r in load_lines(p):
            ex_images.add(r.get("image", ""))
            ex_shas.add(r.get("image_sha256", ""))
    for rel in ["v4/data/h_full_300.jsonl", "v4/manifests/v3/val_selection_P0.jsonl", "v5/manifests/verified37_source.jsonl", "data/processed/dev_300/dev_300.jsonl"]:
        p = ROOT / rel
        if p.exists():
            for r in load_lines(p):
                if r.get("image"):
                    ex_images.add(r["image"])
                if r.get("image_sha256"):
                    ex_shas.add(r["image_sha256"])
    return ex_images, ex_shas


def parse_table(path):
    try:
        rows = list(csv.reader(open(path, errors="ignore")))
    except Exception:
        return None
    if len(rows) < 3 or len(rows[0]) < 2:
        return None
    header = [x.strip() for x in rows[0]]
    data = []
    for row in rows[1:]:
        if not row or not str(row[0]).strip():
            continue
        vals = []
        ok = False
        for cell in row[1:]:
            try:
                v = float(str(cell).strip().replace(",", ""))
                if math.isfinite(v):
                    vals.append(v); ok = True
                else:
                    vals.append(None)
            except Exception:
                vals.append(None)
        if ok:
            data.append((str(row[0]).strip(), vals))
    if len(data) < 2:
        return None
    return header, data


def fmt_answer(x):
    return f"{x:.2f}"


def fmt_label(v):
    """Fixed-point decimal display without scientific notation or noise zeros."""
    d = Decimal(str(v))
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("", "-0"):
        s = "0"
    return s


def render(values, labels, series, path, ylim, title):
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=120)
    x = list(range(len(values)))
    colors = ["#4C78A8" if i % 2 == 0 else "#72B7B2" for i in range(len(values))]
    bars = ax.bar(x, values, color=colors)
    ax.set_xticks(x)
    # Preserve the complete labels; wrap rather than truncating so the chart
    # and the question use the same category strings.
    ax.set_xticklabels([textwrap.fill(str(l), width=18) for l in labels], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(textwrap.fill(series or "Value", width=32), fontsize=9)
    ax.set_title(textwrap.fill(title, width=62), fontsize=11)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(["Series"], loc="upper right", frameon=False)
    display = [fmt_label(v) for v in values]
    chosen = None
    texts = []
    for fs in [8.0, 7.0, 6.0, 5.0, 4.0, 3.2, 2.5]:
        for t in texts:
            t.remove()
        texts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (ylim[1] - ylim[0]) * 0.015, display[k], ha="center", va="bottom", fontsize=fs) for k, b in enumerate(bars)]
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer)
        boxes = [t.get_window_extent(renderer) for t in texts]
        inside = all(b.x0 >= ax_box.x0 - 0.5 and b.x1 <= ax_box.x1 + 0.5 and b.y0 >= ax_box.y0 - 0.5 and b.y1 <= ax_box.y1 + 0.5 for b in boxes)
        overlapping = any(boxes[i].overlaps(boxes[j]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)))
        if inside and not overlapping:
            chosen = (fs, inside, not overlapping)
            break
    if chosen is None:
        # Retain the smallest render and report failure to the audit.
        chosen = (2.5, bool(inside), not bool(overlapping))
    fig.savefig(path)
    plt.close(fig)
    layout = {
        "display_values": display,
        "font_size": chosen[0],
        "labels_inside_axes": bool(chosen[1]),
        "labels_non_overlapping": bool(chosen[2]),
        "label_layout_ok": bool(chosen[1] and chosen[2]),
        "max_label_chars": max((len(x) for x in display), default=0),
    }
    return display, layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "counterfactual_manifest.jsonl"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    (IMG_DIR / "original").mkdir(exist_ok=True)
    (IMG_DIR / "counterfactual").mkdir(exist_ok=True)
    ex_images, ex_shas = excluded_sources()
    candidates = []
    for p in sorted(TRAIN_IMG.glob("*.png")):
        rel = str(p.relative_to(DATA))
        if rel in ex_images:
            continue
        if sha(p) in ex_shas:
            continue
        table = TRAIN_TABLE / (p.stem + ".csv")
        if table.exists():
            candidates.append((p, table))
    rng = random.Random(20261215)
    rng.shuffle(candidates)
    manifest = []
    used_parents = set()
    op_counts = {op: 0 for op in OPERATIONS}
    for op in OPERATIONS:
        for img, table in candidates:
            if op_counts[op] >= OPS_NEEDED[op]:
                break
            img_rel = str(img.relative_to(DATA))
            if img_rel in used_parents:
                continue
            parent_sha = sha(img)
            if parent_sha in used_parents:
                continue
            parsed = parse_table(table)
            if not parsed:
                continue
            header, data = parsed
            # Pick a numeric column with at least two positive values in the
            # first readable subset of rows.
            chosen = None
            for col in range(1, len(header)):
                sub = [(cat, vals[col - 1]) for cat, vals in data if len(vals) >= col and vals[col - 1] is not None and vals[col - 1] > 0]
                if len(sub) >= 2:
                    chosen = (col, sub[:8])
                    break
            if chosen is None:
                continue
            col, sub = chosen
            labels = [x[0] for x in sub]
            if len(set(labels)) < 2:
                continue
            series = header[col] if col < len(header) and header[col] else "Value"
            # Try a few category pairs and deltas to guarantee non-overlapping answer intervals.
            found = None
            pairs = [(i, j) for i in range(len(sub)) for j in range(i + 1, len(sub))]
            rng.shuffle(pairs)
            for i, j in pairs[:6]:
                v1, v2 = sub[i][1], sub[j][1]
                for mult in [0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]:
                    delta = max(abs(v1) * mult, 1.0)
                    cf1 = round(v1 + delta, 2)
                    if cf1 == v1:
                        continue
                    if op == "sum":
                        a0, a1 = v1 + v2, cf1 + v2
                    elif op == "difference":
                        a0, a1 = abs(v1 - v2), abs(cf1 - v2)
                    elif op == "average":
                        a0, a1 = (v1 + v2) / 2.0, (cf1 + v2) / 2.0
                    elif op == "ratio":
                        if abs(v2) < 1e-9: continue
                        a0, a1 = v1 / v2, cf1 / v2
                    else:
                        continue
                    tol0 = display_tolerance(fmt_answer(a0))
                    tol1 = display_tolerance(fmt_answer(a1))
                    strict_sep = abs(a0 - a1) > tol0 + tol1 + 1e-6
                    ans0, ans1 = fmt_answer(a0), fmt_answer(a1)
                    # Use the actual 5% relative tolerance interval disjointness
                    # check, plus the strict display-precision check.
                    actual_sep = disjoint_5pct(ans0, ans1)
                    if strict_sep and actual_sep:
                        found = (i, j, v1, v2, cf1, a0, a1, tol0, tol1)
                        break
                if found: break
            if not found:
                continue
            i, j, v1, v2, cf1, a0, a1, tol0, tol1 = found
            # Original/immodified chart pair: same labels, same series, same
            # axis limits, same renderer; only one table value changes.
            vals_orig = [x[1] for x in sub]
            vals_cf = list(vals_orig); vals_cf[i] = cf1
            all_vals = vals_orig + vals_cf
            ylo = min(0.0, min(all_vals) * 1.15)
            yhi = max(all_vals) * 1.18
            if yhi <= ylo: yhi = ylo + 1.0
            title = series
            pid = f"cf_{op}_{op_counts[op]+1:02d}"
            orig_path = IMG_DIR / "original" / f"{pid}.png"
            cf_path = IMG_DIR / "counterfactual" / f"{pid}.png"
            disp_orig, layout_orig = render(vals_orig, labels, series, orig_path, (ylo, yhi), title)
            disp_cf, layout_cf = render(vals_cf, labels, series, cf_path, (ylo, yhi), title)
            if op == "sum":
                question = f"What is the sum of {labels[i]} and {labels[j]} in the {series} series?"
            elif op == "difference":
                question = f"What is the difference between {labels[i]} and {labels[j]} in the {series} series?"
            elif op == "average":
                question = f"What is the average of {labels[i]} and {labels[j]} in the {series} series?"
            else:
                question = f"What is the ratio of {labels[i]} to {labels[j]} in the {series} series?"
            im1, im2 = Image.open(orig_path), Image.open(cf_path)
            size_ok = im1.size == im2.size and im1.size[0] >= 700 and im1.size[1] >= 400
            nonblank = orig_path.stat().st_size > 5000 and cf_path.stat().st_size > 5000
            manifest.append({
                "pair_id": pid, "operation": op, "question": question,
                "parent_chart_id": parent_sha, "source_image": img_rel, "source_table": str(table.relative_to(DATA)),
                "original_image": str(orig_path.relative_to(ROOT)), "counterfactual_image": str(cf_path.relative_to(ROOT)),
                "series": series, "categories": labels,
                "target_category": labels[i], "non_target_category": labels[j],
                "target_operand_index": i, "original_value": v1, "counterfactual_value": cf1, "non_target_value": v2,
                "original_values": {labels[k]: vals_orig[k] for k in range(len(labels))},
                "counterfactual_values": {labels[k]: vals_cf[k] for k in range(len(labels))},
                "original_display_values": {labels[k]: disp_orig[k] for k in range(len(labels))},
                "counterfactual_display_values": {labels[k]: disp_cf[k] for k in range(len(labels))},
                "layout": {"original": layout_orig, "counterfactual": layout_cf},
                "original_answer": fmt_answer(a0), "counterfactual_answer": fmt_answer(a1),
                "original_answer_value": a0, "counterfactual_answer_value": a1,
                "tolerance_original": tol0, "tolerance_counterfactual": tol1,
                "nonoverlap_verified": bool(abs(a0 - a1) > tol0 + tol1 + 1e-6),
                "nonoverlap_5pct_verified": bool(disjoint_5pct(fmt_answer(a0), fmt_answer(a1))),
                "constant_answer_cannot_pass_both": bool(disjoint_5pct(fmt_answer(a0), fmt_answer(a1))),
                "rendered_title": series,
                "title_is_series_only": bool(title == series),
                "single_operand_changed": bool(sum(vals_orig[k] != vals_cf[k] for k in range(len(labels))) == 1),
                "same_renderer": "matplotlib_bar_v1_v2",
                "readability_checked": bool(size_ok and nonblank and all(l in question for l in [labels[i], labels[j]]) and (series in question) and layout_orig["label_layout_ok"] and layout_cf["label_layout_ok"]),
                "readability_checks": {"image_size_equal": bool(im1.size == im2.size), "min_size": bool(im1.size[0] >= 700 and im1.size[1] >= 400), "nonblank": bool(nonblank), "labels_untruncated_in_question": bool(all(l in question for l in [labels[i], labels[j]]) and (series in question)), "value_labels_inside_axes": bool(layout_orig["labels_inside_axes"] and layout_cf["labels_inside_axes"]), "value_labels_non_overlapping": bool(layout_orig["labels_non_overlapping"] and layout_cf["labels_non_overlapping"])},
                "question_unique": True, "split": "counterfactual_prep",
            })
            used_parents.add(img_rel); used_parents.add(parent_sha)
            op_counts[op] += 1
    # Verify counts and uniqueness.
    if len(manifest) != 40 or any(op_counts[op] != 10 for op in OPERATIONS):
        raise RuntimeError(f"expected 40 pairs (10/op), got {len(manifest)} {op_counts}")
    questions = [r["question"] for r in manifest]
    if len(set(questions)) != len(questions):
        raise RuntimeError("duplicate counterfactual question")
    for r in manifest:
        if not all(r[k] for k in ["nonoverlap_verified", "nonoverlap_5pct_verified", "constant_answer_cannot_pass_both", "single_operand_changed", "readability_checked", "title_is_series_only"]):
            raise RuntimeError(f"check failed {r['pair_id']}")
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest))
    # Human-review HTML with original/counterfactual pairs and full labels.
    import html
    cards = []
    for r in manifest:
        cards.append(
            "<section class='pair'>"
            f"<h2>{html.escape(r['pair_id'])} &middot; {html.escape(r['operation'])}</h2>"
            f"<p class='q'>{html.escape(r['question'])}</p>"
            "<div class='imgs'>"
            f"<figure><img src='counterfactual_images/original/{r['pair_id']}.png'><figcaption>Original: {html.escape(r['original_answer'])}</figcaption></figure>"
            f"<figure><img src='counterfactual_images/counterfactual/{r['pair_id']}.png'><figcaption>Counterfactual: {html.escape(r['counterfactual_answer'])}</figcaption></figure>"
            "</div>"
            f"<p class='meta'>changed {html.escape(r['target_category'])}: display {html.escape(r['original_display_values'][r['target_category']])} -> {html.escape(r['counterfactual_display_values'][r['target_category']])}; non-target {html.escape(r['non_target_category'])}={html.escape(r['original_display_values'][r['non_target_category']])}; series={html.escape(r['series'])}</p>"
            "</section>"
        )
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>D6 counterfactual review</title>"
            "<style>body{font-family:sans-serif;max-width:1200px;margin:auto;padding:20px}.pair{border-top:2px solid #ccc;padding:16px 0}.imgs{display:flex;gap:20px;flex-wrap:wrap}figure{margin:0;max-width:560px}img{max-width:100%;height:auto}.q{font-size:18px}.meta{color:#555}</style></head><body>"
            "<h1>D6 counterfactual visual review (40 pairs)</h1><p>Generated for human readability inspection; no final test data is included.</p>"
            + "".join(cards) + "</body></html>")
    (OUT / "counterfactual_review.html").write_text(page)
    print(json.dumps({"n": len(manifest), "by_operation": op_counts, "unique_questions": len(set(questions)), "excluded_parents_checked": True, "nonoverlap_5pct": sum(r["nonoverlap_5pct_verified"] for r in manifest)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
