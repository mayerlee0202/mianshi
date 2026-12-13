#!/usr/bin/env python3
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CHARTQA_VAL = DATA_ROOT / "ChartQA" / "ChartQA Dataset" / "val"
DEFAULT_MANIFEST = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
DEFAULT_OUT = DATA_ROOT / "processed" / "oracle_crops"
SCALE_CANDIDATES = [1.0, 100.0, 0.01, 1000.0, 0.001]
TOLERANCES = [0.005, 0.02, 0.05]
MIN_CROP_SIDE = 96
MAX_AREA_RATIO = 0.75


def parse_num(s):
    if s is None:
        return None
    x = str(s).strip()
    if not x:
        return None
    if x.endswith("%"):
        x = x[:-1].strip()
    x = x.replace(",", "")
    x = re.sub(r"[$€£¥]", "", x)
    x = x.lstrip("~≈")
    try:
        return float(x)
    except ValueError:
        return None


def norm_label(s):
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def gold_parts(gold):
    s = str(gold).strip()
    if s.startswith("[") and s.endswith("]"):
        parts = [p.strip() for p in s[1:-1].split(",")]
        return [p for p in parts if p]
    return [s]


def numeric_match(gold_value, ann):
    chart_type = ann.get("type")
    models = ann.get("models")
    if isinstance(models, dict):
        models = list(models.values())
    if not isinstance(models, list) or not models:
        return None, None, None
    best = None
    for tol in TOLERANCES:
        boxes = []
        detail = []
        for mi, m in enumerate(models):
            if not isinstance(m, dict):
                continue
            if chart_type == "pie":
                v = parse_num(m.get("value"))
                if v is not None:
                    for scale in SCALE_CANDIDATES:
                        target = gold_value * scale
                        if abs(v - target) <= tol * max(abs(v), abs(target), 1e-9):
                            b = m.get("bbox")
                            if b:
                                boxes.append(b)
                            tb = m.get("text_bbox")
                            if tb:
                                boxes.append(tb)
                            detail.append({"value": v, "scale": scale, "tol": tol, "label": m.get("text_label")})
                            break
            else:
                ys = m.get("y") or []
                bs = m.get("bboxes") or []
                for pi, raw in enumerate(ys):
                    v = parse_num(raw)
                    if v is None or pi >= len(bs):
                        continue
                    for scale in SCALE_CANDIDATES:
                        target = gold_value * scale
                        if abs(v - target) <= tol * max(abs(v), abs(target), 1e-9):
                            boxes.append(bs[pi])
                            detail.append(
                                {
                                    "value": v,
                                    "scale": scale,
                                    "tol": tol,
                                    "model": m.get("name"),
                                    "index": pi,
                                }
                            )
                            break
        if boxes:
            best = (boxes, detail, {"tolerance": tol, "n_matches": len(boxes)})
            break
    return best


def text_match(gold, ann):
    parts = gold_parts(gold)
    targets = {norm_label(p) for p in parts if norm_label(p)}
    chart_type = ann.get("type")
    models = ann.get("models")
    if isinstance(models, dict):
        models = list(models.values())
    boxes = []
    detail = []

    if chart_type == "pie" and isinstance(models, list):
        for m in models:
            if not isinstance(m, dict):
                continue
            label = norm_label(m.get("text_label", ""))
            if label and label in targets:
                if m.get("bbox"):
                    boxes.append(m["bbox"])
                if m.get("text_bbox"):
                    boxes.append(m["text_bbox"])
                detail.append({"source": "pie_text_label", "text": m.get("text_label")})

    gfi = ann.get("general_figure_info") or {}
    legend = gfi.get("legend") or {}
    for item in legend.get("items") or []:
        texts = [item.get("model"), (item.get("label") or {}).get("text")]
        for t in texts:
            if t and norm_label(t) in targets:
                if item.get("preview"):
                    boxes.append(item["preview"]["bbox"])
                if item.get("label") and item["label"].get("bbox"):
                    boxes.append(item["label"]["bbox"])
                detail.append({"source": "legend", "text": t})
                break

    if isinstance(models, list):
        for m in models:
            if not isinstance(m, dict):
                continue
            labels = m.get("labels") or []
            xs = m.get("x") or []
            bs = m.get("bboxes") or []
            for pi in range(min(len(bs), max(len(labels), len(xs)))):
                texts = []
                if pi < len(labels):
                    texts.append(labels[pi])
                if pi < len(xs):
                    texts.append(xs[pi])
                if any(t is not None and norm_label(t) in targets for t in texts):
                    boxes.append(bs[pi])
                    detail.append({"source": "point_label", "text": texts})
                    break

    if boxes:
        return boxes, detail, {"n_matches": len(boxes), "parts": parts}
    return None, None, None


def union_box(boxes):
    x1 = min(b["x"] for b in boxes)
    y1 = min(b["y"] for b in boxes)
    x2 = max(b["x"] + b["w"] for b in boxes)
    y2 = max(b["y"] + b["h"] for b in boxes)
    return x1, y1, x2, y2


def make_crop_box(boxes, W, H):
    x1, y1, x2, y2 = union_box(boxes)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = max(24.0, 0.5 * bw)
    pad_y = max(24.0, 0.25 * bh)
    cx1 = max(0.0, x1 - pad_x)
    cy1 = max(0.0, y1 - pad_y)
    cx2 = min(float(W), x2 + pad_x)
    cy2 = min(float(H), y2 + pad_y)
    if cx2 - cx1 < MIN_CROP_SIDE:
        mid = (cx1 + cx2) / 2
        cx1 = max(0.0, mid - MIN_CROP_SIDE / 2)
        cx2 = min(float(W), cx1 + MIN_CROP_SIDE)
    if cy2 - cy1 < MIN_CROP_SIDE:
        mid = (cy1 + cy2) / 2
        cy1 = max(0.0, mid - MIN_CROP_SIDE / 2)
        cy2 = min(float(H), cy1 + MIN_CROP_SIDE)
    return cx1, cy1, cx2, cy2


def describe_position(box, W, H):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / W
    cy = (y1 + y2) / 2 / H
    horiz = "left" if cx < 0.34 else "right" if cx > 0.66 else "center"
    vert = "top" if cy < 0.34 else "bottom" if cy > 0.66 else "middle"
    return (
        f"{vert}-{horiz} region, normalized x [{x1 / W:.2f}, {x2 / W:.2f}], "
        f"y [{y1 / H:.2f}, {y2 / H:.2f}]"
    )


def match_sample(record, ann_dir):
    ann_path = ann_dir / f"{record['chart_id']}.json"
    if not ann_path.exists():
        return {"status": "no_annotation"}
    try:
        ann = json.loads(ann_path.read_text())
    except Exception as e:
        return {"status": "bad_annotation", "error": f"{type(e).__name__}: {e}"}

    gold = record["answer"]
    gv = parse_num(gold)
    if gv is not None:
        res = numeric_match(gv, ann)
        if res and res[0]:
            boxes, detail, meta = res
            return {
                "status": "matched",
                "method": "numeric",
                "boxes": boxes,
                "detail": detail,
                "meta": meta,
            }
    res = text_match(gold, ann)
    if res and res[0]:
        boxes, detail, meta = res
        return {
            "status": "matched",
            "method": "text",
            "boxes": boxes,
            "detail": detail,
            "meta": meta,
        }
    return {"status": "no_match"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in open(args.manifest) if line.strip()]
    ann_dir = CHARTQA_VAL / "annotations"

    results = []
    status_counts = Counter()
    method_counts = Counter()
    coverage_by = defaultdict(lambda: Counter())
    for r in records:
        img_path = DATA_ROOT / r["image"]
        with Image.open(img_path) as im:
            W, H = im.size
            match = match_sample(r, ann_dir)
            row = {
                "id": r["id"],
                "source": r["source"],
                "chart_type": r["chart_type"],
                "gold": r["answer"],
                "status": match["status"],
                "full_width": W,
                "full_height": H,
                "crop_path": None,
                "crop_box": None,
                "crop_width": None,
                "crop_height": None,
                "crop_area_ratio": None,
                "position": None,
                "method": match.get("method"),
                "detail": match.get("detail"),
                "meta": match.get("meta"),
            }
            if match["status"] == "matched":
                box = make_crop_box(match["boxes"], W, H)
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                ratio = ((x2 - x1) * (y2 - y1)) / (W * H)
                if ratio <= MAX_AREA_RATIO and (x2 - x1) >= 16 and (y2 - y1) >= 16:
                    rel = Path("processed") / "oracle_crops" / "crops" / f"{r['id']}.png"
                    out_path = DATA_ROOT / rel
                    im.crop((x1, y1, x2, y2)).save(out_path)
                    row.update(
                        {
                            "status": "cropped",
                            "crop_path": str(rel),
                            "crop_box": [x1, y1, x2, y2],
                            "crop_width": x2 - x1,
                            "crop_height": y2 - y1,
                            "crop_area_ratio": round(ratio, 4),
                            "position": describe_position((x1, y1, x2, y2), W, H),
                        }
                    )
                else:
                    row["status"] = "crop_too_large"
            results.append(row)
            status_counts[row["status"]] += 1
            if row["status"] == "cropped":
                method_counts[row["method"]] += 1
            coverage_by[f"{r['source']}|{r['chart_type']}"][row["status"]] += 1

    manifest_path = out_dir / "oracle_crop_manifest.jsonl"
    with open(manifest_path, "w") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    cropped = [r for r in results if r["status"] == "cropped"]
    ratios = [r["crop_area_ratio"] for r in cropped]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(Path(args.manifest)),
        "n_samples": len(records),
        "status_counts": dict(status_counts),
        "method_counts": dict(method_counts),
        "coverage": round(len(cropped) / len(records), 4),
        "by_source_type": {k: dict(v) for k, v in sorted(coverage_by.items())},
        "crop_area_ratio": {
            "min": min(ratios) if ratios else None,
            "median": float(sorted(ratios)[len(ratios) // 2]) if ratios else None,
            "max": max(ratios) if ratios else None,
        },
        "crop_size": {
            "median_w": float(sorted(r["crop_width"] for r in cropped)[len(cropped) // 2]) if cropped else None,
            "median_h": float(sorted(r["crop_height"] for r in cropped)[len(cropped) // 2]) if cropped else None,
        },
        "notes": [
            "oracle crops are derived from ChartQA val annotations",
            "numeric matches allow scale factors 1, 100, 0.01, 1000, 0.001",
            "text matches use pie labels, legend items, and point labels",
            "no_match samples fall back to full image in inference",
        ],
    }
    (out_dir / "oracle_crop_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
