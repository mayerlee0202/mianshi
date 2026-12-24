#!/usr/bin/env python3
"""OCR cache for all current E10 training lookup images (for full lookup audit)."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
CACHE = V6 / "reports/e10_lookup_ocr_cache.json"
_OCR = None


def worker(path):
    global _OCR
    from rapidocr_onnxruntime import RapidOCR
    if _OCR is None:
        _OCR = RapidOCR()
    try:
        res, _ = _OCR(path)
        items = []
        for x in res or []:
            try:
                box = x[0]
                text = str(x[1])
                conf = float(x[2]) if len(x) > 2 else None
                items.append({"text": text, "conf": conf, "box": [[float(p[0]), float(p[1])] for p in box]})
            except Exception:
                pass
        return path, {"items": items, "error": None}
    except Exception as e:
        return path, {"items": [], "error": f"{type(e).__name__}: {e}"}


def main():
    idx = [json.loads(l) for l in open(V6 / "manifests/e10_a_index.jsonl") if l.strip()]
    images = sorted({str(ROOT / "data" / r["image"]) for r in idx if r["task_type"] == "lookup"})
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [p for p in images if p not in cache or cache[p].get("error")]
    print("images", len(images), "todo", len(todo), flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=16) as ex:
            for i, (path, val) in enumerate(ex.map(worker, todo), 1):
                cache[path] = val
                if i % 50 == 0:
                    print(i, "/", len(todo), flush=True)
                    CACHE.write_text(json.dumps(cache, ensure_ascii=False))
        CACHE.write_text(json.dumps(cache, ensure_ascii=False))
    errs = sum(1 for p in images if cache.get(p, {}).get("error"))
    print("done cached", len([p for p in images if p in cache]), "errors", errs)


if __name__ == "__main__":
    main()
