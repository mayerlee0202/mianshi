#!/usr/bin/env python3
import re

NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
TAG_RE = re.compile(r"<[^>]+>")
UNIT_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
UNIT_ALIASES = {
    "k": "thousand",
    "m": "million",
    "g": "billion",
    "b": "billion",
    "thousand": "thousand",
    "million": "million",
    "billion": "billion",
    "%": "percent",
    "percent": "percent",
    "percentage": "percent",
    "pp": "pp",
    "percentage point": "pp",
    "percentage points": "pp",
}


def norm_text(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def strip_tags(text):
    return TAG_RE.sub(" ", str(text or ""))


def parse_value(text):
    s = strip_tags(text)
    matches = list(NUM_RE.finditer(s))
    if not matches:
        return None
    m = matches[-1]
    raw = m.group(0).replace(",", "")
    try:
        value = float(raw)
    except ValueError:
        return None
    tail = s[m.end() : m.end() + 24].strip().lower()
    unit = None
    if tail.startswith("%"):
        unit = "percent"
    elif re.match(r"^percentage\s+points?\b", tail):
        unit = "pp"
    elif re.match(r"^pp\b", tail):
        unit = "pp"
    else:
        m2 = re.match(r"^(thousand|million|billion)\b", tail)
        if m2:
            unit = m2.group(1)
        else:
            m3 = re.match(r"^([kmgb])\b", tail)
            if m3:
                unit = UNIT_ALIASES[m3.group(1)]
    return {"value": value, "unit": unit, "raw": m.group(0), "tail": tail}


def _close(a, b, tol=0.05):
    if a is None or b is None:
        return False
    if a == 0:
        return abs(b) <= 1e-9
    return abs(a - b) / abs(a) <= tol


def answer_correct(gold, pred):
    g = parse_value(gold)
    p = parse_value(pred)
    if g is not None and p is not None:
        return _close(g["value"], p["value"])
    return norm_text(gold) == norm_text(pred)


def unit_aware_correct(gold, pred, question=""):
    g = parse_value(gold)
    p = parse_value(pred)
    if g is None or p is None:
        ok = norm_text(gold) == norm_text(pred)
        return ok, "non_numeric" if not ok else "none", False
    gv, pv = g["value"], p["value"]
    gu, pu = g["unit"], p["unit"]
    if gu == pu:
        return _close(gv, pv), "none", False
    if gu is None and pu is None:
        return _close(gv, pv), "none", False
    if gu is None:
        if _close(gv, pv):
            return True, f"implicit_{pu}", True
        if pu == "percent" and _close(gv, pv / 100.0):
            return True, "percent_scale", True
        if pu in UNIT_SCALE and _close(gv, pv * UNIT_SCALE[pu]):
            return True, f"{pu}_scale", True
        return False, "unit_mismatch", True
    if pu is None:
        if _close(gv, pv):
            return True, f"implicit_{gu}", True
        if gu == "percent" and _close(gv / 100.0, pv):
            return True, "percent_scale", True
        if gu in UNIT_SCALE and _close(gv * UNIT_SCALE[gu], pv):
            return True, f"{gu}_scale", True
        return False, "unit_mismatch", True
    if gu in UNIT_SCALE and pu in UNIT_SCALE:
        return _close(gv * UNIT_SCALE[gu], pv * UNIT_SCALE[pu]), "scale_convert", True
    return False, "unit_mismatch", True


def strict_joint(unit_ok, format_ok, truncated):
    return bool(unit_ok and format_ok and not truncated)
