#!/usr/bin/env python3
"""Minimal E10 compatibility helpers for E9 segment/field loss.

E10-A (lookup/calc/natural) is compatible with v5 E9 loss as-is.
E10-B adds a leading <plan>...</plan> tag, which v5 segment_from_labels
currently leaves unsupervised and rejects as "token outside segment".
This wrapper recognizes the plan tag and assigns its tokens to the existing
ANSWER segment (id=2), so plan tokens are supervised with the existing answer
weight (0.50) and no new loss hyperparameter or field weight is introduced.
"""
import re
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v5.segment_loss import TAG_PATTERN as V5_TAG_PATTERN

PLAN_TAG_PATTERN = re.compile(r"<plan>.*?</plan>|<evidence>.*?</evidence>|<expression>.*?</expression>|<answer>.*?</answer>", flags=re.S)


def tags_with_plan(text):
    return [(m.group(0), m.start()) for m in PLAN_TAG_PATTERN.finditer(text or "")]


def segment_from_labels_with_plan(labels, tokenizer, require_all=False):
    """Same as v5.segment_from_labels, plus optional <plan> mapped to segment 2.

    Args:
      labels: [B, L] token labels with -100 for non-target tokens.
      tokenizer: tokenizer with decode and offset_mapping support.
      require_all: if true, require evidence/expression/answer tags; plan is optional.
    """
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)
    batch, seq = labels.shape
    out = torch.full((batch, seq), -1, dtype=torch.long)
    for b in range(batch):
        ids = [int(x) for x in labels[b].tolist() if int(x) != -100]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        char_seg = [-1] * len(text)
        present = set()
        plan_spans = []
        last_end = 0
        for m in PLAN_TAG_PATTERN.finditer(text):
            tag_text = m.group(0)
            if tag_text.startswith("<plan>"):
                seg = 2  # existing ANSWER segment; no new loss hyperparameter
                plan_spans.append((m.start(), m.end()))
            else:
                seg = 0 if tag_text.startswith("<evidence>") else (1 if tag_text.startswith("<expression>") else 2)
                present.add(seg)
            for i in range(m.start(), m.end()):
                char_seg[i] = seg
            last_end = max(last_end, m.end())
        if not present:
            raise ValueError(f"sample {b}: no process or answer tags found")
        if require_all and present != {0, 1, 2}:
            raise ValueError(f"sample {b}: missing segments {sorted(present)}")
        for i in range(last_end, len(text)):
            if char_seg[i] == -1:
                char_seg[i] = 2
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tok_ids = enc["input_ids"]
        offsets = enc.get("offset_mapping")
        if tok_ids != ids or offsets is None or len(offsets) != len(ids):
            raise ValueError(f"sample {b}: full-text tokenization does not match labels")
        seg_ids = []
        for (start, end), tid in zip(offsets, ids):
            if end > start:
                seg = char_seg[end - 1]
            else:
                seg = 2
            if seg < 0:
                raise ValueError(f"sample {b}: token outside segment")
            seg_ids.append(seg)
        positions = torch.where(labels[b] != -100)[0]
        for pos, seg in zip(positions, seg_ids):
            out[b, pos] = seg
    return out


def plan_token_mask(labels, tokenizer):
    """Return [B,L] bool mask selecting supervised tokens inside <plan> tags."""
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)
    batch, seq = labels.shape
    out = torch.zeros((batch, seq), dtype=torch.bool)
    for b in range(batch):
        ids = [int(x) for x in labels[b].tolist() if int(x) != -100]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        char_plan = [False] * len(text)
        for m in re.finditer(r"<plan>.*?</plan>", text, flags=re.S):
            for i in range(m.start(), m.end()):
                char_plan[i] = True
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
        if enc["input_ids"] != ids or offsets is None or len(offsets) != len(ids):
            raise ValueError(f"sample {b}: full-text tokenization does not match labels")
        positions = torch.where(labels[b] != -100)[0]
        for (start, end), pos in zip(offsets, positions):
            if end > start and char_plan[end - 1]:
                out[b, pos] = True
    return out


def e9_loss_with_plan_compat(logits, labels, tokenizer, field_ids=None, field_weights=None):
    from v5.field_loss import e9_loss_and_stats, field_from_labels
    segment = segment_from_labels_with_plan(labels, tokenizer).to(labels.device)
    if field_ids is None:
        field_ids = field_from_labels(labels, tokenizer).to(labels.device)
    return e9_loss_and_stats(logits, labels, segment, field_ids, field_weights)
