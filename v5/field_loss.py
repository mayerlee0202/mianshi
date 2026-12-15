#!/usr/bin/env python3
import json
import os
import re

import torch
import torch.nn.functional as F
from swift.loss.base import BaseLoss

from segment_loss import segment_from_labels

EVIDENCE_RE = re.compile(r"<evidence>(.*?)</evidence>", flags=re.S)
FIELD_NAMES = ["category", "series", "value", "unit", "value_separator", "separator", "variable", "evidence_tag"]
FIELD_TO_ID = {name: i for i, name in enumerate(FIELD_NAMES)}
FIELD_WEIGHTS = [1.0, 1.0, 1.0, 4.0, 3.0, 1.0, 1.0, 1.0]
# Higher priority wins when a token span crosses multiple character fields.
FIELD_PRIORITY = ["unit", "value_separator", "category", "series", "value", "variable", "separator", "evidence_tag"]


def _set(arr, start, end, name):
    for i in range(max(0, start), min(len(arr), end)):
        arr[i] = name


def classify_evidence_fields(text):
    """Character-level Evidence field labels; None means outside Evidence."""
    fields = [None] * len(text)
    for m in EVIDENCE_RE.finditer(text):
        _set(fields, m.start(), m.end(), "evidence_tag")
        _set(fields, m.start(1), m.end(1), "separator")
        pos = m.start(1)
        content_end = m.end(1)
        while pos < content_end:
            sem = text.find(";", pos, content_end)
            item_end = content_end if sem < 0 else sem
            eq = text.find("=", pos, item_end)
            if eq >= 0:
                for p in range(pos, eq):
                    if not text[p].isspace():
                        fields[p] = "variable"
                fields[eq] = "separator"
                rhs_start = eq + 1
                bars = []
                p = rhs_start
                while p < item_end:
                    bar = text.find("|", p, item_end)
                    if bar < 0:
                        break
                    bars.append(bar)
                    p = bar + 1
                bounds = []
                s = rhs_start
                for bar in bars:
                    bounds.append((s, bar))
                    s = bar + 1
                bounds.append((s, item_end))
                for i, bar in enumerate(bars):
                    fields[bar] = "value_separator" if i == 2 else "separator"
                for i, (a, b) in enumerate(bounds[:4]):
                    name = ["category", "series", "value", "unit"][i]
                    for p in range(a, b):
                        if not text[p].isspace():
                            fields[p] = name
            if sem >= 0:
                fields[sem] = "separator"
                pos = sem + 1
            else:
                pos = content_end
    return fields


def select_field(char_fields, start, end):
    present = {char_fields[i] for i in range(max(0, start), min(len(char_fields), end)) if char_fields[i] is not None}
    if not present:
        return -1
    for name in FIELD_PRIORITY:
        if name in present:
            return FIELD_TO_ID[name]
    return -1


def field_from_labels(labels, tokenizer):
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)
    batch, seq = labels.shape
    out = torch.full((batch, seq), -1, dtype=torch.long)
    for b in range(batch):
        ids = [int(x) for x in labels[b].tolist() if int(x) != -100]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        char_fields = classify_evidence_fields(text)
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tok_ids = enc["input_ids"]
        offsets = enc.get("offset_mapping")
        if tok_ids != ids or offsets is None or len(offsets) != len(ids):
            raise ValueError(f"sample {b}: full-text tokenization does not match labels for evidence fields")
        positions = torch.where(labels[b] != -100)[0]
        for (start, end), pos in zip(offsets, positions):
            out[b, pos] = select_field(char_fields, start, end)
    return out


def e9_loss_and_stats(logits, labels, segment, field_ids, field_weights=None):
    if logits.dim() != 3:
        raise ValueError(f"expected [B,L,V] logits, got {tuple(logits.shape)}")
    if field_ids is None:
        field_ids = torch.full_like(segment, -1)
    if field_ids.shape != segment.shape:
        raise ValueError("field_ids and segment shapes disagree")
    weights = torch.as_tensor(FIELD_WEIGHTS if field_weights is None else field_weights, dtype=torch.float32, device=logits.device)
    if weights.numel() != len(FIELD_NAMES):
        raise ValueError("field_weights must have one entry per field")
    y = labels[:, 1:]
    seg = segment[:, 1:]
    fld = field_ids[:, 1:]
    keep = y.ne(-100)
    if not torch.equal(keep, seg.ge(0)):
        raise ValueError("label mask and segment mask disagree")
    if not keep.any(1).all() or not (seg[keep] < 3).all():
        raise ValueError("invalid segment ids or empty sample")
    B = labels.size(0)
    losses = []
    raw_sums = [[0.0, 0.0, 0.0] for _ in range(B)]
    raw_counts = [[0, 0, 0] for _ in range(B)]
    contrib = [[0.0, 0.0, 0.0] for _ in range(B)]
    field_stats = {name: {"token_count": 0, "ce_sum": 0.0, "weight_sum": 0.0, "weighted_ce_sum": 0.0} for name in FIELD_NAMES}
    for b in range(B):
        valid = keep[b]
        yb = y[b][valid]
        ce_b = F.cross_entropy(logits[b, :-1][valid].float(), yb, reduction="none")
        seg_b = seg[b][valid]
        fld_b = fld[b][valid]
        if not (seg_b == 2).any():
            raise ValueError(f"sample {b}: no supervised answer token")
        seg_losses = [None, None, None]
        for s in range(3):
            mask = seg_b == s
            if mask.any():
                seg_losses[s] = ce_b[mask].mean()
                raw_sums[b][s] = float(ce_b[mask].sum().item())
                raw_counts[b][s] = int(mask.sum().item())
        ev_mask = seg_b == 0
        if ev_mask.any():
            ev_fields = fld_b[ev_mask]
            if (ev_fields < 0).any() or (ev_fields >= len(FIELD_NAMES)).any():
                bad = sorted(set(int(x) for x in ev_fields.tolist() if x < 0 or x >= len(FIELD_NAMES)))
                raise ValueError(f"sample {b}: unmapped or invalid evidence field id(s) {bad}")
            safef = ev_fields.long()
            w_ev = weights[safef]
            ce_ev = ce_b[ev_mask]
            ev_loss = (ce_ev * w_ev).sum() / w_ev.sum()
            seg_losses[0] = ev_loss
            for i, name in enumerate(FIELD_NAMES):
                fm = safef == i
                if fm.any():
                    c = int(fm.sum().item())
                    cs = float(ce_ev[fm].sum().item())
                    ws = float(w_ev[fm].sum().item())
                    wcs = float((ce_ev[fm] * w_ev[fm]).sum().item())
                    fs = field_stats[name]
                    fs["token_count"] += c
                    fs["ce_sum"] += cs
                    fs["weight_sum"] += ws
                    fs["weighted_ce_sum"] += wcs
        present = [seg_losses[s] is not None for s in range(3)]
        base = [0.30, 0.20, 0.50]
        denom = sum(base[s] for s in range(3) if present[s])
        if denom <= 0:
            raise ValueError("no present segment")
        seg_w = [base[s] / denom if present[s] else 0.0 for s in range(3)]
        sample_loss = sum(seg_w[s] * seg_losses[s] for s in range(3) if present[s])
        losses.append(sample_loss)
        for s in range(3):
            if present[s]:
                contrib[b][s] = float(seg_w[s] * float(seg_losses[s].detach().item()))
    for name in FIELD_NAMES:
        fs = field_stats[name]
        fs["mean_ce"] = fs["ce_sum"] / fs["token_count"] if fs["token_count"] else None
        fs["weighted_mean_ce"] = fs["weighted_ce_sum"] / fs["weight_sum"] if fs["weight_sum"] else None
    loss_vec = torch.stack(losses)
    stats = {
        "mode": "e9",
        "sample_count": int(B),
        "ce_sum": [float(sum(raw_sums[b][s] for b in range(B))) for s in range(3)],
        "token_count": [int(sum(raw_counts[b][s] for b in range(B))) for s in range(3)],
        "supervised_samples": [int(sum(1 for b in range(B) if raw_counts[b][s] > 0)) for s in range(3)],
        "segment_mean_ce": [
            float(sum(raw_sums[b][s] for b in range(B)) / sum(raw_counts[b][s] for b in range(B))) if sum(raw_counts[b][s] for b in range(B)) else None
            for s in range(3)
        ],
        "weighted_contribution_sum": [float(sum(contrib[b][s] for b in range(B))) for s in range(3)],
        "weighted_contribution_mean": [float(sum(contrib[b][s] for b in range(B)) / B) for s in range(3)],
        "loss_sum": float(loss_vec.detach().sum().item()),
        "loss_mean": float(loss_vec.detach().mean().item()),
        "field_stats": field_stats,
        "field_weights": {name: float(weights[i].item()) for i, name in enumerate(FIELD_NAMES)},
        "field_priority": FIELD_PRIORITY,
    }
    return loss_vec, stats


class E9Loss(BaseLoss):
    mode = "e9"

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.calls = 0

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        tokenizer = getattr(self.trainer.template, "tokenizer", None) or self.trainer.tokenizer
        if loss_scale is not None:
            raise ValueError("loss_scale is not supported by E9 field loss")
        segment = segment_from_labels(labels, tokenizer).to(labels.device)
        field_ids = field_from_labels(labels, tokenizer).to(labels.device)
        loss, stats = e9_loss_and_stats(logits, labels, segment, field_ids)
        denominator = int(getattr(self.trainer, "current_gradient_accumulation_steps", 1) or 1)
        scaled_loss = loss.mean() / denominator
        stats["gradient_accumulation_denominator"] = denominator
        stats["loss_mean_scaled"] = float(scaled_loss.item())
        self.calls += 1
        stats["call"] = self.calls
        path = os.environ.get("V5_LOSS_LOG")
        if path:
            with open(path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(stats, ensure_ascii=False) + "\n")
        return scaled_loss
