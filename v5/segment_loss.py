#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from swift.loss.base import BaseLoss

TAG_PATTERN = re.compile(r"<evidence>.*?</evidence>|<expression>.*?</expression>|<answer>.*?</answer>", flags=re.S)
SEGMENTS = ["evidence", "expression", "answer"]


def segment_texts(target_text):
    return [(m.group(0), m.start()) for m in TAG_PATTERN.finditer(target_text)]


def segment_from_labels(labels, tokenizer, require_all=False):
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)
    batch, seq = labels.shape
    out = torch.full((batch, seq), -1, dtype=torch.long)
    for b in range(batch):
        ids = [int(x) for x in labels[b].tolist() if int(x) != -100]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        char_seg = [-1] * len(text)
        present = set()
        last_end = 0
        for m in TAG_PATTERN.finditer(text):
            seg_text = m.group(0)
            seg = 0 if seg_text.startswith("<evidence>") else (1 if seg_text.startswith("<expression>") else 2)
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


def loss_and_stats(logits, labels, segment, mode):
    if logits.dim() != 3:
        raise ValueError(f"expected [B,L,V] logits, got {tuple(logits.shape)}")
    y = labels[:, 1:]
    seg = segment[:, 1:]
    keep = y.ne(-100)
    if not torch.equal(keep, seg.ge(0)):
        raise ValueError("label mask and segment mask disagree")
    if not keep.any(1).all() or not (seg[keep] < 3).all():
        raise ValueError("invalid segment ids or empty sample")
    b = torch.where(keep)[0]
    group = b * 3 + seg[keep].long()
    ce = F.cross_entropy(logits[:, :-1][keep].float(), y[keep], reduction="none")
    size = y.size(0) * 3
    sums = ce.new_zeros(size).scatter_add(0, group, ce).view(-1, 3)
    counts = torch.bincount(group, minlength=size).view(-1, 3)
    if not (counts[:, 2] > 0).all():
        raise ValueError("some sample has no supervised answer token")
    if mode == "mix":
        loss = sums.sum(1) / counts.sum(1)
        weights = counts.float()
        weights = weights / weights.sum(1, keepdim=True)
    elif mode == "e8":
        weights = ce.new_tensor([0.30, 0.20, 0.50]) * counts.gt(0)
        weights = weights / weights.sum(1, keepdim=True)
        loss = (weights * sums / counts.clamp_min(1)).sum(1)
    else:
        raise ValueError(f"unknown mode: {mode}")
    seg_ce = sums / counts.clamp_min(1)
    seg_contrib = seg_ce * weights
    counts_total = counts.sum(0)
    stats = {
        "mode": mode,
        "sample_count": int(labels.size(0)),
        "ce_sum": sums.sum(0).tolist(),
        "token_count": counts_total.tolist(),
        "supervised_samples": counts.gt(0).sum(0).tolist(),
        "segment_mean_ce": [
            float(sums[:, i].sum().item() / counts_total[i].item()) if counts_total[i].item() > 0 else None
            for i in range(3)
        ],
        "weighted_contribution_sum": seg_contrib.sum(0).tolist(),
        "weighted_contribution_mean": seg_contrib.mean(0).tolist(),
        "loss_sum": float(loss.sum().item()),
        "loss_mean": float(loss.mean().item()),
    }
    return loss, stats


class SegmentLoss(BaseLoss):
    mode = "mix"

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.calls = 0

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        tokenizer = getattr(self.trainer.template, "tokenizer", None) or self.trainer.tokenizer
        segment = segment_from_labels(labels, tokenizer).to(labels.device)
        loss, stats = loss_and_stats(logits, labels, segment, self.mode)
        if loss_scale is not None:
            raise ValueError("loss_scale is not supported by segment loss")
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


class MixLoss(SegmentLoss):
    mode = "mix"


class E8Loss(SegmentLoss):
    mode = "e8"
