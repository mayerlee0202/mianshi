#!/usr/bin/env python3
"""E10 loss wrappers: E10-A uses unmodified E9 field loss; E10-B adds plan-aware segment parsing.

Both wrappers retain the exact E9 outer/field weights and gradient-accumulation
normalization. E10-B maps <plan> tokens to segment id 2 (answer), as fixed in
E10 phase 1, and adds diagnostic logging only; it does not introduce a new
planning loss hyperparameter.
"""
import json
import math
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from swift.loss.base import BaseLoss

ROOT = Path(__file__).resolve().parents[2]
for p in [str(ROOT), str(ROOT / "v5"), str(ROOT / "v6/scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)
from v5.field_loss import E9Loss, e9_loss_and_stats, field_from_labels, FIELD_WEIGHTS  # noqa: E402
from v5.segment_loss import segment_from_labels  # noqa: E402
from loss_compat import plan_token_mask, segment_from_labels_with_plan  # noqa: E402

BASE_WEIGHTS = [0.30, 0.20, 0.50]


def _detailed_diagnostics(logits, labels, segment, tokenizer, field_ids=None, plan_mask=None):
    valid = labels[:, 1:].ne(-100)
    y = labels[:, 1:]
    seg = segment[:, 1:]
    if not torch.equal(valid, seg.ge(0)):
        raise ValueError("label mask and segment mask disagree")
    if not valid.any(1).all() or not (seg[valid] < 3).all():
        raise ValueError("invalid segment ids or empty sample")
    if plan_mask is not None:
        plan_mask = plan_mask.to(device=labels.device)
    counts = {k: 0 for k in ["evidence", "expression", "plan", "answer_only", "answer_combined", "supervised"]}
    ce_sums = {k: 0.0 for k in counts}
    ev_weighted_sum = 0.0
    ev_weight_sum = 0.0
    weights = torch.as_tensor(FIELD_WEIGHTS, dtype=torch.float32, device=logits.device)
    contrib = {k: 0.0 for k in ["evidence", "expression", "plan", "answer_only"]}
    nonfinite = False
    B = labels.size(0)
    for b in range(B):
        vb = valid[b]
        yb = y[b][vb]
        sb = seg[b][vb]
        fb = field_ids[:, 1:][b][vb] if field_ids is not None else None
        ce_b = F.cross_entropy(logits[b, :-1][vb].float(), yb, reduction="none").detach()
        if not torch.isfinite(ce_b).all():
            nonfinite = True
        pb = plan_mask[:, 1:][b][vb].bool() if plan_mask is not None else torch.zeros_like(sb, dtype=torch.bool)
        if pb.any() and not ((sb[pb] == 2).all()):
            raise ValueError("plan tokens must belong to answer segment")
        present = {int(x) for x in sb.tolist()}
        denom = sum(BASE_WEIGHTS[s] for s in present)
        if denom <= 0:
            raise ValueError("no present segment")
        w = {s: BASE_WEIGHTS[s] / denom if s in present else 0.0 for s in range(3)}
        counts["supervised"] += int(vb.sum())
        ce_sums["supervised"] += float(ce_b.sum())
        for s, name in [(0, "evidence"), (1, "expression")]:
            m = sb == s
            if m.any():
                counts[name] += int(m.sum())
                ce_sums[name] += float(ce_b[m].sum())
                if s == 0 and field_ids is not None:
                    fld = fb[m].long()
                    if (fld < 0).any() or (fld >= len(FIELD_WEIGHTS)).any():
                        raise ValueError("unmapped or invalid evidence field id in diagnostics")
                    w_ev = weights[fld]
                    ev_num = float((ce_b[m] * w_ev).sum().item())
                    ev_den = float(w_ev.sum().item())
                    ev_weighted_sum += ev_num
                    ev_weight_sum += ev_den
                    contrib[name] += w[s] * (ev_num / ev_den)
                else:
                    if s == 0:
                        ev_weighted_sum += float(ce_b[m].sum())
                        ev_weight_sum += float(m.sum().item())
                    contrib[name] += w[s] * float(ce_b[m].mean())
        ans_mask = sb == 2
        n_ans = int(ans_mask.sum())
        if not n_ans:
            continue
        counts["answer_combined"] += n_ans
        ce_sums["answer_combined"] += float(ce_b[ans_mask].sum())
        ap = ans_mask & pb
        ao = ans_mask & ~pb
        if ap.any():
            counts["plan"] += int(ap.sum())
            ce_sums["plan"] += float(ce_b[ap].sum())
            contrib["plan"] += w[2] * float(ce_b[ap].sum()) / n_ans
        if ao.any():
            counts["answer_only"] += int(ao.sum())
            ce_sums["answer_only"] += float(ce_b[ao].sum())
            contrib["answer_only"] += w[2] * float(ce_b[ao].sum()) / n_ans
    out = {
        "token_counts": {k: int(v) for k, v in counts.items()},
        "losses": {
            "evidence_loss": ev_weighted_sum / ev_weight_sum if ev_weight_sum else None,
            "evidence_unweighted_loss": ce_sums["evidence"] / counts["evidence"] if counts["evidence"] else None,
            "expression_loss": ce_sums["expression"] / counts["expression"] if counts["expression"] else None,
            "plan_loss": ce_sums["plan"] / counts["plan"] if counts["plan"] else None,
            "answer_loss": ce_sums["answer_only"] / counts["answer_only"] if counts["answer_only"] else None,
            "answer_combined_segment_loss": ce_sums["answer_combined"] / counts["answer_combined"] if counts["answer_combined"] else None,
            "supervised_loss": ce_sums["supervised"] / counts["supervised"] if counts["supervised"] else None,
        },
        "actual_loss_contributions": {k: float(v / B) for k, v in contrib.items()},
        "contribution_sum_mean": float(sum(contrib.values()) / B),
        "nonfinite": bool(nonfinite),
    }
    return out


def _log(path, stats):
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(stats, ensure_ascii=False) + "\n")


class E10ALoss(E9Loss):
    mode = "e10_a"

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.calls = 0

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        if loss_scale is not None:
            raise ValueError("loss_scale is not supported by E10 loss")
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        tokenizer = getattr(self.trainer.template, "tokenizer", None) or self.trainer.tokenizer
        segment = segment_from_labels(labels, tokenizer).to(labels.device)
        field_ids = field_from_labels(labels, tokenizer).to(labels.device)
        loss, stats = e9_loss_and_stats(logits, labels, segment, field_ids)
        denominator = int(getattr(self.trainer, "current_gradient_accumulation_steps", 1) or 1)
        scaled_loss = loss.mean() / denominator
        diag = _detailed_diagnostics(logits, labels, segment, tokenizer, field_ids=field_ids, plan_mask=None)
        stats = {**stats, **{f"diag_{k}" if isinstance(v, (int, float, bool)) else k: v for k, v in diag.items() if k not in ("token_counts", "losses", "actual_loss_contributions")}}
        stats["loss_type"] = "e10_a"
        stats["plan_loss"] = None
        stats["evidence_loss"] = diag["losses"]["evidence_loss"]
        stats["expression_loss"] = diag["losses"]["expression_loss"]
        stats["answer_loss"] = diag["losses"]["answer_loss"]
        stats["answer_combined_segment_loss"] = diag["losses"]["answer_combined_segment_loss"]
        stats["plan_token_count"] = 0
        stats["evidence_token_count"] = diag["token_counts"]["evidence"]
        stats["expression_token_count"] = diag["token_counts"]["expression"]
        stats["answer_only_token_count"] = diag["token_counts"]["answer_only"]
        stats["plan_contribution_mean"] = 0.0
        stats["evidence_contribution_mean"] = diag["actual_loss_contributions"]["evidence"]
        stats["expression_contribution_mean"] = diag["actual_loss_contributions"]["expression"]
        stats["answer_contribution_mean"] = diag["actual_loss_contributions"]["answer_only"]
        stats["contribution_sum_mean"] = diag["contribution_sum_mean"]
        stats["loss_mean_unscaled"] = float(loss.mean().item())
        stats["gradient_accumulation_denominator"] = denominator
        stats["loss_mean_scaled"] = float(scaled_loss.item())
        stats["nonfinite"] = bool(diag["nonfinite"] or not torch.isfinite(loss).all())
        self.calls += 1; stats["call"] = self.calls
        _log(os.environ.get("E10_LOSS_LOG"), stats)
        return scaled_loss


class E10BLoss(E9Loss):
    mode = "e10_b"

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.calls = 0

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        if loss_scale is not None:
            raise ValueError("loss_scale is not supported by E10 loss")
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        tokenizer = getattr(self.trainer.template, "tokenizer", None) or self.trainer.tokenizer
        segment = segment_from_labels_with_plan(labels, tokenizer).to(labels.device)
        field_ids = field_from_labels(labels, tokenizer).to(labels.device)
        loss, stats = e9_loss_and_stats(logits, labels, segment, field_ids)
        denominator = int(getattr(self.trainer, "current_gradient_accumulation_steps", 1) or 1)
        scaled_loss = loss.mean() / denominator
        pm = plan_token_mask(labels, tokenizer).to(labels.device)
        diag = _detailed_diagnostics(logits, labels, segment, tokenizer, field_ids=field_ids, plan_mask=pm)
        stats["loss_type"] = "e10_b"
        stats["plan_loss"] = diag["losses"]["plan_loss"]
        stats["evidence_loss"] = diag["losses"]["evidence_loss"]
        stats["expression_loss"] = diag["losses"]["expression_loss"]
        stats["answer_loss"] = diag["losses"]["answer_loss"]
        stats["answer_combined_segment_loss"] = diag["losses"]["answer_combined_segment_loss"]
        stats["plan_token_count"] = diag["token_counts"]["plan"]
        stats["evidence_token_count"] = diag["token_counts"]["evidence"]
        stats["expression_token_count"] = diag["token_counts"]["expression"]
        stats["answer_only_token_count"] = diag["token_counts"]["answer_only"]
        stats["plan_contribution_mean"] = diag["actual_loss_contributions"]["plan"]
        stats["evidence_contribution_mean"] = diag["actual_loss_contributions"]["evidence"]
        stats["expression_contribution_mean"] = diag["actual_loss_contributions"]["expression"]
        stats["answer_contribution_mean"] = diag["actual_loss_contributions"]["answer_only"]
        stats["contribution_sum_mean"] = diag["contribution_sum_mean"]
        stats["nonfinite"] = bool(diag["nonfinite"] or not torch.isfinite(loss).all())
        stats["loss_mean_unscaled"] = float(loss.mean().item())
        stats["gradient_accumulation_denominator"] = denominator
        stats["loss_mean_scaled"] = float(scaled_loss.item())
        self.calls += 1; stats["call"] = self.calls
        _log(os.environ.get("E10_LOSS_LOG"), stats)
        return scaled_loss
