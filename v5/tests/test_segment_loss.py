#!/usr/bin/env python3
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import SegmentLoss, loss_and_stats, segment_from_labels  # noqa: E402


class CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(x)) for x in ids)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def make_labels(text):
    return [ord(c) for c in text]


class SegmentLossTests(unittest.TestCase):
    def test_segment_mask_and_counts(self):
        tok = CharTokenizer()
        text = "<evidence>abc</evidence><expression>d</expression><answer>ef</answer>"
        labels = torch.tensor([[ord(c) for c in text] + [-100]])
        seg = segment_from_labels(labels, tok, require_all=True)[0]
        self.assertEqual(int((seg == 0).sum()), len("<evidence>abc</evidence>"))
        self.assertEqual(int((seg == 1).sum()), len("<expression>d</expression>"))
        self.assertEqual(int((seg == 2).sum()), len("<answer>ef</answer>"))
        self.assertTrue(torch.equal((seg >= 0), labels[0].ne(-100)))

    def test_natural_answer_only(self):
        tok = CharTokenizer()
        text = "<answer>42</answer>"
        labels = torch.tensor([[ord(c) for c in text] + [-100]])
        seg = segment_from_labels(labels, tok, require_all=False)[0]
        self.assertTrue((seg[labels[0].ne(-100)] == 2).all())
        self.assertEqual(int((seg == 0).sum() + (seg == 1).sum()), 0)

    def test_missing_segment_rejected(self):
        tok = CharTokenizer()
        text = "<answer>42</answer>"
        labels = torch.tensor([[ord(c) for c in text]])
        with self.assertRaises(ValueError):
            segment_from_labels(labels, tok, require_all=True)

    def test_truncated_or_bad_tags_detected(self):
        tok = CharTokenizer()
        for text in ["<answer>42", "<evidence>a</evidence><answer>42"]:
            labels = torch.tensor([[ord(c) for c in text]])
            if "<evidence>" in text:
                with self.assertRaises(ValueError):
                    segment_from_labels(labels, tok, require_all=True)
            else:
                with self.assertRaises(ValueError):
                    segment_from_labels(labels, tok, require_all=False)

    def _hand_logits(self):
        labels = torch.tensor([[-100, 0, 0, 0, 0, 0, 0, 0]])
        segment = torch.tensor([[-1, 0, 0, 0, 0, 1, 1, 2]])
        logits = torch.zeros(1, 8, 2)
        for pos, ce in enumerate([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0]):
            logits[0, pos, 0] = 0.0
            logits[0, pos, 1] = math.log(math.exp(ce) - 1.0)
        return logits, labels, segment

    def test_hand_mix_and_e8(self):
        logits, labels, segment = self._hand_logits()
        loss_mix, _ = loss_and_stats(logits, labels, segment, "mix")
        loss_e8, _ = loss_and_stats(logits, labels, segment, "e8")
        self.assertAlmostEqual(float(loss_mix.mean()), 11.0 / 7.0, places=5)
        self.assertAlmostEqual(float(loss_e8.mean()), 2.2, places=5)

    def test_natural_mix_equals_e8(self):
        labels = torch.tensor([[-100, 0, 0, 0]])
        segment = torch.tensor([[-1, 2, 2, 2]])
        logits = torch.zeros(1, 4, 2)
        for pos in range(3):
            logits[0, pos, 1] = math.log(math.exp(1.0) - 1.0)
        lm, _ = loss_and_stats(logits, labels, segment, "mix")
        le, _ = loss_and_stats(logits, labels, segment, "e8")
        self.assertAlmostEqual(float(lm.mean()), float(le.mean()), places=7)

    def test_batch_equals_individual_average(self):
        logits, labels, segment = self._hand_logits()
        logits2, labels2, segment2 = logits.clone(), labels.clone(), segment.clone()
        logits2[0, :, 1] += 0.1
        l1, _ = loss_and_stats(logits, labels, segment, "e8")
        l2, _ = loss_and_stats(logits2, labels2, segment2, "e8")
        batch_logits = torch.cat([logits, logits2], 0)
        batch_labels = torch.cat([labels, labels2], 0)
        batch_seg = torch.cat([segment, segment2], 0)
        lb, _ = loss_and_stats(batch_logits, batch_labels, batch_seg, "e8")
        self.assertAlmostEqual(float(lb.mean()), float((l1.mean() + l2.mean()) / 2), places=6)

    def test_segment_stats_ignore_absent(self):
        labels = torch.tensor([[-100, 0, 0, 0]])
        segment = torch.tensor([[-1, 2, 2, 2]])
        logits = torch.zeros(1, 4, 2)
        _, stats = loss_and_stats(logits, labels, segment, "e8")
        self.assertEqual(stats["token_count"], [0, 0, 3])
        self.assertEqual(stats["supervised_samples"], [0, 0, 1])
        self.assertEqual(stats["segment_mean_ce"][0], None)
        self.assertEqual(stats["segment_mean_ce"][1], None)
        self.assertAlmostEqual(stats["segment_mean_ce"][2], math.log(2.0), places=6)
        self.assertEqual(stats["weighted_contribution_mean"][0:2], [0.0, 0.0])
        self.assertAlmostEqual(stats["weighted_contribution_mean"][2], math.log(2.0), places=6)
        self.assertAlmostEqual(stats["loss_mean"], math.log(2.0), places=6)

    def test_gradient_accumulation_scaling(self):
        tok = CharTokenizer()
        text = "<answer>42</answer>"
        labels = torch.tensor([[ord(c) for c in text] + [-100]])
        logits = torch.zeros(1, labels.size(1), 128)
        class DummyTrainer:
            current_gradient_accumulation_steps = 8
            class template:
                tokenizer = tok
        loss_fn = SegmentLoss(None, DummyTrainer())
        scaled = loss_fn(type("O", (), {"logits": logits})(), labels)
        _, raw_stats = loss_and_stats(logits, labels, segment_from_labels(labels, tok), "mix")
        self.assertAlmostEqual(float(scaled), raw_stats["loss_mean"] / 8.0, places=6)
        DummyTrainer.current_gradient_accumulation_steps = 3
        scaled_tail = loss_fn(type("O", (), {"logits": logits})(), labels)
        self.assertAlmostEqual(float(scaled_tail), raw_stats["loss_mean"] / 3.0, places=6)

    def test_invalid_mask_detected(self):
        logits, labels, segment = self._hand_logits()
        segment[0, 1] = -1
        with self.assertRaises(ValueError):
            loss_and_stats(logits, labels, segment, "mix")

    def test_no_answer_token_detected(self):
        logits, labels, segment = self._hand_logits()
        segment[segment == 2] = 1
        with self.assertRaises(ValueError):
            loss_and_stats(logits, labels, segment, "mix")


if __name__ == "__main__":
    unittest.main()
