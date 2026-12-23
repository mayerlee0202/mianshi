#!/usr/bin/env python3
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v5"))
sys.path.insert(0, str(ROOT / "v6/scripts"))
from v5.field_loss import e9_loss_and_stats, field_from_labels, FIELD_TO_ID  # noqa: E402
from v5.segment_loss import segment_from_labels  # noqa: E402
from loss_compat import plan_token_mask, segment_from_labels_with_plan  # noqa: E402


class CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(x)) for x in ids)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def tensors(text, tok, prefix_masked=1):
    ids = [ord(c) for c in text]
    labels = torch.tensor([[-100] * prefix_masked + ids])
    logits = torch.zeros(1, labels.size(1), 128)
    return labels, logits


class LossCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer()
        self.lookup = "<evidence>a=2019|Revenue|2.5|million</evidence><expression></expression><answer>2.5 million</answer>"
        self.calc = "<evidence>a=2019|Revenue|2.5|million; b=2018|Revenue|1.5|million</evidence><expression>a-b</expression><answer>1.0 million</answer>"
        self.natural = "<answer>42</answer>"
        self.plan_calc = "<plan>calculate</plan>" + self.calc
        self.plan_lookup = "<plan>lookup</plan>" + self.lookup

    def test_overall_e9_current_plan_token_failure(self):
        # Current v5 segment parser does not recognize <plan>, leaving leading tokens outside segments.
        labels, _ = tensors(self.plan_lookup, self.tok)
        with self.assertRaises(ValueError):
            segment_from_labels(labels, self.tok)

    def test_lookup_empty_expression_single_operand_supported(self):
        labels, logits = tensors(self.lookup, self.tok)
        seg = segment_from_labels(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertEqual(loss.shape, (1,))
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(stats["sample_count"], 1)
        self.assertEqual(stats["supervised_samples"], [1, 1, 1])
        ev_pos = seg[0] == 0
        self.assertTrue((fld[0][ev_pos] >= 0).all())
        self.assertIn(FIELD_TO_ID["value"], fld[0][ev_pos].tolist())
        self.assertIn(FIELD_TO_ID["unit"], fld[0][ev_pos].tolist())
        self.assertEqual(stats["token_count"][1] > 0, True)

    def test_natural_answer_only_loss_unchanged_behavior(self):
        labels, logits = tensors(self.natural, self.tok)
        seg = segment_from_labels(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(stats["supervised_samples"], [0, 0, 1])
        self.assertTrue((fld[0][seg[0] == -1] == -1).all())
        self.assertAlmostEqual(sum(stats["weighted_contribution_sum"]), stats["loss_sum"], places=5)

    def test_plan_wrapper_supervises_plan_tokens(self):
        labels, logits = tensors(self.plan_calc, self.tok)
        seg = segment_from_labels_with_plan(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        pm = plan_token_mask(labels, self.tok)
        self.assertTrue(pm.any())
        self.assertTrue((seg[pm] == 2).all())
        loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(stats["sample_count"], 1)
        self.assertEqual(stats["supervised_samples"], [1, 1, 1])
        # Answer segment includes plan + answer tokens; plan must add supervised token count.
        labels_no_plan, _ = tensors(self.calc, self.tok)
        seg_no = segment_from_labels_with_plan(labels_no_plan, self.tok)
        self.assertGreater(int((seg == 2).sum()), int((seg_no == 2).sum()))
        self.assertGreater(float(stats["weighted_contribution_sum"][2]), 0.0)

    def test_mixed_batch_with_plan_lookup_natural_and_padding(self):
        texts = [self.plan_lookup, self.plan_calc, self.lookup, self.natural]
        ids_list = [[-100] + [ord(c) for c in t] for t in texts]
        L = max(len(x) for x in ids_list)
        labels = torch.tensor([x + [-100] * (L - len(x)) for x in ids_list])
        seg = segment_from_labels_with_plan(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        logits = torch.zeros(len(texts), L, 128)
        loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertEqual(loss.shape, (4,))
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(stats["sample_count"], 4)
        self.assertEqual(stats["supervised_samples"], [3, 3, 4])
        # user/image-like masked positions remain unsupervised
        self.assertTrue((labels[:, 0] == -100).all())

    def test_different_lengths_units_and_empty_unit(self):
        cases = [
            "<evidence>a=2019|Revenue|2.5|</evidence><expression></expression><answer>2.5</answer>",
            "<evidence>a=2019|Revenue|2.5|million</evidence><expression></expression><answer>2.5 million</answer>",
            "<evidence>a=2019|Revenue|2.5|%; b=2018|Revenue|1.5|%</evidence><expression>a-b</expression><answer>1pp</answer>",
        ]
        for text in cases:
            labels, logits = tensors(text, self.tok)
            seg = segment_from_labels_with_plan(labels, self.tok)
            fld = field_from_labels(labels, self.tok)
            loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
            self.assertTrue(torch.isfinite(loss).all())
            self.assertEqual(stats["sample_count"], 1)
            self.assertEqual(stats["supervised_samples"][2], 1)

    def test_masked_prefix_and_user_image_tokens_not_supervised(self):
        labels, logits = tensors(self.plan_lookup, self.tok, prefix_masked=7)
        seg = segment_from_labels_with_plan(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue((labels[:, :7] == -100).all())
        self.assertTrue((seg[:, :7] == -1).all())
        self.assertEqual(stats["supervised_samples"], [1, 1, 1])

    def test_empty_expression_tag_does_not_drop_or_nan(self):
        # Expression is empty content but tags are present; E9 must retain the sample and avoid NaN.
        labels, logits = tensors(self.lookup, self.tok)
        seg = segment_from_labels_with_plan(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        loss, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertEqual(stats["supervised_samples"][1], 1)
        self.assertFalse(math.isnan(float(loss.mean())))
        self.assertFalse(math.isinf(float(loss.mean())))


if __name__ == "__main__":
    unittest.main()
