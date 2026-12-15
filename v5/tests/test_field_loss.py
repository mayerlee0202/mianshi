#!/usr/bin/env python3
import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v5"))
from field_loss import (  # noqa: E402
    FIELD_TO_ID, FIELD_WEIGHTS, E9Loss, classify_evidence_fields,
    e9_loss_and_stats, field_from_labels, select_field,
)
from segment_loss import loss_and_stats, segment_from_labels  # noqa: E402


class CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(x)) for x in ids)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def fields_for_text(text, tok, with_prefix=True):
    ids = [ord(c) for c in text]
    labels = torch.tensor([([-100] + ids) if with_prefix else ids])
    return labels, field_from_labels(labels, tok)


class FieldLossTests(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer()

    def test_evidence_field_map_empty_and_nonempty_unit(self):
        empty = "<evidence>a=2019|Revenue|2.5|</evidence><expression>a</expression><answer>2.5</answer>"
        _, fld = fields_for_text(empty, self.tok)
        f = fld[0].tolist()
        base = 1  # -100 prefix in labels
        pos = lambda s, start=0: empty.index(s, start)
        self.assertEqual(f[base + pos("a")], FIELD_TO_ID["variable"])
        self.assertEqual(f[base + pos("=")], FIELD_TO_ID["separator"])
        self.assertEqual(f[base + pos("2019")], FIELD_TO_ID["category"])
        self.assertEqual(f[base + pos("Revenue")], FIELD_TO_ID["series"])
        self.assertEqual(f[base + pos("2.5")], FIELD_TO_ID["value"])
        # The pipe immediately after the numeric value is the critical separator,
        # including when the unit is empty.
        self.assertEqual(f[base + empty.index("2.5") + 3], FIELD_TO_ID["value_separator"])
        self.assertEqual(f[base + pos("<evidence>")], FIELD_TO_ID["evidence_tag"])
        self.assertEqual(f[base + pos("</evidence>")], FIELD_TO_ID["evidence_tag"])
        self.assertEqual(f[base + pos("<expression>")], -1)

        nonempty = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        _, fld2 = fields_for_text(nonempty, self.tok)
        f2 = fld2[0].tolist()
        self.assertEqual(f2[base + nonempty.index("billion")], FIELD_TO_ID["unit"])
        self.assertEqual(f2[base + nonempty.index("2.5") + 3], FIELD_TO_ID["value_separator"])
        self.assertEqual(FIELD_WEIGHTS[FIELD_TO_ID["unit"]], 4.0)
        self.assertEqual(FIELD_WEIGHTS[FIELD_TO_ID["value_separator"]], 3.0)

    def test_last_operand_empty_and_nonempty_unit(self):
        for text, unit_name in [
            ("<evidence>a=2019|Revenue|2.5|</evidence><answer>2.5</answer>", None),
            ("<evidence>a=2019|Revenue|2.5|billion</evidence><answer>2.5</answer>", "billion"),
        ]:
            _, fld = fields_for_text(text, self.tok)
            f = fld[0].tolist(); base = 1
            bar = text.rfind("|", 0, text.index("</evidence>"))
            self.assertEqual(f[base + bar], FIELD_TO_ID["value_separator"])
            if unit_name:
                self.assertEqual(f[base + text.index(unit_name)], FIELD_TO_ID["unit"])
                self.assertEqual(FIELD_WEIGHTS[f[base + text.index(unit_name)]], 4.0)
            self.assertEqual(FIELD_WEIGHTS[f[base + bar]], 3.0)

    def test_cross_field_token_priority(self):
        # A token that covers "|;" must still be treated as the weighted
        # value-unit separator, not as an ordinary separator.
        self.assertEqual(select_field(["value_separator", "separator"], 0, 2), FIELD_TO_ID["value_separator"])
        self.assertEqual(select_field(["value_separator", "evidence_tag"], 0, 2), FIELD_TO_ID["value_separator"])
        self.assertEqual(select_field(["unit", "value_separator"], 0, 2), FIELD_TO_ID["unit"])
        self.assertEqual(select_field(["value", "value_separator"], 0, 2), FIELD_TO_ID["value_separator"])
        self.assertEqual(select_field(["separator", "category"], 0, 2), FIELD_TO_ID["category"])
        self.assertEqual(select_field(["category", None], 0, 2), FIELD_TO_ID["category"])

    def test_character_fields_for_value_separator(self):
        text = "<evidence>a=X|S|1|U; b=Y|T|2|</evidence>"
        cf = classify_evidence_fields(text)
        self.assertEqual(cf[text.index("1") + 1], "value_separator")
        self.assertEqual(cf[text.index("2") + 1], "value_separator")
        self.assertEqual(cf[text.index("U")], "unit")

    def test_e9_natural_equals_e8(self):
        text = "<answer>42</answer>"
        labels, fld = fields_for_text(text, self.tok)
        seg = segment_from_labels(labels, self.tok)
        logits = torch.zeros(1, labels.size(1), 128)
        ce8, _ = loss_and_stats(logits, labels, seg, "e8")
        ce9, _ = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertAlmostEqual(float(ce8.mean()), float(ce9.mean()), places=6)

    def test_e9_all_ones_equals_e8_on_s(self):
        text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        labels, fld = fields_for_text(text, self.tok)
        seg = segment_from_labels(labels, self.tok)
        torch.manual_seed(0)
        logits = torch.randn(1, labels.size(1), 128) * 0.1
        ce8, _ = loss_and_stats(logits, labels, seg, "e8")
        ce9, _ = e9_loss_and_stats(logits, labels, seg, fld, field_weights=[1.0] * 8)
        self.assertAlmostEqual(float(ce8.mean()), float(ce9.mean()), places=6)

    def test_e9_unit_and_trailing_separator_weighting(self):
        text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        labels, fld = fields_for_text(text, self.tok)
        seg = segment_from_labels(labels, self.tok)
        base = 1
        # Increase the CE of a unit token and the trailing separator separately.
        logits = torch.zeros(1, labels.size(1), 128)
        unit_i = text.index("billion")
        logits[0, unit_i, ord("b")] = -5.0
        loss_unit_e9, stats_unit = e9_loss_and_stats(logits, labels, seg, fld)
        loss_unit_flat, _ = e9_loss_and_stats(logits, labels, seg, fld, field_weights=[1.0] * 8)
        self.assertGreater(float(loss_unit_e9.mean()), float(loss_unit_flat.mean()))
        self.assertGreater(stats_unit["field_stats"]["unit"]["mean_ce"], stats_unit["field_stats"]["series"]["mean_ce"])

        logits2 = torch.zeros(1, labels.size(1), 128)
        sep_i = text.index("2.5") + 3
        logits2[0, sep_i, ord("|")] = -5.0
        loss_sep_e9, _ = e9_loss_and_stats(logits2, labels, seg, fld)
        loss_sep_flat, _ = e9_loss_and_stats(logits2, labels, seg, fld, field_weights=[1.0] * 8)
        self.assertGreater(float(loss_sep_e9.mean()), float(loss_sep_flat.mean()))

    def test_missing_answer_in_one_sample_rejected(self):
        s_text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        bad_text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression>"
        a = [-100] + [ord(c) for c in s_text]
        b = [-100] + [ord(c) for c in bad_text]
        L = max(len(a), len(b))
        labels = torch.tensor([a + [-100] * (L - len(a)), b + [-100] * (L - len(b))])
        seg = segment_from_labels(labels, self.tok)
        fld = field_from_labels(labels, self.tok)
        logits = torch.zeros(2, L, 128)
        with self.assertRaises(ValueError):
            e9_loss_and_stats(logits, labels, seg, fld)

    def test_unmapped_evidence_field_rejected(self):
        text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        labels, fld = fields_for_text(text, self.tok)
        seg = segment_from_labels(labels, self.tok)
        logits = torch.zeros(1, labels.size(1), 128)
        ev_positions = torch.where((seg[0] == 0))[0]
        for bad_value in [-1, len(FIELD_WEIGHTS)]:
            bad_fld = fld.clone()
            bad_fld[0, int(ev_positions[0])] = bad_value
            with self.assertRaises(ValueError):
                e9_loss_and_stats(logits, labels, seg, bad_fld)

    def test_e9_loss_keeps_autograd_graph(self):
        text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        labels, fld = fields_for_text(text, self.tok)
        seg = segment_from_labels(labels, self.tok)
        logits = torch.randn(1, labels.size(1), 128, requires_grad=True)
        loss, _ = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertTrue(loss.requires_grad)
        loss.mean().backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

    def test_e9_weights_and_outer_segment_normalization(self):
        text = "<evidence>a=2019|Revenue|2.5|billion</evidence><expression>a</expression><answer>2.5</answer>"
        labels, fld = fields_for_text(text, self.tok)
        seg = segment_from_labels(labels, self.tok)
        logits = torch.zeros(1, labels.size(1), 128)
        _, stats = e9_loss_and_stats(logits, labels, seg, fld)
        self.assertEqual(stats["field_weights"]["unit"], 4.0)
        self.assertEqual(stats["field_weights"]["value_separator"], 3.0)
        self.assertEqual(stats["sample_count"], 1)
        self.assertEqual(stats["supervised_samples"], [1, 1, 1])
        self.assertAlmostEqual(sum(stats["weighted_contribution_sum"]), stats["loss_sum"], places=5)


if __name__ == "__main__":
    unittest.main()
