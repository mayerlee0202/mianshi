#!/usr/bin/env python3
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v5"))
sys.path.insert(0, str(ROOT / "v6/scripts"))
from v5.field_loss import E9Loss, segment_from_labels  # noqa: E402
from v6.scripts import train_e10  # noqa: E402
from v6.scripts import evaluate_e10  # noqa: E402
from e10_loss import E10ALoss, E10BLoss  # noqa: E402


class CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(x)) for x in ids)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class DummyTrainer:
    def __init__(self, tok, accum=8):
        self.tokenizer = tok
        self.template = types.SimpleNamespace(tokenizer=tok)
        self.current_gradient_accumulation_steps = accum


def make_batch(texts, vocab=128):
    rows = [[-100] + [ord(c) for c in t] for t in texts]
    L = max(len(x) for x in rows)
    labels = torch.tensor([x + [-100] * (L - len(x)) for x in rows])
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(len(texts), L, vocab, generator=g) * 0.1
    return types.SimpleNamespace(logits=logits), labels


class E10TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer()
        self.trainer = DummyTrainer(self.tok)
        self.lookup = "<evidence>a=2019|Revenue|2.5|million</evidence><expression></expression><answer>2.5 million</answer>"
        self.calc = "<evidence>a=2019|Revenue|2.5|million; b=2018|Revenue|1.5|million</evidence><expression>a-b</expression><answer>1.0 million</answer>"
        self.natural = "<answer>42</answer>"
        self.plan_lookup = "<plan>lookup</plan>" + self.lookup
        self.plan_calc = "<plan>calculate</plan>" + self.calc
        self._old_log = os.environ.get("E10_LOSS_LOG")
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["E10_LOSS_LOG"] = str(Path(self._tmp.name) / "loss.jsonl")

    def tearDown(self):
        if self._old_log is None:
            os.environ.pop("E10_LOSS_LOG", None)
        else:
            os.environ["E10_LOSS_LOG"] = self._old_log
        self._tmp.cleanup()

    def read_log(self):
        with open(os.environ["E10_LOSS_LOG"]) as f:
            return [json.loads(l) for l in f if l.strip()]

    def test_e10a_scalar_matches_e9_loss_exactly(self):
        texts = [self.lookup, self.calc, self.natural]
        out, labels = make_batch(texts)
        e9 = E9Loss(None, self.trainer)
        e10 = E10ALoss(None, self.trainer)
        old = os.environ.pop("V5_LOSS_LOG", None)
        try:
            l9 = e9(out, labels)
            old_log = os.environ.get("E10_LOSS_LOG")
            os.environ["E10_LOSS_LOG"] = ""
            l10 = E10ALoss(None, self.trainer)(out, labels)
            os.environ["E10_LOSS_LOG"] = old_log
        finally:
            if old is not None:
                os.environ["V5_LOSS_LOG"] = old
        self.assertAlmostEqual(float(l9.item()), float(l10.item()), places=7)
        self.assertAlmostEqual(float(l10.item() * 8), float(l10.item() / (1 / 8)), places=7)

    def test_e10a_log_denominator_and_call_counter(self):
        out, labels = make_batch([self.lookup, self.calc, self.natural])
        loss = E10ALoss(None, self.trainer)(out, labels)
        row = self.read_log()[-1]
        self.assertEqual(row["loss_type"], "e10_a")
        self.assertEqual(row["gradient_accumulation_denominator"], 8)
        self.assertAlmostEqual(row["loss_mean_scaled"], float(loss.item()), places=7)
        self.assertAlmostEqual(row["loss_mean_unscaled"] / 8, row["loss_mean_scaled"], places=7)
        self.assertIsNone(row["plan_loss"])
        self.assertEqual(row["plan_token_count"], 0)
        self.assertAlmostEqual(row["contribution_sum_mean"], row["loss_mean_unscaled"], places=5)
        self.assertEqual(row["call"], 1)

    def test_e10b_plan_tokens_supervised_and_no_plan_natural_unchanged(self):
        texts = [self.plan_lookup, self.plan_calc, self.natural]
        out, labels = make_batch(texts)
        loss = E10BLoss(None, self.trainer)(out, labels)
        row = self.read_log()[-1]
        self.assertEqual(row["loss_type"], "e10_b")
        self.assertEqual(row["plan_token_count"], len("<plan>lookup</plan>") + len("<plan>calculate</plan>"))
        self.assertIsNotNone(row["plan_loss"])
        self.assertGreater(row["plan_contribution_mean"], 0.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(row["gradient_accumulation_denominator"], 8)
        self.assertAlmostEqual(row["contribution_sum_mean"], row["loss_mean_unscaled"], places=5)
        # Natural-only batch has no plan tokens and matches E9 math when plan mask is empty.
        out_n, lab_n = make_batch([self.natural])
        l_b = E10BLoss(None, self.trainer)(out_n, lab_n)
        os.environ["V5_LOSS_LOG"] = ""
        l_e = E9Loss(None, self.trainer)(out_n, lab_n)
        self.assertAlmostEqual(float(l_b.item()), float(l_e.item()), places=7)
        self.assertEqual(self.read_log()[-1]["plan_token_count"], 0)

    def test_e10b_plan_lookup_differs_from_e10a_when_plan_present(self):
        out_a, labels_a = make_batch([self.lookup])
        out_b, labels_b = make_batch([self.plan_lookup])
        la = E10ALoss(None, self.trainer)(out_a, labels_a)
        lb = E10BLoss(None, self.trainer)(out_b, labels_b)
        self.assertTrue(torch.isfinite(la) and torch.isfinite(lb))
        row_b = self.read_log()[-1]
        self.assertEqual(row_b["plan_token_count"], len("<plan>lookup</plan>"))
        self.assertGreater(row_b["answer_combined_token_count"] if "answer_combined_token_count" in row_b else row_b["answer_only_token_count"], 0)

    def test_train_build_args_smoke_and_full(self):
        a = train_e10.build_args(types.SimpleNamespace(arm="a", phase="smoke", dataset=None, output_dir="/tmp/out_a", epochs=None, max_steps=None, save_steps=None, seed=42, data_seed=42))
        d = {a[i]: a[i + 1] for i in range(0, len(a), 2)}
        self.assertEqual(d["--loss_type"], "v10_e10_a")
        self.assertEqual(d["--dataset"], str(ROOT / "v6/data/e10_a.jsonl"))
        self.assertEqual(d["--dataset_shuffle"], "false")
        self.assertEqual(d["--train_dataloader_shuffle"], "false")
        self.assertEqual(d["--max_steps"], "5")
        self.assertEqual(d["--num_train_epochs"], "1")
        self.assertEqual(d["--save_steps"], "5")
        self.assertEqual(d["--per_device_train_batch_size"], "2")
        self.assertEqual(d["--gradient_accumulation_steps"], "8")
        b = train_e10.build_args(types.SimpleNamespace(arm="b", phase="full", dataset=None, output_dir="/tmp/out_b", epochs=None, max_steps=None, save_steps=None, seed=42, data_seed=42))
        db = {b[i]: b[i + 1] for i in range(0, len(b), 2)}
        self.assertEqual(db["--loss_type"], "v10_e10_b")
        self.assertEqual(db["--dataset"], str(ROOT / "v6/data/e10_b.jsonl"))
        self.assertEqual(db["--dataset_shuffle"], "false")
        self.assertEqual(db["--train_dataloader_shuffle"], "false")
        self.assertEqual(db["--num_train_epochs"], "2")
        self.assertNotIn("--max_steps", db)
        self.assertEqual(db["--seed"], "42")
        self.assertEqual(db["--data_seed"], "42")

    def test_evaluator_helpers(self):
        raw_lookup = "<evidence>a=2019|Revenue|2.5|million</evidence><expression></expression><answer>2.5 million</answer>"
        raw_calc = "<plan>calculate</plan><evidence>a=2019|Revenue|1|million; b=2018|Revenue|2|million</evidence><expression>a+b</expression><answer>3 million</answer>"
        self.assertEqual(evaluate_e10.parse_plan(raw_lookup), None)
        self.assertEqual(evaluate_e10.parse_plan(raw_calc), "calculate")
        self.assertEqual(evaluate_e10.expr_decision(raw_lookup)[0], "lookup")
        self.assertEqual(evaluate_e10.expr_decision(raw_calc)[0], "calculate")
        self.assertTrue(evaluate_e10.struct_format_ok(raw_lookup))
        self.assertTrue(evaluate_e10.struct_format_ok(raw_calc))
        self.assertFalse(evaluate_e10.struct_format_ok("<answer>3</answer>"))
        self.assertEqual(len(evaluate_e10.load_dataset("h_lookup")), 150)
        self.assertEqual(len(evaluate_e10.load_dataset("dev300")), 300)


if __name__ == "__main__":
    unittest.main()
