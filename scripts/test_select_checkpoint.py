#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from select_checkpoint import eval_one, load_source, select_best  # noqa: E402

SOURCE = ROOT / "data/processed/val_selection/selection_300.jsonl"


class SelectCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = load_source(SOURCE)
        cls.rows = [{"id": k, "raw_output": f"<answer>{v['answer']}</answer>"} for k, v in cls.source.items()]

    def write(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_complete_predictions_are_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(Path(tmp) / "pred.jsonl", self.rows)
            out = eval_one(p, self.source, "P0")
        self.assertTrue(out["eligible"])
        self.assertEqual(out["n"], 300)
        self.assertEqual(out["n_human"], 150)
        self.assertEqual(out["n_augmented"], 150)

    def test_missing_prediction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(Path(tmp) / "pred.jsonl", self.rows[:-1])
            with self.assertRaises(ValueError):
                eval_one(p, self.source, "P0")

    def test_duplicate_prediction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(Path(tmp) / "pred.jsonl", self.rows[:-1] + [self.rows[0]])
            with self.assertRaises(ValueError):
                eval_one(p, self.source, "P0")

    def test_extra_prediction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(Path(tmp) / "pred.jsonl", self.rows + [{"id": "extra", "raw_output": "<answer>1</answer>"}])
            with self.assertRaises(ValueError):
                eval_one(p, self.source, "P0")

    def test_prediction_source_cannot_inflate_human_count(self):
        rows = []
        for r in self.rows:
            x = dict(r)
            x["source"] = "human"
            rows.append(x)
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(Path(tmp) / "pred.jsonl", rows)
            out = eval_one(p, self.source, "P0")
        self.assertEqual(out["n_human"], 150)
        self.assertEqual(out["n_augmented"], 150)

    def test_selection_order(self):
        results = [
            {"eligible": True, "step": 50, "answer_accuracy": 0.8, "human_answer_accuracy": 0.7},
            {"eligible": True, "step": 25, "answer_accuracy": 0.8, "human_answer_accuracy": 0.8},
            {"eligible": True, "step": 10, "answer_accuracy": 0.8, "human_answer_accuracy": 0.8},
            {"eligible": False, "step": 1, "answer_accuracy": 0.99, "human_answer_accuracy": 0.99},
        ]
        self.assertEqual(select_best(results)["step"], 10)


if __name__ == "__main__":
    unittest.main()
