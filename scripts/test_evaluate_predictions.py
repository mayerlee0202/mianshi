#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_predictions import METRICS, aggregate  # noqa: E402


class AggregateTests(unittest.TestCase):
    def test_evidence_f1_is_averaged_as_float(self):
        rows = []
        for v in [1.0, 0.5, 0.5, 0.0]:
            row = {k: None for k in METRICS}
            row["evidence_f1"] = v
            rows.append(row)
        self.assertEqual(aggregate(rows)["evidence_f1"], 0.5)

    def test_boolean_metrics_still_rate(self):
        rows = []
        for v in [True, False, True, False]:
            row = {k: None for k in METRICS}
            row["answer_accuracy"] = v
            rows.append(row)
        self.assertEqual(aggregate(rows)["answer_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
