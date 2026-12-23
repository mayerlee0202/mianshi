#!/usr/bin/env python3
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


class E10DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = load(ROOT / "v6/data/e10_a.jsonl")
        cls.b = load(ROOT / "v6/data/e10_b.jsonl")
        cls.ia = load(ROOT / "v6/manifests/e10_a_index.jsonl")
        cls.ib = load(ROOT / "v6/manifests/e10_b_index.jsonl")
        cls.h = load(ROOT / "v6/manifests/h_lookup.jsonl")
        cls.dev = load(ROOT / "v6/manifests/dev300_task_types.jsonl")

    def test_counts_and_order(self):
        self.assertEqual(len(self.a), 3448); self.assertEqual(len(self.b), 3448)
        self.assertEqual([x["sample_id"] for x in self.ia], [x["sample_id"] for x in self.ib])
        self.assertEqual(Counter(x["task_type"] for x in self.ia), {"calculate": 974, "lookup": 974, "natural": 1500})

    def test_e10b_only_plan_diff(self):
        for ra, rb, ia, ib in zip(self.a, self.b, self.ia, self.ib):
            self.assertEqual(ra["images"], rb["images"])
            self.assertEqual(ra["messages"][0], rb["messages"][0])
            if ia["has_process"]:
                p = "<plan>lookup</plan>" if ia["task_type"] == "lookup" else "<plan>calculate</plan>"
                self.assertEqual(rb["messages"][1]["content"], p + ra["messages"][1]["content"])
                self.assertTrue(ib["has_plan"])
            else:
                self.assertEqual(ra, rb)
                self.assertFalse(ib["has_plan"])
                self.assertNotIn("<plan>", rb["messages"][1]["content"])

    def test_plan_counts_and_lookup_structure(self):
        self.assertEqual(sum("<plan>lookup</plan>" in r["messages"][1]["content"] for r in self.b), 974)
        self.assertEqual(sum("<plan>calculate</plan>" in r["messages"][1]["content"] for r in self.b), 974)
        self.assertEqual(sum("<plan>" in r["messages"][1]["content"] for r in self.a), 0)
        for r, i in zip(self.a, self.ia):
            if i["task_type"] == "lookup":
                c = r["messages"][1]["content"]
                self.assertIn("<expression></expression>", c)
                self.assertEqual(c.count("<evidence>a="), 1)
                self.assertNotIn("<expression>a", c)

    def test_h_lookup_150_and_parent_pairing(self):
        self.assertEqual(len(self.h), 150)
        self.assertEqual(len({x["parent_chart_id"] for x in self.h}), 150)
        self.assertEqual(len({x["question"] for x in self.h}), 150)
        self.assertNotEqual({x["template_family"] for x in self.h}, {"lk_train_a", "lk_train_b", "lk_train_c"})

    def test_dev300_annotations_unconfirmed(self):
        self.assertEqual(len(self.dev), 300)
        self.assertTrue(all(not x["human_confirmed"] for x in self.dev))
        self.assertEqual(set(x["task_type_prelabel"] for x in self.dev), {"lookup", "arithmetic", "comparison", "counting", "extremum", "other_or_uncertain"})


if __name__ == "__main__":
    unittest.main()
