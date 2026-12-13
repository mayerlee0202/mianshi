#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import answer_correct, parse_value, strict_joint, unit_aware_correct  # noqa: E402


class ScoringTests(unittest.TestCase):
    def test_parse_percent_and_suffix(self):
        self.assertEqual(parse_value("17.05%")["value"], 17.05)
        self.assertEqual(parse_value("17.05%")["unit"], "percent")
        self.assertEqual(parse_value("6.3G")["unit"], "billion")
        self.assertEqual(parse_value("40.6 million")["unit"], "million")
        self.assertEqual(parse_value("1,234")["value"], 1234.0)

    def test_answer_accuracy_ignores_display_unit(self):
        self.assertTrue(answer_correct("17.05", "17.05%"))
        self.assertTrue(answer_correct("6.3", "6.3G"))
        self.assertTrue(answer_correct("40.6", "40.6M"))
        self.assertTrue(answer_correct("29", "29%"))
        self.assertFalse(answer_correct("17.05", "15.0"))

    def test_unit_aware_implicit_units(self):
        ok, note, review = unit_aware_correct("17.05", "17.05%")
        self.assertTrue(ok)
        self.assertEqual(note, "implicit_percent")
        self.assertTrue(review)
        ok, note, review = unit_aware_correct("6.3", "6.3G")
        self.assertTrue(ok)
        self.assertEqual(note, "implicit_billion")
        self.assertTrue(review)

    def test_unit_aware_percent_scale_is_flagged(self):
        ok, note, review = unit_aware_correct("0.1705", "17.05%")
        self.assertTrue(ok)
        self.assertEqual(note, "percent_scale")
        self.assertTrue(review)

    def test_unit_aware_conflicting_units(self):
        ok, note, review = unit_aware_correct("6.3M", "6.3G")
        self.assertFalse(ok)
        self.assertEqual(note, "scale_convert")
        self.assertTrue(review)

    def test_unit_aware_same_scale(self):
        ok, note, review = unit_aware_correct("6.3 million", "6.3M")
        self.assertTrue(ok)
        self.assertEqual(note, "none")
        self.assertFalse(review)

    def test_strict_joint_requires_format(self):
        self.assertFalse(strict_joint(True, False, False))
        self.assertFalse(strict_joint(True, True, True))
        self.assertTrue(strict_joint(True, True, False))


if __name__ == "__main__":
    unittest.main()
