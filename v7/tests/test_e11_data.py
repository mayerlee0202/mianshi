#!/usr/bin/env python3
import json, sys, unittest
from collections import Counter
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'v7/scripts'))
import e11_rewrite_lib as L

def loadl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

class E11DataTests(unittest.TestCase):
    def test_selection_487_487_and_parent_coverage(self):
        sel = loadl(ROOT / 'v7/data/e11/rewrite_selection.jsonl')
        self.assertEqual(len(sel), 974)
        self.assertEqual(Counter(r['rewrite_task_type'] for r in sel), {'lookup': 487, 'calculate': 487})
        self.assertEqual(len({r['parent_chart_id'] for r in sel}), 974)
        self.assertTrue(all(r['counterpart_kept_original'] for r in sel))

    def test_e11_train_invariants(self):
        e10 = loadl(ROOT / 'v6/data/e10_a.jsonl'); e11 = loadl(ROOT / 'v7/data/e11/e11_train.jsonl')
        self.assertEqual(len(e10), 3448); self.assertEqual(len(e11), 3448)
        for a, b in zip(e10, e11):
            self.assertEqual(a['images'], b['images'])
            self.assertEqual(a['messages'][1]['content'], b['messages'][1]['content'])
        rw = loadl(ROOT / 'v7/data/e11/e11_rewrite_pairs.jsonl')
        self.assertEqual(len(rw), 974)
        self.assertTrue(all(not r['validation_flags'] for r in rw))
        self.assertEqual(len({L.norm_space(r['paraphrase_question']).lower() for r in rw}), 974)

    def test_pilot_review_complete(self):
        pilot = loadl(ROOT / 'v7/reports/e11_pilot/pilot_100.jsonl')
        self.assertEqual(len(pilot), 100)
        self.assertEqual(Counter(r['rewrite_task_type'] for r in pilot), {'lookup': 50, 'calculate': 50})
        self.assertTrue(all(r['review_status'] == 'accept' for r in pilot))

    def test_rewrite_validator_catches_direction_and_entity_loss(self):
        slots = {'task_type': 'calculate', 'operation': 'ratio', 'operands': ['2015', '2016'], 'context': 'Revenue',
                 'context_style': 'series', 'evidence': [{'category': '2015', 'series': 'Revenue', 'value': 1.0, 'unit': ''}, {'category': '2016', 'series': 'Revenue', 'value': 2.0, 'unit': ''}],
                 'original_question': 'What is the ratio of 2015 to 2016 in the Revenue column?', 'gold_answer': '0.5'}
        ok = L.validate_rewrite(slots, 'What is the ratio of 2015 to 2016 in the Revenue series?')
        bad = L.validate_rewrite(slots, 'What is the ratio of 2016 to 2015 in the Revenue series?')
        self.assertFalse(ok['flags'])
        self.assertIn('ratio_operand_order_changed', bad['flags'])

if __name__ == '__main__':
    unittest.main()
