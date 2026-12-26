#!/usr/bin/env python3
import csv, json, sys, unittest
from collections import Counter
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'v6/scripts'))
from e10_stage3_review_utils import pair_id_to_seq

class Stage3ReviewTests(unittest.TestCase):
    def test_pair_id_seq_boundaries(self):
        for pid, seq in [('S3P001', 1), ('S3P099', 99), ('S3P100', 100), ('S3P101', 101), ('S3P150', 150)]:
            self.assertEqual(pair_id_to_seq(pid), seq)

    def test_pair_id_seq_rejects_malformed(self):
        for bad in ['S3P000', 'S3P151', 'S3P01', 'S3P1', 'S3P1000', 'P100', 'S3PABC']:
            with self.assertRaises(ValueError):
                pair_id_to_seq(bad)

    def test_phase_b_review_csv_seq_fixed(self):
        p = ROOT / 'v6/reports/e10_stage3/paraphrase_audit/paraphrase_review_150.csv'
        if not p.exists(): self.skipTest('phase B output absent')
        rows = {r['pair_id']: r for r in csv.DictReader(open(p, encoding='utf-8'))}
        for pid, seq in [('S3P001', 1), ('S3P099', 99), ('S3P100', 100), ('S3P101', 101), ('S3P150', 150)]:
            self.assertEqual(int(rows[pid]['seq']), seq)

    def test_final_freeze_files_and_distributions(self):
        final = ROOT / 'v6/data/e10_stage3/final'
        p150 = final / 'paired_eval_150.jsonl'
        if not p150.exists(): self.skipTest('final freeze absent')
        rows = [json.loads(l) for l in open(p150, encoding='utf-8') if l.strip()]
        rows148 = [json.loads(l) for l in open(final / 'paired_eval_148_sensitivity.jsonl', encoding='utf-8') if l.strip()]
        self.assertEqual(len(rows), 150)
        self.assertEqual(len({r['pair_id'] for r in rows}), 150)
        self.assertEqual(len({r['parent_chart_id'] for r in rows}), 150)
        self.assertEqual(len(rows148), 148)
        self.assertEqual({r['pair_id'] for r in rows148}, {r['pair_id'] for r in rows} - {'S3P011', 'S3P080'})
        self.assertEqual(Counter(r['review_status'] for r in rows), Counter({'accept': 132, 'revise': 16, 'uncertain': 2}))
        self.assertEqual(Counter(r['task_type'] for r in rows), Counter({'lookup': 75, 'calculate': 75}))
        self.assertEqual(Counter(r['operation'] for r in rows if r['task_type'] == 'calculate'), Counter({'difference': 19, 'sum': 19, 'average': 19, 'ratio': 18}))
        by = {r['pair_id']: r for r in rows}
        self.assertEqual(sorted(r['seq'] for r in rows), list(range(1, 151)))
        self.assertIn('visual_precision_risk', by['S3P011']['risk_flags'])
        self.assertIn('source_field_risk', by['S3P080']['risk_flags'])
        self.assertEqual(by['S3P011']['review_status'], 'uncertain')
        self.assertEqual(by['S3P080']['review_status'], 'uncertain')
        self.assertFalse(by['S3P011']['sensitivity_eligible'])
        self.assertFalse(by['S3P080']['sensitivity_eligible'])

if __name__ == '__main__':
    unittest.main()
