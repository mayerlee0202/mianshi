#!/usr/bin/env python3
import json, re, sys, unittest
from collections import Counter
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_experiment'
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
class KeywordExperimentTests(unittest.TestCase):
    def test_questions_2x2_control(self):
        q=loadl(OUT/'questions_300.jsonl')
        self.assertEqual(len(q),300); self.assertEqual(len({x['parent_chart_id'] for x in q}),75)
        self.assertEqual(Counter(x['variant'] for x in q),{'A':75,'B':75,'C':75,'D':75})
        for r in q:
            self.assertIn(r['category'],r['question']); self.assertIn(r['series'],r['question'])
            hs=bool(re.search(r'\bseries\b',r['question'],re.I)); hc=bool(re.search(r'\bcolumn\b',r['question'],re.I))
            self.assertEqual(hs,r['variant'] in ('A','D')); self.assertFalse(hc)
    def test_predictions_and_recheck(self):
        for m in ['E10_A','E11']:
            p=loadl(OUT/'predictions'/f'{m}.jsonl'); self.assertEqual(len(p),300)
            self.assertTrue(all(x.get('raw_output','').strip() for x in p))
        rev=json.loads((OUT/'independent_recheck.json').read_text()); self.assertTrue(rev['all_pass'])
    def test_keyword_effect_direction(self):
        s=loadl(OUT/'keyword_2x2_summary.csv') if False else None
        import csv
        rows={(r['model'],r['metric']):r for r in csv.DictReader(open(OUT/'keyword_2x2_summary.csv',encoding='utf-8'))}
        for m in ['E10_A','E11']:
            r=rows[(m,'parseable_process_coverage')]
            self.assertGreater(float(r['A_minus_B']),0.5); self.assertGreater(float(r['D_minus_C']),0.4)
if __name__=='__main__': unittest.main()
