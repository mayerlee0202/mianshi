#!/usr/bin/env python3
import json, sys, unittest
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_minimal'; OLD=ROOT/'v7/reports/e11_keyword_experiment'
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
class KeywordMinimalTests(unittest.TestCase):
    def test_only_series_deleted(self):
        old={(q['pair_id'],q['variant']):q for q in loadl(OLD/'questions_300.jsonl') if q['variant'] in ('A','D')}
        new=loadl(OUT/'questions_150.jsonl'); self.assertEqual(len(new),150)
        for r in new:
            src=old[(r['pair_id'],r['base_variant'])]
            self.assertEqual(src['question'].replace(' series','',1), r['question'])
            self.assertNotIn('series',r['question'].lower()); self.assertNotIn('column',r['question'].lower())
    def test_minimal_recheck(self):
        self.assertTrue(json.loads((OUT/'independent_recheck.json').read_text())['all_pass'])
if __name__=='__main__': unittest.main()
