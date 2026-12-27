#!/usr/bin/env python3
import hashlib, json, math, unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
D = ROOT / 'v8/data/e12'


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


class E12DataTests(unittest.TestCase):
    def test_freeze_and_counts(self):
        f = json.loads((D / 'manifest_freeze.json').read_text())
        self.assertEqual(f['counts']['paired_rows'], 3448)
        self.assertEqual(f['counts']['control_rows'], 3448)
        self.assertEqual(f['counts']['style_questions'], 976)
        for n, h in f['files'].items():
            self.assertEqual(hashlib.sha256((D / n).read_bytes()).hexdigest(), h)

    def test_pairing_and_control(self):
        p = loadl(D / 'e12_train_index_3448.jsonl'); c = loadl(D / 'control_unpaired_index_3448.jsonl')
        pc = defaultdict(set); cc = defaultdict(set)
        for r in p:
            if r['task_type'] != 'natural': pc[(r['base_id'], r['style'])].add(r['mode'])
        for r in c:
            if r['task_type'] != 'natural': cc[(r['base_id'], r['style'])].add(r['mode'])
        self.assertEqual(len(pc), 976); self.assertTrue(all(v == {'direct', 'structured'} for v in pc.values()))
        self.assertEqual(len(cc), 976); self.assertTrue(all(len(v) == 1 for v in cc.values()))
        self.assertEqual(Counter(r['mode'] for r in c if r['task_type'] != 'natural'), {'direct': 976, 'structured': 976})
        def per_base(rows):
            d = defaultdict(Counter)
            for r in rows:
                if r['task_type'] != 'natural':
                    d[r['base_id']][r['mode']] += 1
                    d[r['base_id']]['kw' if r['keyword_present'] else 'nokw'] += 1
            return d
        bp, bc = per_base(p), per_base(c)
        self.assertEqual(len(bc), 244)
        for d in list(bp.values()) + list(bc.values()):
            self.assertEqual((d['direct'], d['structured'], d['kw'], d['nokw']), (4, 4, 4, 4))
        ca = json.loads((D / 'control_pair_assignment.json').read_text())
        self.assertEqual(sorted(Counter(v['pair_scheme'] for v in ca['assignment'].values()).values()), [40, 40, 41, 41, 41, 41])

    def test_control_assistant_targets_match_paired(self):
        p_rows = loadl(D / 'e12_train_3448.jsonl'); p_idx = loadl(D / 'e12_train_index_3448.jsonl')
        c_rows = loadl(D / 'control_unpaired_train_3448.jsonl'); c_idx = loadl(D / 'control_unpaired_index_3448.jsonl')
        def per_base(rows, idx):
            d = defaultdict(Counter)
            for r, x in zip(rows, idx):
                if x['task_type'] != 'natural':
                    d[x['base_id']][r['messages'][1]['content']] += 1
            return d
        bp, bc = per_base(p_rows, p_idx), per_base(c_rows, c_idx)
        self.assertEqual(len(bp), 244)
        self.assertTrue(all(bp[k] == bc[k] for k in bp))
        self.assertEqual(Counter(r['messages'][1]['content'] for r in p_rows), Counter(r['messages'][1]['content'] for r in c_rows))

    def test_four_styles_and_keyword_deletion(self):
        rs = loadl(D / 'question_styles_976.jsonl')
        self.assertEqual(Counter(r['variant_key'] for r in rs), {'synth_kw': 244, 'synth_nokw': 244, 'natural_kw': 244, 'natural_nokw': 244})
        by = defaultdict(dict)
        for r in rs: by[r['base_id']][r['variant_key']] = r['question']
        for d in by.values():
            self.assertEqual(d['synth_kw'].replace(' series', '', 1), d['synth_nokw'])
            self.assertEqual(d['natural_kw'].replace(' series', '', 1), d['natural_nokw'])
            self.assertIn('series', d['synth_kw']); self.assertNotIn('series', d['synth_nokw'])
            self.assertIn('series', d['natural_kw']); self.assertNotIn('series', d['natural_nokw'])

    def test_budget_and_heldout(self):
        b = json.loads((D / 'arms_and_budget.json').read_text())
        self.assertEqual(b['E12_PAIRED']['budget']['optimizer_steps_total'], 432)
        self.assertEqual(b['CONTROL_UNPAIRED']['budget']['optimizer_steps_total'], 432)
        self.assertEqual(3448 // 2, 1724); self.assertEqual(math.ceil(1724 / 8), 216); self.assertEqual(216 * 2, 432)
        ins = json.loads((D / 'instructions.json').read_text())
        held = [x['instruction'] for x in ins['heldout_unseen']['direct']] + [x['instruction'] for x in ins['heldout_unseen']['structured']]
        self.assertEqual(len(held), 8); self.assertEqual(len(set(held)), 8)
        self.assertFalse(set(held) & {ins['canonical']['direct']['instruction'], ins['canonical']['structured']['instruction'], ins['auxiliary_legacy_standard_suffix']['instruction']})

    def test_targets_present(self):
        t = json.loads((ROOT / 'v8/reports/e12_design/evaluation_targets.json').read_text())
        ids = {x['id'] for x in t['targets']}
        for x in ('structured_process_coverage', 'direct_answer_only_compliance', 'keyword_intervention_coverage_gap_synthetic',
                  'keyword_intervention_coverage_gap_natural', 'naturalized_evidence_f1', 'naturalized_answer_accuracy_structured',
                  'naturalized_answer_accuracy_direct', 'dev300_direct_answer_accuracy'):
            self.assertIn(x, ids)


if __name__ == '__main__':
    unittest.main()
