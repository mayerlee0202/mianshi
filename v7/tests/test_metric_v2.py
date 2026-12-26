#!/usr/bin/env python3
import sys, unittest
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'v7/scripts'))
import metric_v2 as m


def gold(op='sum', expr='a+b', answer='300 million', ev=None, task='calculate'):
    if op == 'lookup': task = 'lookup'
    if ev is None:
        if op == 'lookup':
            ev = [{'id': 'a', 'category': '2014', 'series': 'Revenue', 'value': 100.0, 'unit': 'million'}]
        else:
            ev = [{'id': 'a', 'category': '2014', 'series': 'Revenue', 'value': 100.0, 'unit': 'million'},
                  {'id': 'b', 'category': '2015', 'series': 'Revenue', 'value': 200.0, 'unit': 'million'}]
    return {'id': 'x', 'question': 'Q', 'answer': answer, 'evidence': ev, 'expression': expr, '_task_label': task}


def raw(ev, expr='a+b', ans='300 million', plan=None, dup_ev=False, dup_expr=False, order_swap=False):
    e = f'<evidence>{ev}</evidence>'
    if dup_ev: e = e + f'<evidence>{ev}</evidence>'
    x = f'<expression>{expr}</expression>'
    if dup_expr: x = x + f'<expression>{expr}</expression>'
    a = f'<answer>{ans}</answer>'
    body = (f'<plan>{plan}</plan>' if plan else '') + e + x + a
    if order_swap:
        body = a + e + x
    return body

EV = 'a=2014|Revenue|100|million; b=2015|Revenue|200|million'
EV_SWAP = 'a=2015|Revenue|200|million; b=2014|Revenue|100|million'
EV_MILLION = EV


class MetricV2Tests(unittest.TestCase):
    def test_01_normal_variable_order(self):
        s = m.score_raw_v2(gold(), raw(EV), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'aligned')
        self.assertTrue(s['original_expression_exact_correct'])
        self.assertTrue(s['aligned_expression_exact_correct'])
        self.assertTrue(s['expression_semantic_correct'])
        self.assertTrue(s['expression_instance_correct'])
        self.assertTrue(s['semantic_process_fidelity'])

    def test_02_swapped_variables_equivalent(self):
        g = gold(op='ratio', expr='a/b', answer='0.5', ev=[{'id': 'a', 'category': '2014', 'series': 'Revenue', 'value': 100.0, 'unit': 'million'}, {'id': 'b', 'category': '2015', 'series': 'Revenue', 'value': 200.0, 'unit': 'million'}])
        s = m.score_raw_v2(g, raw(EV_SWAP, expr='b/a', ans='0.5'), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'aligned')
        self.assertFalse(s['original_expression_exact_correct'])
        self.assertTrue(s['aligned_expression_exact_correct'])
        self.assertTrue(s['expression_semantic_correct'])
        self.assertEqual(s['semantic_recovery_reason'], 'variable_alignment_exact')

    def test_03_swapped_variables_not_equivalent(self):
        g = gold(op='difference', expr='a-b', answer='100 million')
        s = m.score_raw_v2(g, raw(EV, expr='b-a', ans='-100 million'), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'aligned')
        self.assertFalse(s['original_expression_exact_correct'])
        self.assertFalse(s['aligned_expression_exact_correct'])
        self.assertFalse(s['expression_semantic_correct'])
        self.assertTrue(s['direction_sensitive'])

    def test_04_same_value_different_entity(self):
        g = gold()
        bad = 'a=2014|Cost|100|million; b=2015|Revenue|200|million'
        s = m.score_raw_v2(g, raw(bad), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'alignment_failed')
        self.assertFalse(s['expression_semantic_correct'])

    def test_05_same_year_different_series(self):
        g = gold()
        bad = 'a=2014|Profit|100|million; b=2015|Revenue|200|million'
        s = m.score_raw_v2(g, raw(bad), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'alignment_failed')
        self.assertFalse(s['expression_semantic_correct'])

    def test_06_same_series_different_year(self):
        g = gold()
        bad = 'a=2015|Revenue|100|million; b=2015|Revenue|200|million'
        s = m.score_raw_v2(g, raw(bad), 'D2_training_prompt')
        self.assertIn(s['variable_alignment_status'], ('alignment_failed', 'ambiguous'))
        self.assertFalse(s['expression_semantic_correct'])

    def test_07_unit_mismatch(self):
        g = gold()
        bad = 'a=2014|Revenue|100|billion; b=2015|Revenue|200|million'
        s = m.score_raw_v2(g, raw(bad), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'alignment_failed')
        self.assertFalse(s['expression_semantic_correct'])

    def test_08_missing_evidence(self):
        g = gold()
        s = m.score_raw_v2(g, raw(''), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'alignment_failed')
        self.assertFalse(s['expression_semantic_correct'])

    def test_09_duplicate_evidence(self):
        g = gold()
        bad = 'a=2014|Revenue|100|million; b=2014|Revenue|100|million'
        s = m.score_raw_v2(g, raw(bad), 'D2_training_prompt')
        self.assertIn(s['variable_alignment_status'], ('ambiguous', 'alignment_failed'))
        self.assertFalse(s['expression_semantic_correct'])

    def test_10_unable_unique_mapping(self):
        ev = [{'id': 'a', 'category': '2014', 'series': 'Revenue', 'value': 100.0, 'unit': 'million'},
              {'id': 'b', 'category': '2014', 'series': 'Revenue', 'value': 100.0, 'unit': 'million'}]
        g = gold(ev=ev)
        s = m.score_raw_v2(g, raw('a=2014|Revenue|100|million; b=2014|Revenue|100|million'), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'ambiguous')
        self.assertFalse(s['expression_semantic_correct'])

    def test_11_addition_commutative(self):
        g = gold(op='sum', expr='a+b', answer='300 million')
        s = m.score_raw_v2(g, raw(EV, expr='b+a'), 'D2_training_prompt')
        self.assertFalse(s['aligned_expression_exact_correct'])
        self.assertTrue(s['expression_semantic_correct'])
        self.assertEqual(s['semantic_recovery_reason'], 'algebraic_equivalence_after_alignment')

    def test_12_average_operand_swap(self):
        g = gold(op='average', expr='(a+b)/2', answer='150 million')
        s = m.score_raw_v2(g, raw(EV, expr='(b+a)/2', ans='150 million'), 'D2_training_prompt')
        self.assertFalse(s['aligned_expression_exact_correct'])
        self.assertTrue(s['expression_semantic_correct'])

    def test_13_division_direction_reversed(self):
        g = gold(op='ratio', expr='a/b', answer='0.5')
        s = m.score_raw_v2(g, raw(EV, expr='b/a', ans='0.5'), 'D2_training_prompt')
        self.assertFalse(s['expression_semantic_correct'])
        self.assertFalse(s['expression_instance_correct'])
        self.assertTrue(s['direction_sensitive'])

    def test_14_subtraction_direction_reversed(self):
        g = gold(op='difference', expr='a-b', answer='100 million')
        s = m.score_raw_v2(g, raw(EV, expr='b-a', ans='100 million'), 'D2_training_prompt')
        self.assertFalse(s['expression_semantic_correct'])
        self.assertFalse(s['expression_instance_correct'])
        self.assertTrue(s['direction_sensitive'])

    def test_15_abs_vs_directional_subtraction(self):
        ev = [{'id': 'a', 'category': '2014', 'series': 'Revenue', 'value': 200.0, 'unit': 'million'},
              {'id': 'b', 'category': '2015', 'series': 'Revenue', 'value': 100.0, 'unit': 'million'}]
        g = gold(op='difference', expr='a-b', answer='100 million', ev=ev)
        s = m.score_raw_v2(g, raw('a=2014|Revenue|200|million; b=2015|Revenue|100|million', expr='abs(a-b)', ans='100 million'), 'D2_training_prompt')
        self.assertFalse(s['expression_semantic_correct'])
        self.assertTrue(s['expression_instance_correct'])
        self.assertTrue(s['abs_difference_variant'])
        self.assertTrue(s['direction_sensitive'])
        self.assertEqual(s['semantic_recovery_reason'], 'instance_only_not_semantically_equivalent')

    def test_16_numeric_coincidence_semantically_wrong(self):
        ev = [{'id': 'a', 'category': 'x', 'series': 'S', 'value': 2.0, 'unit': ''},
              {'id': 'b', 'category': 'y', 'series': 'S', 'value': 2.0, 'unit': ''}]
        g = gold(op='sum', expr='a+b', answer='4', ev=ev)
        s = m.score_raw_v2(g, raw('a=x|S|2|; b=y|S|2|', expr='a*b', ans='4'), 'D2_training_prompt')
        self.assertFalse(s['expression_semantic_correct'])
        self.assertTrue(s['expression_instance_correct'])

    def test_17_empty_expression_lookup(self):
        g = gold(op='lookup', expr='', answer='100 million')
        ev = 'a=2014|Revenue|100|million'
        s = m.score_raw_v2(g, raw(ev, expr='', ans='100 million'), 'D2_training_prompt')
        self.assertTrue(s['expression_semantic_correct'])
        self.assertTrue(s['aligned_expression_exact_correct'])
        self.assertIsNone(s['expression_instance_correct'])
        self.assertTrue(s['semantic_process_fidelity'])

    def test_18_single_variable_not_lookup(self):
        g = gold(op='lookup', expr='', answer='100 million')
        ev = 'a=2014|Revenue|100|million'
        s = m.score_raw_v2(g, raw(ev, expr='a', ans='100 million'), 'D2_training_prompt')
        self.assertEqual(s['expression_state'], 'valid_single_variable')
        self.assertFalse(s['expression_semantic_correct'])
        self.assertFalse(s['semantic_process_fidelity'])

    def test_19_illegal_ast(self):
        g = gold()
        s = m.score_raw_v2(g, raw(EV, expr='a**2', ans='10000'), 'D2_training_prompt')
        self.assertEqual(s['expression_state'], 'invalid')
        self.assertFalse(s['expression_semantic_correct'])
        self.assertFalse(s['expression_instance_correct'])

    def test_20_complete_tags_but_field_parse_failure(self):
        g = gold()
        bad = '<evidence>a=2014|Revenue|100</evidence><expression>a+b</expression><answer>300</answer>'
        s = m.score_raw_v2(g, bad, 'D2_training_prompt')
        self.assertTrue(s['raw_process_coverage'])
        self.assertFalse(s['parseable_process_coverage'])
        self.assertTrue(s['process_parse_failure_given_generated'])
        self.assertFalse(s['expression_semantic_correct'])

    def test_21_duplicate_tags_and_order_anomaly(self):
        g = gold()
        s1 = m.score_raw_v2(g, raw(EV, dup_ev=True), 'D2_training_prompt')
        self.assertTrue(s1['raw_process_coverage'])
        self.assertTrue(s1['raw_tag_duplicate'])
        s2 = m.score_raw_v2(g, raw(EV, order_swap=True), 'D2_training_prompt')
        self.assertTrue(s2['raw_process_coverage'])
        self.assertTrue(s2['raw_tag_order_anomaly'])
        self.assertFalse(s2['strict_format_valid'])

    def test_22_nonfinite_and_division_by_zero(self):
        g = gold()
        ev_nan = 'a=2014|Revenue|nan|million; b=2015|Revenue|200|million'
        s = m.score_raw_v2(g, raw(ev_nan), 'D2_training_prompt')
        self.assertEqual(s['variable_alignment_status'], 'alignment_failed')
        self.assertFalse(s['expression_semantic_correct'])
        g0 = gold(op='ratio', expr='a/b', answer='1', ev=[{'id': 'a', 'category': 'x', 'series': 'S', 'value': 1.0, 'unit': ''}, {'id': 'b', 'category': 'y', 'series': 'S', 'value': 0.0, 'unit': ''}])
        s0 = m.score_raw_v2(g0, raw('a=x|S|1|; b=y|S|0|', expr='a/b', ans='1'), 'D2_training_prompt')
        self.assertFalse(s0['expression_instance_correct'])
        self.assertIsNotNone(s0['expression_instance_error'])


if __name__ == '__main__':
    unittest.main()
