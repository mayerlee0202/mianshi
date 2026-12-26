#!/usr/bin/env python3
import csv, sys, unittest
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); sys.path.insert(0,str(ROOT/'v6/scripts')); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'v5/d6'))
import e10_stage3_metrics as m

EV_A='a=2019|Revenue|2.5|million'; EV_B='b=2018|Revenue|1.5|million'

def rec(task='calculate', gold_expr='a-b', gold_ev=None, gold_answer='1.0 million'):
    if gold_ev is None:
        gold_ev=[{'id':'a','category':'2019','series':'Revenue','value':2.5,'unit':'million'},{'id':'b','category':'2018','series':'Revenue','value':1.5,'unit':'million'}] if task=='calculate' else [{'id':'a','category':'2019','series':'Revenue','value':2.5,'unit':'million'}]
    return {'id':'x','question':'Q','answer':gold_answer,'source':'synthetic_h','evidence':gold_ev,'expression':gold_expr,'_task_label':task,'_task_prelabel':task}

def raw(plan=None, ev=EV_A+'; '+EV_B, expr='a-b', ans='1.0 million', dup_plan=False, missing_expr=False, missing_ev=False):
    p=''
    if plan is not None: p=f'<plan>{plan}</plan>'
    if dup_plan: p='<plan>calculate</plan>' if plan is None else p+f'<plan>{plan}</plan>'
    e='' if missing_ev else f'<evidence>{ev}</evidence>'
    x='' if missing_expr else f'<expression>{expr}</expression>'
    return f'{p}{e}{x}<answer>{ans}</answer>'

class Stage3MetricTests(unittest.TestCase):
    def test_normal_calculate_plan_aware(self):
        s=m.score_raw_item(rec(), raw(plan='calculate'), 'D3')
        self.assertTrue(s['answer_correct']); self.assertTrue(s['strict_format_valid'])
        self.assertTrue(s['original_process_fidelity']); self.assertTrue(s['plan_aware_process_fidelity'])
        self.assertTrue(s['explicit_plan_full_joint_correct']); self.assertFalse(s['plan_action_conflict'])
        self.assertEqual(s['plan_action_category'],'consistent_calculate_valid_arithmetic')
        self.assertEqual(s['coverage'],{'plan':True,'evidence':True,'expression':True,'answer':True,'evidence_expression_answer':True,'plan_evidence_expression_answer':True})

    def test_normal_lookup_plan_aware(self):
        s=m.score_raw_item(rec('lookup','',rec('lookup','')['evidence'],'2.5 million'), raw(plan='lookup',ev=EV_A,expr='',ans='2.5 million'), 'D3')
        self.assertTrue(s['original_process_fidelity']); self.assertTrue(s['plan_aware_process_fidelity'])
        self.assertEqual(s['plan_action_category'],'consistent_lookup_valid_empty')

    def test_missing_plan_not_joint_for_optional_protocol_and_not_true(self):
        s=m.score_raw_item(rec(), raw(plan=None), 'P2')
        self.assertTrue(s['strict_format_valid']); self.assertTrue(s['original_process_fidelity'])
        self.assertFalse(s['plan_aware_process_fidelity']); self.assertFalse(s['explicit_plan_full_joint_correct'])
        self.assertTrue(s['original_process_correct_plan_wrong'])
        self.assertEqual(s['plan_state'],'missing')
        # Plan-required protocol: strict format also fails when Plan missing
        s2=m.score_raw_item(rec(), raw(plan=None), 'D3')
        self.assertFalse(s2['strict_format_valid']); self.assertFalse(s2['plan_aware_process_fidelity'])

    def test_invalid_plan_and_empty_expression_conflict(self):
        s=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='sum',ev=EV_A,expr='',ans='2.5 million'), 'D3')
        self.assertEqual(s['plan_state'],'invalid'); self.assertFalse(s['plan_valid']); self.assertIsNone(s['plan_label'])
        self.assertEqual(s['plan_action_category'],'invalid_missing_plan'); self.assertFalse(s['plan_action_conflict'])
        c=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='calculate',ev=EV_A,expr='',ans='2.5 million'), 'P2')
        self.assertTrue(c['plan_action_conflict']); self.assertEqual(c['plan_action_category'],'conflict_calculate_valid_empty')
        self.assertTrue(c['plan_action_judgeable'])

    def test_lookup_plan_with_arithmetic_expression_conflict(self):
        s=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='lookup',ev=EV_A+'; '+EV_B,expr='a-b',ans='2.5 million'), 'D3')
        self.assertTrue(s['plan_action_conflict']); self.assertFalse(s['plan_action_judgeable'] is False)
        self.assertEqual(s['plan_action_category'],'conflict_lookup_valid_arithmetic')
        self.assertTrue(s['conflict_lookup_arithmetic'])
        self.assertFalse(s['plan_aware_process_fidelity'])

    def test_wrong_plan_original_process_correct(self):
        # lookup truth, explicit calculate Plan, empty expression: original process can pass under P2 optional Plan
        s=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='calculate',ev=EV_A,expr='',ans='2.5 million'), 'P2')
        self.assertTrue(s['original_process_fidelity']); self.assertFalse(s['plan_aware_process_fidelity'])
        self.assertTrue(s['original_process_correct_plan_wrong'])
        self.assertTrue(s['plan_action_conflict'])
        # plan-required protocol: original fidelity ignores Plan correctness (still true), while plan-aware requires correct Plan
        d=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='calculate',ev=EV_A,expr='',ans='2.5 million'), 'D3')
        self.assertTrue(d['original_process_fidelity']); self.assertFalse(d['plan_aware_process_fidelity'])
        self.assertTrue(d['original_process_correct_plan_wrong'])

    def test_single_variable_and_other_and_missing_expression(self):
        s=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='lookup',ev=EV_A,expr='a',ans='2.5 million'), 'P2')
        self.assertEqual(s['expression_state'],'valid_single_variable'); self.assertEqual(s['plan_action_category'],'single_variable')
        self.assertFalse(s['plan_action_judgeable']); self.assertFalse(s['plan_action_conflict'])
        o=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='lookup',ev=EV_A,expr='42',ans='2.5 million'), 'P2')
        self.assertEqual(o['expression_state'],'valid_other'); self.assertEqual(o['plan_action_category'],'valid_other')
        z=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan='lookup',ev=EV_A,ans='2.5 million',missing_expr=True), 'P2')
        self.assertEqual(z['expression_state'],'missing'); self.assertEqual(z['plan_action_category'],'invalid_missing_expression')
        self.assertFalse(z['plan_action_judgeable'])

    def test_duplicate_tags_strict_format_fails(self):
        s=m.score_raw_item(rec(), raw(plan='calculate',dup_plan=True), 'D3')
        self.assertFalse(s['strict_format_valid']); self.assertFalse(s['original_process_fidelity'])
        # duplicate expression tag
        x='<plan>calculate</plan><evidence>'+EV_A+'; '+EV_B+'</evidence><expression>a-b</expression><expression>a-b</expression><answer>1.0 million</answer>'
        s2=m.score_raw_item(rec(), x, 'D3'); self.assertFalse(s2['strict_format_valid'])

    def test_no_gold_process_is_na_not_zero(self):
        recn={'id':'n','question':'Q','answer':'3','source':'human','_task_label':None,'_task_prelabel':'comparison'}
        s=m.score_raw_item(recn, '<answer>3</answer>', 'P2')
        self.assertIsNone(s['original_process_fidelity']); self.assertIsNone(s['plan_aware_process_fidelity'])
        a=m.aggregate_items([s])
        self.assertIsNone(a['original_process_fidelity']); self.assertIsNone(a['plan_aware_process_fidelity'])
        self.assertIsNone(a['explicit_plan_full_joint_correct'])

    def test_coverage_does_not_zero_e10a_without_plan(self):
        s=m.score_raw_item(rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million'),
                           raw(plan=None,ev=EV_A,expr='',ans='2.5 million'), 'P2')
        a=m.aggregate_items([s])
        self.assertEqual(a['plan_coverage']['numerator'],0)
        self.assertEqual(a['evidence_coverage']['numerator'],1)
        self.assertEqual(a['expression_coverage']['numerator'],1)
        self.assertEqual(a['evidence_expression_answer_coverage']['numerator'],1)
        self.assertEqual(a['plan_evidence_expression_answer_coverage']['numerator'],0)

    def test_plan_action_conflict_summary(self):
        rec_calc=rec(); rec_lookup=rec(task='lookup',gold_expr='',gold_ev=rec('lookup','')['evidence'],gold_answer='2.5 million')
        items=[m.score_raw_item(rec_calc,raw(plan='calculate',ev=EV_A+'; '+EV_B),'D3'),
               m.score_raw_item(rec_lookup,raw(plan='lookup',ev=EV_A,expr='',ans='2.5 million'),'D3'),
               m.score_raw_item(rec_lookup,raw(plan='lookup',ev=EV_A+'; '+EV_B,expr='a-b',ans='2.5 million'),'D3'),
               m.score_raw_item(rec_lookup,raw(plan='calculate',ev=EV_A,expr='',ans='2.5 million'),'D3')]
        a=m.aggregate_items(items)
        self.assertEqual(a['plan_action_judgeable_coverage']['numerator'],4)
        self.assertEqual(a['conflict_n'],2)
        self.assertEqual(a['plan_action_conflict_all']['numerator'],2)
        self.assertEqual(a['plan_action_conflict_judgeable']['denominator'],4)
        self.assertEqual(a['plan_action_conflict_all']['rate'],0.5)
        self.assertEqual(a['plan_action_category_counts']['conflict_lookup_valid_arithmetic'],1)
        self.assertEqual(a['plan_action_category_counts']['conflict_calculate_valid_empty'],1)

    def test_prompt_comparison_orientation(self):
        p=ROOT/'v6/reports/e10_stage3/metric_audit/prompt_comparison_corrected.csv'
        if not p.exists(): self.skipTest('audit outputs not built yet')
        with open(p) as f: rows=list(csv.DictReader(f))
        r=[x for x in rows if x['comparison']=='D4_vs_D3' and x['metric']=='answer_accuracy']
        self.assertTrue(r)
        for x in r:
            self.assertEqual(x['old_prompt'],'D3'); self.assertEqual(x['new_prompt'],'D4')
            if x['value_old'] not in ('',None) and x['value_new'] not in ('',None):
                self.assertAlmostEqual(float(x['diff_new_minus_old']),float(x['value_new'])-float(x['value_old']),places=12)

if __name__=='__main__': unittest.main()
