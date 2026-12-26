#!/usr/bin/env python3
"""Independent verification of Phase-A metric audit and recovered D3/D4 raw predictions."""
import csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); V6=ROOT/'v6'; OUT=V6/'reports/e10_stage3/metric_audit'; S1=V6/'reports/e10_stage1_eval'
sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(V6/'scripts')); sys.path.insert(0,str(ROOT/'v5/d6'))
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, parse_bare_answer, norm_expr
import evaluate_e10 as ev

REQ_RAW=['id','model','dataset','prompt','question','gold','raw_output','parsed_answer','plan_label','evidence','expression','answer_correct','process_fidelity','plan_aware_process_fidelity','plan_action_conflict']
MODELS=['E9','E10_A','E10_B']; DATASETS=['dev300','h_full','h_lookup']; PROMPTS=['D1_reparse','D2_training_prompt','P2','P3','D3','D4']
PREFIX={'E9':'e9','E10_A':'e10a','E10_B':'e10b'}
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def recs_for(ds):
 if ds=='h_lookup':
  rows=load(V6/'manifests/h_lookup.jsonl')
  for r in rows: r['_task_label']='lookup'
  return rows
 if ds=='h_full':
  rows=load(ROOT/'v4/data/h_full_300.jsonl')
  for r in rows: r['_task_label']='calculate'
  return rows
 rows=load(ROOT/'data/processed/dev_300/dev_300.jsonl'); lab={r['id']:r for r in load(V6/'manifests/dev300_task_types.jsonl')}
 for r in rows:
  l=lab[r['id']]; r['_task_label']={'lookup':'lookup','arithmetic':'calculate'}.get(l['task_type_prelabel'])
 return rows
def raw_for(model,ds,prompt,recs):
 ids={r['id'] for r in recs}
 if prompt in ('D1_reparse','D2_training_prompt'): p=S1/'predictions'/model/f'{ds}_direct.jsonl'
 elif prompt=='P2': p=S1/'predictions'/model/f'{ds}_p2.jsonl'
 elif prompt=='P3': p=S1/'predictions'/model/f'{ds}_p3.jsonl'
 else: p=V6/f'runs/e10_stage2_eval/{PREFIX[model]}_{prompt}/predictions.jsonl'
 rows=load(p)
 if prompt in ('D3','D4'): rows=[r for r in rows if r['id'] in ids]
 return {r['id']:r for r in rows}
def main():
    checks={}; errors=[]
    def chk(k,cond):
        checks[k]=bool(cond)
        if not cond: errors.append(k)
    # files
    expected=['corrected_metrics.csv','plan_action_conflicts.csv','process_fidelity_audit.csv','prompt_comparison_corrected.csv','raw_predictions','audit_report.md','verification.json']
    # audit_report may be built after this script; check separately as warning? require later; don't fail here maybe don't include audit_report in existence now.
    for f in ['corrected_metrics.csv','plan_action_conflicts.csv','process_fidelity_audit.csv','prompt_comparison_corrected.csv','raw_predictions']:
        chk('exists_'+f,(OUT/f).exists())
    cm=list(csv.DictReader(open(OUT/'corrected_metrics.csv'))); pfa=list(csv.DictReader(open(OUT/'process_fidelity_audit.csv'))); pac=list(csv.DictReader(open(OUT/'plan_action_conflicts.csv')))
    chk('corrected_rows_54',len(cm)==54); chk('fidelity_rows_54',len(pfa)==54); chk('conflict_rows_54',len(pac)==54)
    # audit reproduction recomputed independently from raw D3/D4 and P2
    recs={ds:recs_for(ds) for ds in DATASETS}; recmaps={ds:{r['id']:r for r in recs[ds]} for ds in DATASETS}
    def recompute(model,ds,prompt):
        by=raw_for(model,ds,prompt,recs[ds]); out=[]
        for r in recs[ds]:
            raw=by[r['id']].get('raw_output') or ''; task=r['_task_label']
            plan=ev.parse_plan_state(raw); expr=ev.parse_expression_state(raw)
            evtag=get_tag(raw,'evidence'); ev_valid=False; pe=[]; evc=None
            try:
                if evtag is not None: pe=parse_evidence(evtag,allow_empty=False); ev_valid=bool(pe)
            except Exception: pe=[]; ev_valid=False
            gold_ev=r.get('evidence') or []
            if gold_ev:
                f1=float(evidence_f1(pe,gold_ev)['f1']) if ev_valid else 0.0
                evc=bool(f1>=1-1e-9)
            m=evaluate(raw,r,prompt='P0' if prompt in ('D1_reparse','D2_training_prompt') else 'P2'); ans=bool(m['content_answer_accuracy'])
            strict=ev.strict_format_check(raw,protocol='p3' if prompt in ('P3','D3','D4') else 'p2')[0]
            expr_exact=None
            if 'expression' in r:
                expr_exact=bool(expr['tag_present'] and expr['state'] not in ('missing','invalid') and norm_expr(expr['expr_text'])==norm_expr(r.get('expression')))
            orig=None; pa=None; plan_wrong=None
            if gold_ev and task in ('lookup','calculate'):
                base=bool(ans and evc is True and strict) if False else bool(ans and evc is True and strict and ((expr['state']=='valid_empty') if task=='lookup' else (expr_exact is True)))
                orig=base; match=bool(plan['state']=='valid' and plan['label']==task); pa=bool(base and match); plan_wrong=bool(base and not match)
            out.append({'id':r['id'],'orig':orig,'plan_aware':pa,'plan_wrong':plan_wrong})
        return out
    def counts(model,ds,prompt):
        it=recompute(model,ds,prompt)
        o=sum(1 for x in it if x['orig'] is True); n=sum(1 for x in it if x['orig'] is not None); pa=sum(1 for x in it if x['plan_aware'] is True); pw=sum(1 for x in it if x['plan_wrong'] is True)
        return o,n,pa,pw
    o3,n3,pa3,_=counts('E10_B','h_full','D3'); o4,n4,pa4,pw4=counts('E10_B','h_full','D4')
    chk('repro_D3_orig_8_300',(o3,n3)==(8,300)); chk('repro_D3_planaware_0_300',pa3==0)
    chk('repro_D4_orig_52_300',(o4,n4)==(52,300)); chk('repro_D4_planaware_2_300',pa4==2); chk('repro_D4_orig_plan_wrong_50',pw4==50)
    # compare CSV reproduction row values
    def findrow(rows,model,ds,prompt): return next(r for r in rows if r['model']==model and r['dataset']==ds and r['prompt']==prompt)
    r3=findrow(pfa,'E10_B','h_full','D3'); r4=findrow(pfa,'E10_B','h_full','D4')
    chk('csv_D3_orig',int(r3['original_process_fidelity_n'])==8 and int(r3['original_process_fidelity_den'])==300)
    chk('csv_D3_planaware',int(r3['plan_aware_process_fidelity_n'])==0)
    chk('csv_D4_orig',int(r4['original_process_fidelity_n'])==52 and int(r4['original_process_fidelity_den'])==300)
    chk('csv_D4_planaware',int(r4['plan_aware_process_fidelity_n'])==2)
    chk('csv_D4_planwrong',int(r4['original_process_correct_plan_wrong_count'])==50)
    # dev300 process metrics NA (not 0)
    for r in pfa:
        if r['dataset']=='dev300':
            chk(f"na_dev300_{r['model']}_{r['prompt']}",r['original_process_fidelity_rate'] in ('',None) and r['plan_aware_process_fidelity_rate'] in ('',None))
    # raw recovery
    raw_index=list(csv.DictReader(open(OUT/'raw_recovery_index.csv')))
    chk('raw_recovery_18_files',len(raw_index)==18); chk('raw_recovery_4500_rows',sum(int(x['n']) for x in raw_index)==4500)
    total=0
    for model in MODELS:
        for ds in DATASETS:
            for prompt in ['D3','D4']:
                p=OUT/'raw_predictions'/model/f'{ds}_{prompt}.jsonl'; rows=load(p); total+=len(rows)
                chk(f'raw_fields_{model}_{ds}_{prompt}',all(all(k in r for k in REQ_RAW) for r in rows))
                chk(f'raw_count_{model}_{ds}_{prompt}',len(rows)==len(recs[ds]))
                srv=raw_for(model,ds,prompt,recs[ds])
                chk(f'raw_match_server_{model}_{ds}_{prompt}',all(r['raw_output']==srv[r['id']].get('raw_output') for r in rows))
                chk(f'raw_ids_{model}_{ds}_{prompt}',{r['id'] for r in rows}==set(recmaps[ds]))
    chk('raw_total_4500',total==4500)
    # prompt comparison orientation
    pc=list(csv.DictReader(open(OUT/'prompt_comparison_corrected.csv')))
    chk('prompt_comparison_rows',len(pc)>0)
    diff_bad=0; orientation_bad=0
    for r in pc:
        if r['value_old'] not in ('',None) and r['value_new'] not in ('',None):
            if abs(float(r['diff_new_minus_old'])-(float(r['value_new'])-float(r['value_old'])))>1e-9: diff_bad+=1
        if r['comparison']=='D4_vs_D3' and (r['old_prompt']!='D3' or r['new_prompt']!='D4'): orientation_bad+=1
    chk('prompt_diff_equals_new_minus_old',diff_bad==0); chk('D4_vs_D3_old_D3_new_D4',orientation_bad==0)
    # conflict consistency check: conflict_n <= judgeable_n and category counts sum n
    for r in pac:
        n=int(r['n']); cats=sum(int(r[k]) for k in ['conflict_lookup_valid_arithmetic_n','conflict_calculate_valid_empty_n','consistent_lookup_valid_empty_n','consistent_calculate_valid_arithmetic_n','single_variable_n','valid_other_category_n','invalid_missing_expression_category_n','invalid_missing_plan_category_n'])
        chk(f"conflict_partition_{r['model']}_{r['dataset']}_{r['prompt']}",cats==n and int(r['conflict_n'])<=int(r['judgeable_n']))
    # recovered raw files also preserve old stage2 files untouched (no raw_output there; not modified check impossible via git here)
    result={'schema':'v6_e10_stage3_phasea_verification_v1','all_pass':len(errors)==0,'n_checks':len(checks),'failed_checks':[k for k,v in checks.items() if not v],'errors':errors,
            'reproduction':{'E10_B_h_full_D3':{'original_process':f'{o3}/{n3}','plan_aware_process':f'{pa3}/{n3}'},
                            'E10_B_h_full_D4':{'original_process':f'{o4}/{n4}','plan_aware_process':f'{pa4}/{n4}','original_process_correct_plan_wrong':pw4}},
            'raw_recovery':{'files':len(raw_index),'rows':total},'prompt_comparison_rows':len(pc),'checks':checks}
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['all_pass','n_checks','failed_checks','errors','reproduction','raw_recovery']},ensure_ascii=False,indent=2))
    if not result['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()
