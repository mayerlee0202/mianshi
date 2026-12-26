#!/usr/bin/env python3
"""Phase A: reparse Stage-1/2 raw predictions with corrected process metrics; recover D3/D4 raw outputs."""
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); V6=ROOT/'v6'; OUT=V6/'reports/e10_stage3/metric_audit'; S1=V6/'reports/e10_stage1_eval'
sys.path.insert(0,str(V6/'scripts'))
import e10_stage3_metrics as m

MODELS=['E9','E10_A','E10_B']; DATASETS=['dev300','h_full','h_lookup']
PROMPTS=['D1_reparse','D2_training_prompt','P2','P3','D3','D4']; RUN_PREFIX={'E9':'e9','E10_A':'e10a','E10_B':'e10b'}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def write_csv(p,rows,fields=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        Path(p).write_text(''); return
    keys=fields or list(rows[0].keys())
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n'); w.writeheader(); w.writerows(rows)
def recs_for(ds):
    if ds=='h_lookup':
        rows=load(V6/'manifests/h_lookup.jsonl')
        for r in rows: r['_task_label']='lookup'; r['_task_prelabel']='lookup'
        return rows
    if ds=='h_full':
        rows=load(ROOT/'v4/data/h_full_300.jsonl')
        for r in rows: r['_task_label']='calculate'; r['_task_prelabel']='calculate'
        return rows
    rows=load(ROOT/'data/processed/dev_300/dev_300.jsonl'); lab={r['id']:r for r in load(V6/'manifests/dev300_task_types.jsonl')}
    for r in rows:
        l=lab[r['id']]; r['_task_prelabel']=l['task_type_prelabel']; r['_task_label']={'lookup':'lookup','arithmetic':'calculate'}.get(l['task_type_prelabel'])
    return rows

def raw_map(model,ds,prompt,recs):
    ids={r['id'] for r in recs}
    if prompt in ('D1_reparse','D2_training_prompt'):
        p=S1/'predictions'/model/f'{ds}_direct.jsonl'; rows=load(p); reused='Stage1 Direct raw_output'
    elif prompt=='P2':
        p=S1/'predictions'/model/f'{ds}_p2.jsonl'; rows=load(p); reused='Stage1 P2 raw_output'
    elif prompt=='P3':
        p=S1/'predictions'/model/f'{ds}_p3.jsonl'; rows=load(p); reused='Stage1 P3 raw_output'
    else:
        p=V6/f'runs/e10_stage2_eval/{RUN_PREFIX[model]}_{prompt}/predictions.jsonl'
        rows=[x for x in load(p) if x['id'] in ids]; reused='Stage2 server raw prediction file'
    by={x['id']:x for x in rows}
    if len(rows)!=len(ids) or set(by)!=ids: raise ValueError((model,ds,prompt,len(rows),len(ids)))
    return by,{'source':str(p.relative_to(ROOT)),'source_sha256':sha(p),'n_raw_rows':len(rows),'reused':reused}

def main():
    OUT.mkdir(parents=True,exist_ok=True); RP=OUT/'raw_predictions'; RP.mkdir(exist_ok=True)
    recs={ds:recs_for(ds) for ds in DATASETS}; recmap={ds:{r['id']:r for r in recs[ds]} for ds in DATASETS}
    items={}; provenance={}
    for model in MODELS:
        for ds in DATASETS:
            for prompt in PROMPTS:
                by,prov=raw_map(model,ds,prompt,recs[ds]); provenance[f'{model}|{ds}|{prompt}']=prov
                its=[]
                for r in recs[ds]:
                    pred=by[r['id']]; raw=pred.get('raw_output') or ''
                    s=m.score_raw_item(r,raw,prompt)
                    s.update({'model':model,'dataset':ds,'prompt':prompt,'question':r['question'],'gold':r['answer'],
                              'raw_output':raw,'task_prelabel':r.get('_task_prelabel'),'chart_type':r.get('chart_type'),'source':r.get('source')})
                    its.append(s)
                items[(model,ds,prompt)]=its
                if prompt in ('D3','D4'):
                    # Stage-2 D3/D4 raw recovery output (new directory; old files untouched)
                    outrows=[]
                    for x in its:
                        outrows.append({
                            'id':x['id'],'model':model,'dataset':ds,'prompt':prompt,'question':x['question'],'gold':x['gold'],
                            'raw_output':x['raw_output'],'parsed_answer':x['parsed_answer'],
                            'plan_label':x['plan_label'],'plan_state':x['plan_state'],
                            'evidence':x['evidence'],'expression':x['expression'],
                            'evidence_parsed':x['evidence_parsed'],'expression_state':x['expression_state'],
                            'answer_correct':x['answer_correct'],'process_fidelity':x['original_process_fidelity'],
                            'plan_aware_process_fidelity':x['plan_aware_process_fidelity'],
                            'plan_action_conflict':x['plan_action_conflict'],
                            'plan_action_category':x['plan_action_category'],
                            'source_raw_file':prov['source'],'source_raw_sha256':prov['source_sha256'],
                        })
                    p=RP/model/f'{ds}_{prompt}.jsonl'; p.parent.mkdir(parents=True,exist_ok=True)
                    with open(p,'w') as f:
                        for row in outrows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    # aggregate
    agg={}; corrected=[]; conflict_rows=[]; fidelity_rows=[]
    for model in MODELS:
        for ds in DATASETS:
            for prompt in PROMPTS:
                a=m.aggregate_items(items[(model,ds,prompt)]); agg[(model,ds,prompt)]=a
                def rate(x): return x['rate'] if isinstance(x,dict) and 'rate' in x else (x['mean'] if isinstance(x,dict) and 'mean' in x else x)
                corrected.append({'model':model,'dataset':ds,'prompt':prompt,'n':a['n'],'gold_process_n':a['gold_process_n'],
                    'answer_accuracy':rate(a['answer_accuracy']),'strict_format_rate':rate(a['strict_format_rate']),
                    'parse_failure_rate':rate(a['parse_failure_rate']),'expression_valid_rate':rate(a['expression_valid_rate']),
                    'evidence_f1':rate(a['evidence_f1']),'unit_accuracy':rate(a['unit_accuracy']),'expression_accuracy':rate(a['expression_accuracy']),
                    'explicit_plan_coverage':rate(a['explicit_plan_coverage']),'explicit_plan_accuracy':rate(a['explicit_plan_accuracy']),
                    'inferred_task_accuracy':rate(a['inferred_task_accuracy']),'plan_expression_consistency':rate(a['plan_expression_consistency']),
                    'original_process_fidelity':rate(a['original_process_fidelity']),
                    'plan_aware_process_fidelity':rate(a['plan_aware_process_fidelity']),
                    'explicit_plan_full_joint_correct':rate(a['explicit_plan_full_joint_correct']),
                    'original_process_correct_plan_wrong_count':a['original_process_correct_plan_wrong_count'],
                    'plan_action_conflict_rate_all':rate(a['plan_action_conflict_all']),
                    'plan_action_conflict_rate_judgeable':rate(a['plan_action_conflict_judgeable']),
                    'plan_action_judgeable_coverage':rate(a['plan_action_judgeable_coverage']),
                    'plan_coverage':rate(a['plan_coverage']),'evidence_coverage':rate(a['evidence_coverage']),
                    'expression_coverage':rate(a['expression_coverage']),'answer_coverage':rate(a['answer_coverage']),
                    'evidence_expression_answer_coverage':rate(a['evidence_expression_answer_coverage']),
                    'plan_evidence_expression_answer_coverage':rate(a['plan_evidence_expression_answer_coverage']),
                    'empty_expression_rate_lookup':rate(a['empty_expression_rate_lookup']) if a['empty_expression_rate_lookup'] else None,
                    'unnecessary_arithmetic_rate_lookup':rate(a['unnecessary_arithmetic_rate_lookup']) if a['unnecessary_arithmetic_rate_lookup'] else None,
                    'evidence_correct_answer_wrong_rate':rate(a['evidence_correct_answer_wrong_rate']) if a['evidence_correct_answer_wrong_rate'] else None,
                    'plan_correct_evidence_wrong_rate':rate(a['plan_correct_evidence_wrong_rate']) if a['plan_correct_evidence_wrong_rate'] else None})
                cr=m.aggregate_items(items[(model,ds,prompt)]) if False else a
                row={'model':model,'dataset':ds,'prompt':prompt,'n':a['n'],'gold_process_n':a['gold_process_n'],
                     'plan_required':prompt in m.PLAN_REQUIRED,
                     'original_process_fidelity_n':a['original_process_fidelity']['numerator'] if a['original_process_fidelity'] else None,
                     'original_process_fidelity_den':a['original_process_fidelity']['denominator'] if a['original_process_fidelity'] else None,
                     'original_process_fidelity_rate':rate(a['original_process_fidelity']),
                     'plan_aware_process_fidelity_n':a['plan_aware_process_fidelity']['numerator'] if a['plan_aware_process_fidelity'] else None,
                     'plan_aware_process_fidelity_den':a['plan_aware_process_fidelity']['denominator'] if a['plan_aware_process_fidelity'] else None,
                     'plan_aware_process_fidelity_rate':rate(a['plan_aware_process_fidelity']),
                     'explicit_plan_full_joint_n':a['explicit_plan_full_joint_correct']['numerator'] if a['explicit_plan_full_joint_correct'] else None,
                     'explicit_plan_full_joint_den':a['explicit_plan_full_joint_correct']['denominator'] if a['explicit_plan_full_joint_correct'] else None,
                     'explicit_plan_full_joint_rate':rate(a['explicit_plan_full_joint_correct']),
                     'original_process_correct_plan_wrong_count':a['original_process_correct_plan_wrong_count'],
                     'answer_correct_n':a['answer_accuracy']['numerator'],
                     'evidence_correct_n':sum(1 for x in items[(model,ds,prompt)] if x.get('evidence_correct') is True),
                     'evidence_parse_valid_n':a['coverage_sums']['evidence'],
                     'expression_valid_n':a['coverage_sums']['expression'],
                     'strict_format_valid_n':a['strict_format_rate']['numerator'],
                     'na_no_gold_process':a['gold_process_n']==0}
                fidelity_rows.append(row)
                # conflict table
                cats=a['plan_action_category_counts']; cat_rates=a['plan_action_category_rates']
                c={'model':model,'dataset':ds,'prompt':prompt,'n':a['n'],'judgeable_n':a['judgeable_n'],'conflict_n':a['conflict_n'],
                   'conflict_rate_all_n':a['plan_action_conflict_all']['numerator'],'conflict_rate_all_den':a['n'],'conflict_rate_all':a['plan_action_conflict_all']['rate'],
                   'conflict_rate_judgeable_den':a['judgeable_n'],'conflict_rate_judgeable':a['plan_action_conflict_judgeable']['rate'],
                   'judgeable_coverage':a['plan_action_judgeable_coverage']['rate'],
                   'plan_valid_n':sum(1 for x in items[(model,ds,prompt)] if x.get('plan_valid')),
                   'plan_valid_lookup_n':sum(1 for x in items[(model,ds,prompt)] if x.get('plan_valid') and x.get('plan_label')=='lookup'),
                   'plan_valid_calculate_n':sum(1 for x in items[(model,ds,prompt)] if x.get('plan_valid') and x.get('plan_label')=='calculate'),
                   'plan_invalid_n':sum(1 for x in items[(model,ds,prompt)] if x.get('plan_state')=='invalid'),
                   'plan_missing_n':sum(1 for x in items[(model,ds,prompt)] if x.get('plan_state')=='missing'),
                   'expr_valid_empty_n':a['expr_action_counts']['valid_empty'],
                   'expr_valid_arithmetic_n':a['expr_action_counts']['valid_arithmetic'],
                   'expr_single_variable_n':a['expr_action_counts']['valid_single_variable'],
                   'expr_valid_other_n':a['expr_action_counts']['valid_other'],
                   'expr_invalid_n':a['expr_action_counts']['invalid'],'expr_missing_n':a['expr_action_counts']['missing'],
                   'conflict_lookup_valid_arithmetic_n':cats.get('conflict_lookup_valid_arithmetic',0),
                   'conflict_calculate_valid_empty_n':cats.get('conflict_calculate_valid_empty',0),
                   'consistent_lookup_valid_empty_n':cats.get('consistent_lookup_valid_empty',0),
                   'consistent_calculate_valid_arithmetic_n':cats.get('consistent_calculate_valid_arithmetic',0),
                   'single_variable_n':cats.get('single_variable',0),'valid_other_category_n':cats.get('valid_other',0),
                   'invalid_missing_expression_category_n':cats.get('invalid_missing_expression',0),
                   'invalid_missing_plan_category_n':cats.get('invalid_missing_plan',0)}
                conflict_rows.append(c)
    write_csv(OUT/'corrected_metrics.csv',corrected)
    write_csv(OUT/'process_fidelity_audit.csv',fidelity_rows)
    write_csv(OUT/'plan_action_conflicts.csv',conflict_rows)
    # corrected prompt comparison
    by={(r['model'],r['dataset'],r['prompt']):r for r in corrected}
    comparisons=[('D3_vs_P3','P3','D3'),('D3_vs_P2','P2','D3'),('D4_vs_D3','D3','D4'),('D4_vs_P3','P3','D4'),('D3_vs_D2_training_prompt','D2_training_prompt','D3'),('D2_training_prompt_vs_D1_reparse','D1_reparse','D2_training_prompt')]
    metrics_cols=[k for k in corrected[0] if k not in ('model','dataset','prompt','n','gold_process_n')]
    pc_rows=[]; orientation_ok=True
    for model in MODELS:
        for ds in DATASETS:
            for cname,old,new in comparisons:
                ro=by[(model,ds,old)]; rn=by[(model,ds,new)]
                for col in metrics_cols:
                    vo=ro[col]; vn=rn[col]
                    if vo not in (None,'') and vn not in (None,''):
                        diff=float(vn)-float(vo); ok=abs(diff-(float(vn)-float(vo)))<1e-12
                    else:
                        diff=None; ok=True
                    if cname=='D4_vs_D3' and old!='D3': orientation_ok=False
                    pc_rows.append({'model':model,'dataset':ds,'comparison':cname,'metric':col,'old_prompt':old,'new_prompt':new,'value_old':vo,'value_new':vn,'diff_new_minus_old':diff,'orientation_note':'positive means new_prompt higher; D4_vs_D3 is D4-D3'})
    write_csv(OUT/'prompt_comparison_corrected.csv',pc_rows)
    # raw recovery index
    raw_files=[]
    for model in MODELS:
        for ds in DATASETS:
            for prompt in ['D3','D4']:
                p=RP/model/f'{ds}_{prompt}.jsonl'; rows=load(p)
                raw_files.append({'model':model,'dataset':ds,'prompt':prompt,'path':str(p.relative_to(ROOT)),'n':len(rows),'sha256':sha(p),
                                  'has_raw_output':all('raw_output' in r and isinstance(r['raw_output'],str) for r in rows)})
    write_csv(OUT/'raw_recovery_index.csv',raw_files)
    # reproduction check
    def rr(model,ds,prompt):
        return by[(model,ds,prompt)], agg[(model,ds,prompt)]
    d3row,d3a=rr('E10_B','h_full','D3'); d4row,d4a=rr('E10_B','h_full','D4')
    reproduction={
        'E10_B_h_full_D3':{'original_process_fidelity':f"{d3a['original_process_fidelity']['numerator']}/{d3a['original_process_fidelity']['denominator']}",
                           'original_rate':d3a['original_process_fidelity']['rate'],
                           'plan_aware_process_fidelity':f"{d3a['plan_aware_process_fidelity']['numerator']}/{d3a['plan_aware_process_fidelity']['denominator']}",
                           'plan_aware_rate':d3a['plan_aware_process_fidelity']['rate']},
        'E10_B_h_full_D4':{'original_process_fidelity':f"{d4a['original_process_fidelity']['numerator']}/{d4a['original_process_fidelity']['denominator']}",
                           'original_rate':d4a['original_process_fidelity']['rate'],
                           'plan_aware_process_fidelity':f"{d4a['plan_aware_process_fidelity']['numerator']}/{d4a['plan_aware_process_fidelity']['denominator']}",
                           'plan_aware_rate':d4a['plan_aware_process_fidelity']['rate'],
                           'original_process_correct_plan_wrong':d4a['original_process_correct_plan_wrong_count']},
    }
    summary={'schema':'v6_e10_stage3_metric_audit_summary_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
             'n_combos':len(corrected),'raw_recovered_rows':sum(x['n'] for x in raw_files),
             'reproduction':reproduction,'prompt_comparison_orientation_ok':orientation_ok,
             'provenance':provenance}
    (OUT/'audit_data_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'n_combos':len(corrected),'raw_files':len(raw_files),'raw_rows':summary['raw_recovered_rows'],'reproduction':reproduction,'orientation_ok':orientation_ok},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
