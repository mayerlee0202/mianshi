#!/usr/bin/env python3
"""Independent checks for E10 Stage-2 diagnostics key counts and metrics."""
import csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); V6=ROOT/'v6'; OUT=V6/'reports/e10_stage2_diagnostics'; S1=V6/'reports/e10_stage1_eval'
sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(V6/'scripts')); sys.path.insert(0,str(ROOT/'v5/d6'))
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, parse_bare_answer, norm_expr
from execution_policy import resolve_final_answer
import evaluate_e10 as ev
def load_jsonl(p): return [json.loads(l) for l in open(p) if l.strip()]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def mean(vs):
    vs=[v for v in vs if v is not None]
    return sum(vs)/len(vs) if vs else None
def load_recs(ds):
    if ds=='h_lookup':
        rows=load_jsonl(V6/'manifests/h_lookup.jsonl')
        for r in rows: r['_task_label']='lookup'
        return rows
    if ds=='h_full':
        rows=load_jsonl(ROOT/'v4/data/h_full_300.jsonl')
        for r in rows: r['_task_label']='calculate'
        return rows
    rows=load_jsonl(ROOT/'data/processed/dev_300/dev_300.jsonl')
    lab={r['id']:r for r in load_jsonl(V6/'manifests/dev300_task_types.jsonl')}
    for r in rows:
        l=lab[r['id']]; r['_task_label']={'lookup':'lookup','arithmetic':'calculate'}.get(l['task_type_prelabel']); r['_task_prelabel']=l['task_type_prelabel']
    return rows
def raw_for(model,ds,prompt,recs):
    if prompt in ('D1_reparse','D2_training_prompt','P2','P3'):
        mp={'D1_reparse':'direct','D2_training_prompt':'direct','P2':'p2','P3':'p3'}[prompt]
        return {r['id']:r for r in load_jsonl(S1/'predictions'/model/f'{ds}_{mp}.jsonl')}
    prefix={'E9':'e9','E10_A':'e10a','E10_B':'e10b'}[model]
    rows=load_jsonl(V6/f'runs/e10_stage2_eval/{prefix}_{prompt}/predictions.jsonl')
    ids={r['id'] for r in recs}
    return {r['id']:r for r in rows if r['id'] in ids}
def plan_counts(rows):
    c=Counter()
    for r in rows:
        p=ev.parse_plan_state(r.get('raw_output') or '')
        c[p['label'] if p['state']=='valid' else p['state']]+=1
    return c
def strict_ok(raw, prompt):
    proto='p2' if prompt in ('D1_reparse','D2_training_prompt','P2') else 'p3'
    return ev.strict_format_check(raw,protocol=proto)[0]
def main():
    prep=json.loads((OUT/'manifest_prep.json').read_text()); manifest=json.loads((OUT/'diagnostics_manifest.json').read_text())
    metrics=list(csv.DictReader(open(OUT/'metrics.csv'))); metrics_by={(r['model'],r['dataset'],r['prompt']):r for r in metrics}
    errors=[]; checks={}
    def chk(k,cond):
        checks[k]=bool(cond)
        if not cond: errors.append(k)
    chk('d2_training_instruction_equals_direct', prep['d2_training_instruction_check']['equals_direct'])
    chk('metrics_rows_54', len(metrics)==54)
    datasets=['dev300','h_full','h_lookup']; models=['E9','E10_A','E10_B']; prompts=['D1_reparse','D2_training_prompt','P2','P3','D3','D4']
    recs={ds:load_recs(ds) for ds in datasets}
    raw={}
    # prompt exactness & count & IDs for D3/D4
    for model in models:
        for ds in datasets:
            for prompt in prompts:
                byid=raw_for(model,ds,prompt,recs[ds]); raw[(model,ds,prompt)]=byid
                chk(f'{model}|{ds}|{prompt}|n',len(byid)==len(recs[ds]))
                if prompt in ('D3','D4'):
                    # verify enriched prediction rows preserve raw output and count
                    ep=OUT/'predictions'/prompt/model/f'{ds}.jsonl'
                    chk(f'{model}|{ds}|{prompt}|enriched_exists',ep.exists() and len(load_jsonl(ep))==len(recs[ds]))
                    # verify combined job count and prompt exactness against manifest
                    prefix={'E9':'e9','E10_A':'e10a','E10_B':'e10b'}[model]
                    runp=V6/f'runs/e10_stage2_eval/{prefix}_{prompt}'
                    chk(f'{model}|{prompt}|run_predictions_750', len(load_jsonl(runp/'predictions.jsonl'))==750)
                    man={r['id']:r for r in load_jsonl(OUT/'manifests'/f'{ds}_{prompt}.jsonl')}
                    tmpl=prep['prompts'][prompt]['template']
                    chk(f'{model}|{ds}|{prompt}|prompt_exact', all(man[r['id']]['prompt']==tmpl.replace('{question}',str(r['question'])) for r in recs[ds]))
    # Independent recompute of key metrics from raw
    for model in models:
        for ds in datasets:
            truth={r['id']:r['_task_label'] for r in recs[ds]}; recmap={r['id']:r for r in recs[ds]}
            for prompt in prompts:
                byid=raw[(model,ds,prompt)]; items=[]
                for r in recs[ds]:
                    pred=byid[r['id']]; rawtxt=pred.get('raw_output') or ''
                    m=evaluate(rawtxt,r,prompt='P0' if prompt in ('D1_reparse','D2_training_prompt') else 'P2')
                    ans=bool(m['content_answer_accuracy']); st=strict_ok(rawtxt,prompt)
                    p=ev.parse_plan_state(rawtxt); x=ev.parse_expression_state(rawtxt)
                    evtag=get_tag(rawtxt,'evidence')
                    try:
                        pe=parse_evidence(evtag,allow_empty=False) if evtag is not None else []
                        ev_valid=bool(pe)
                    except Exception:
                        pe=[]; ev_valid=False
                    gold_ev=r.get('evidence') or []
                    f1=None; evc=None
                    if gold_ev:
                        if prompt in ('D1_reparse','D2_training_prompt') and evtag is None:
                            f1=0.0; evc=False
                        else:
                            try: f1=float(evidence_f1(pe,gold_ev)['f1']) if ev_valid else 0.0
                            except Exception: f1=0.0
                            evc=bool(f1 is not None and f1>=1-1e-9)
                    plan_valid=p['state']=='valid'; plan_label=p['label'] if plan_valid else None
                    expr_valid=x['state'] not in ('missing','invalid')
                    empty=(x['state']=='valid_empty'); unnec=(x['state']=='valid_arithmetic')
                    expr_exact=None
                    if 'expression' in r:
                        expr_exact=bool(x['tag_present'] and expr_valid and norm_expr(x['expr_text'])==norm_expr(r.get('expression')))
                    # fidelity (same definition as stage2; strict uses p2 optional for direct/P2, p3 for P3/D3/D4)
                    pf=None
                    if gold_ev and truth[r['id']] in ('lookup','calculate'):
                        if truth[r['id']]=='lookup': pf=bool(ans and evc is True and empty and st)
                        else: pf=bool(ans and evc is True and expr_exact is True and st)
                    items.append({'answer':ans,'strict':st,'plan_valid':plan_valid,'plan_label':plan_label,'expr_valid':expr_valid,'empty':empty,'unnec':unnec,'ev_correct':evc,'f1':f1,'pf':pf,'plan_present':p['tag_present'],'task':truth[r['id']]})
                mrow=metrics_by[(model,ds,prompt)]
                def getrate(field): return float(mrow[field]) if mrow[field] not in ('',None) else None
                ans_rate=sum(x['answer'] for x in items)/len(items)
                chk(f'{model}|{ds}|{prompt}|answer_accuracy', abs(ans_rate-getrate('answer_accuracy'))<1e-9)
                strict_rate=sum(x['strict'] for x in items)/len(items)
                chk(f'{model}|{ds}|{prompt}|strict_format_rate', abs(strict_rate-getrate('strict_format_rate'))<1e-9)
                pv=sum(1 for x in items if x['plan_valid'])/len(items)
                chk(f'{model}|{ds}|{prompt}|explicit_plan_coverage', abs(pv-getrate('explicit_plan_coverage'))<1e-9)
                pcorr=sum(1 for x in items if x['plan_valid'] and x['task'] in ('lookup','calculate') and x['plan_label']==x['task'])/len(items)
                chk(f'{model}|{ds}|{prompt}|explicit_plan_accuracy', abs(pcorr-getrate('explicit_plan_accuracy'))<1e-9)
                pfs=[x['pf'] for x in items if x['pf'] is not None]
                pfr=sum(pfs)/len(pfs) if pfs else None
                cr = getrate('process_fidelity_rate')
                chk(f'{model}|{ds}|{prompt}|process_fidelity_rate', (pfr is None and cr is None) or (pfr is not None and cr is not None and abs(pfr-cr) < 1e-9))
                lookup=[x for x in items if x['task']=='lookup']
                if lookup:
                    chk(f'{model}|{ds}|{prompt}|unnecessary_arithmetic_rate', abs(sum(x['unnec'] for x in lookup)/len(lookup)-getrate('unnecessary_arithmetic_rate'))<1e-9)
                    chk(f'{model}|{ds}|{prompt}|empty_expression_rate', abs(sum(x['empty'] for x in lookup)/len(lookup)-getrate('empty_expression_rate'))<1e-9)
                # strict format for user E10A Hlookup P2 fidelity count
                if model=='E10_A' and ds=='h_lookup' and prompt=='P2':
                    cnt=sum(1 for x in items if x['pf'] is True)
                    chk('E10A_hlookup_P2_process_fidelity_63', cnt==63)
    # Verify user-observed Direct plan counts and P3 E10B all lookup
    expected_direct={
        ('E10_B','h_full'): {'calculate':299,'missing':1},
        ('E10_B','h_lookup'): {'lookup':149,'missing':1},
        ('E10_B','dev300'): {'calculate':2,'missing':298},
    }
    for (model,ds),exp in expected_direct.items():
        pc=dict(plan_counts(list(raw[(model,ds,'D1_reparse')].values())))
        chk(f'user_direct_plan_{model}_{ds}',pc==exp)
    p3b=Counter()
    for ds in datasets:
        p3b.update(plan_counts(list(raw[('E10_B',ds,'P3')].values())))
    chk('user_E10B_P3_all_750_lookup', p3b.get('lookup',0)==750 and sum(p3b.values())==750)
    # Verify dev300 P2 human/augmented splits
    expected_split={('E9','human'):34,('E9','augmented'):14,('E10_A','human'):52,('E10_A','augmented'):96,('E10_B','human'):43,('E10_B','augmented'):70}
    for (model,src),num in expected_split.items():
        rows=[r for r in load_jsonl(S1/'predictions'/model/'dev300_p2.jsonl') if r.get('source')==src]
        c=sum(1 for r in rows if r['answer_accuracy'])
        chk(f'user_dev300_source_{model}_{src}',c==num and len(rows)==150)
    # D2 reparse identical to Direct
    for model in models:
        for ds in datasets:
            r1=raw[(model,ds,'D1_reparse')]; r2=raw[(model,ds,'D2_training_prompt')]
            chk(f'{model}|{ds}|D2_equals_D1_raw', all((r1[i].get('raw_output') or '')==(r2[i].get('raw_output') or '') for i in r1))
    # outputs exist
    for f in ['metrics.csv','plan_distribution.csv','process_fidelity.csv','d1_direct_reparse.csv','d5_coverage.csv','prompt_comparison.csv','diagnostics_manifest.json']:
        chk('output_'+f,(OUT/f).exists() and (OUT/f).stat().st_size>0)
    result={'schema':'v6_e10_stage2_independent_recheck_v1','all_pass':len(errors)==0,'n_checks':len(checks),'failed_checks':[k for k,v in checks.items() if not v],'errors':errors,'metrics_rows':len(metrics),
            'd1_direct_plan_counts':{f'{m}|{d}':dict(plan_counts(list(raw[(m,d,"D1_reparse")].values()))) for m in models for d in datasets},
            'checks':checks}
    (OUT/'independent_recheck.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['all_pass','n_checks','failed_checks','errors','metrics_rows']},ensure_ascii=False,indent=2))
    if not result['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()
