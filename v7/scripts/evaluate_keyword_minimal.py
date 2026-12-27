#!/usr/bin/env python3
"""Minimal keyword intervention: delete only word 'series' from A and D, keep all other chars (incl. 'the')."""
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_minimal'; OLD=ROOT/'v7/reports/e11_keyword_experiment'
sys.path.insert(0,str(ROOT/'v7/scripts')); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'v6/scripts'))
import metric_v2 as mv
MODELS=['E10_A','E11']; CONDITIONS=['A','A_minus_series','D','D_minus_series']; SEED=42; B=10000
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def write_jsonl(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf-8') as f:
  for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
def write_csv(p,rows,fields=None):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not rows: p.write_text(''); return
 if fields is None:
  fields=[]
  for r in rows:
   for k in r:
    if k not in fields: fields.append(k)
 with open(p,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader()
  for r in rows:
   w.writerow({k:('|'.join(r[k]) if isinstance(r.get(k),list) else (json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),dict) else r.get(k))) for k in fields})
def rate(n,d): return n/d if d else None
def mean(xs):
 xs=[float(x) for x in xs if x is not None]; return sum(xs)/len(xs) if xs else None
def agg(items):
 n=len(items); ev=[x for x in items if x.get('evidence_f1') is not None]; evv=[x for x in ev if x.get('evidence_parse_valid') is True]
 raw=[x for x in items if x.get('raw_process_coverage') is True]; pars=[x for x in items if x.get('parseable_process_coverage') is True]
 return {'n':n,'raw_process_coverage':rate(sum(1 for x in items if x.get('raw_process_coverage') is True),n),
         'parseable_process_coverage':rate(sum(1 for x in items if x.get('parseable_process_coverage') is True),n),
         'strict_format_rate':rate(sum(1 for x in items if x.get('strict_format_valid') is True),n),
         'evidence_f1_all_samples':mean([x['evidence_f1'] for x in ev]) if ev else None,
         'evidence_f1_valid_output':mean([x['evidence_f1'] for x in evv]) if evv else None,
         'evidence_correct_rate':rate(sum(1 for x in items if x.get('evidence_correct') is True),n),
         'semantic_process_fidelity':rate(sum(1 for x in items if x.get('semantic_process_fidelity') is True),n),
         'answer_accuracy':rate(sum(1 for x in items if x.get('answer_correct') is True),n),
         'lookup_empty_expression_accuracy':rate(sum(1 for x in items if x.get('expression_semantic_correct') is True),n),
         'n_raw_process':len(raw),'raw_evidence_correct_rate':( (sum(1 for x in raw if x.get('evidence_correct') is True)/len(raw)) if raw else None),
         'raw_answer_accuracy':((sum(1 for x in raw if x.get('answer_correct') is True)/len(raw)) if raw else None),
         'n_parseable_process':len(pars),'parseable_evidence_correct_rate':((sum(1 for x in pars if x.get('evidence_correct') is True)/len(pars)) if pars else None),
         'parseable_answer_accuracy':((sum(1 for x in pars if x.get('answer_correct') is True)/len(pars)) if pars else None)}
def itemv(x,m):
 if m=='raw_process_coverage': return float(bool(x.get('raw_process_coverage')))
 if m=='parseable_process_coverage': return float(bool(x.get('parseable_process_coverage')))
 if m=='strict_format_rate': return float(bool(x.get('strict_format_valid')))
 if m=='evidence_f1_all_samples': return float(x.get('evidence_f1') or 0.0)
 if m=='evidence_correct_rate': return float(bool(x.get('evidence_correct')))
 if m=='semantic_process_fidelity': return float(bool(x.get('semantic_process_fidelity')))
 if m=='answer_accuracy': return float(bool(x.get('answer_correct')))
 raise KeyError(m)
def boot(diffs,parents,B=B,seed=SEED):
 d=np.asarray(diffs,float); cl=defaultdict(list)
 for i,p in enumerate(parents): cl[p].append(i)
 clusters=list(cl.values()); k=len(clusters); rng=np.random.default_rng(seed); draws=rng.integers(0,k,size=(B,k))
 sums=np.array([d[idx].sum() for idx in clusters]); ns=np.array([len(idx) for idx in clusters]); vals=sums[draws].sum(1)/ns[draws].sum(1)
 return float(d.mean()),float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5)),float(min(1,2*min(np.mean(vals<=0),np.mean(vals>=0))))
def mcnemar(a,b):
 a=np.asarray(a,bool); b=np.asarray(b,bool); corr=int(np.sum((~a)&b)); deg=int(np.sum(a&(~b))); disc=corr+deg
 p=float(binomtest(corr,disc,0.5,alternative='two-sided').pvalue) if disc else 1.0
 return corr,deg,p
def main():
 qs=loadl(OUT/'questions_150.jsonl'); mf=json.loads((OUT/'manifest_freeze.json').read_text())
 old_qs={ (q['pair_id'],q['variant']):q for q in loadl(OLD/'questions_300.jsonl') if q['variant'] in ('A','D')}
 # reuse A,D baseline predictions from keyword experiment
 old={}
 for model in MODELS:
  old[model]={}
  for r in loadl(OLD/'predictions'/f'{model}.jsonl'):
   if r['variant'] in ('A','D'): old[model][(r['pair_id'],r['variant'])]=r
 new={}; checks={}
 for model,sub in [('E10_A','e10a'),('E11','e11')]:
  raw={p['id']:p for p in loadl(ROOT/f'v7/runs/e11_keyword_minimal_eval/{sub}/predictions.jsonl')}
  rc=json.loads((ROOT/f'v7/runs/e11_keyword_minimal_eval/{sub}/run_config.json').read_text())
  adapter='v6/runs/full_e10_a_s42/checkpoint-432' if model=='E10_A' else 'v7/runs/full_e11_a_s42/checkpoint-432'
  checks[model]={'n150':len(raw)==150 and set(raw)=={q['id'] for q in qs},'errors':all(p.get('error') in (None,'') and p.get('truncated') is False and str(p.get('raw_output') or '').strip() for p in raw.values()),
                 'config':rc.get('adapter_sha256')==sha(ROOT/adapter/'adapter_model.safetensors') and rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and rc.get('attn_implementation')=='sdpa' and rc.get('record_prompt') is True and rc.get('manifest_sha256')==mf['new_questions']['sha256']}
  assert all(checks[model].values()),checks[model]
  new[model]=raw
 if not all(all(v.values()) for v in checks.values()): raise SystemExit(1)
 scored={m:{} for m in MODELS}; pred_out={m:[] for m in MODELS}
 for model in MODELS:
  for pid in sorted({q['pair_id'] for q in qs}):
   for cond in CONDITIONS:
    if cond in ('A','D'):
     r=old[model][(pid,cond)]; oq=old_qs[(pid,cond)]; raw=r['raw_output']; qtxt=oq['question']; ans=oq['gold_answer']; ev=oq['gold_evidence']; expr=oq['gold_expression']; base_id=r['pair_id']
     source_kind='reused_from_keyword_experiment'; variant_meta=cond; style='synthetic' if cond=='A' else 'natural'; kw=True
    else:
     q=next(x for x in qs if x['pair_id']==pid and x['variant']==cond)
     r=new[model][q['id']]; raw=r.get('raw_output') or ''; qtxt=q['question']; ans=q['gold_answer']; ev=q['gold_evidence']; expr=q['gold_expression']
     source_kind='fresh_minimal'; variant_meta=cond; style=q['style']; kw=False
    question=qtxt if cond in ('A','D') else q['question']
    rec={'id':f'{pid}:{cond}','question':question,'answer':ans,'evidence':ev,'expression':expr,'_task_label':'lookup'}
    s=mv.score_raw_v2(rec,raw,'D2_training_prompt')
    item={'model':model,'pair_id':pid,'condition':cond,'style':style,'keyword_present':kw,'question':question,'raw_output':raw,'gold_answer':ans,'gold_evidence':ev,'gold_expression':expr,'image':ev and None,'source_kind':source_kind,**s}
    scored[model][f'{pid}:{cond}']=item; pred_out[model].append(item)
  write_jsonl(OUT/'predictions'/f'{model}.jsonl',pred_out[model])
 # metrics table
 mrows=[]
 for model in MODELS:
  for cond in CONDITIONS:
   items=[scored[model][f'{pid}:{cond}'] for pid in sorted({q['pair_id'] for q in qs})]
   a=agg(items); row={'model':model,'condition':cond,**a}; mrows.append(row)
 write_csv(OUT/'metrics_by_condition.csv',mrows)
 # contrasts A vs A_minus, D vs D_minus; also style A vs D maybe
 mets=['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity','evidence_correct_rate','answer_accuracy','strict_format_rate']
 crows=[]
 for model in MODELS:
  pids=sorted({q['pair_id'] for q in qs})
  for metric in mets:
   arr={c:np.array([itemv(scored[model][f'{pid}:{c}'],metric) for pid in pids]) for c in CONDITIONS}
   for cname,left,right in [('A_minus_Aminus', 'A','A_minus_series'),('D_minus_Dminus','D','D_minus_series'),('D_minus_A_style_withkw','D','A'),('Dminus_minus_Aminus_style_nokw','D_minus_series','A_minus_series')]:
    diff=arr[left]-arr[right]; est,lo,hi,pb=boot(diff,[next(q['parent_chart_id'] for q in qs if q['pair_id']==pid) for pid in pids])
    row={'model':model,'metric':metric,'contrast':cname,'left':left,'right':right,'left_value':float(arr[left].mean()),'right_value':float(arr[right].mean()),'estimate_left_minus_right':est,'ci95_low':lo,'ci95_high':hi,'bootstrap_p_two_sided':pb}
    if metric!='evidence_f1_all_samples':
     corr,deg,pm=mcnemar(arr[left],arr[right]); row.update({'mcnemar_corrected':corr,'mcnemar_degraded':deg,'mcnemar_p_exact':pm})
    else: row.update({'mcnemar_corrected':None,'mcnemar_degraded':None,'mcnemar_p_exact':None})
    crows.append(row)
 write_csv(OUT/'contrasts_minimal.csv',crows)
 # conditional evidence table
 eqrows=[]
 for r in mrows:
  eqrows.append({'model':r['model'],'condition':r['condition'],'n_total':r['n'],'n_raw_process':r['n_raw_process'],'raw_evidence_correct_rate':r['raw_evidence_correct_rate'],'raw_answer_accuracy':r['raw_answer_accuracy'],'n_parseable_process':r['n_parseable_process'],'parseable_evidence_correct_rate':r['parseable_evidence_correct_rate'],'parseable_answer_accuracy':r['parseable_answer_accuracy']})
 write_csv(OUT/'conditional_evidence_minimal.csv',eqrows)
 # manifest
 files={n:sha(OUT/n) for n in ['metrics_by_condition.csv','contrasts_minimal.csv','conditional_evidence_minimal.csv']}
 for model in MODELS: files[f'predictions/{model}.jsonl']=sha(OUT/'predictions'/f'{model}.jsonl')
 manifest={'schema':'v7_keyword_minimal_eval_manifest_v1','generated_at':datetime.now().isoformat(timespec='seconds'),'status':'keyword_minimal_experiment_complete','n_parents':75,'n_conditions':4,'n_new_questions':150,'n_new_prediction_records':300,'n_reused_prediction_records':300,'total_scored_records':600,'models':MODELS,'checks':checks,'manifest_freeze_sha256':sha(OUT/'manifest_freeze.json'),'output_sha256':files}
 (OUT/'evaluation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'checks':checks,'metrics':[{k:r[k] for k in ['model','condition','n','raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity','answer_accuracy']} for r in mrows],
  'contrasts':[{k:r[k] for k in ['model','metric','contrast','left_value','right_value','estimate_left_minus_right','ci95_low','ci95_high','mcnemar_p_exact']} for r in crows if r['metric'] in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity'] ]},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
