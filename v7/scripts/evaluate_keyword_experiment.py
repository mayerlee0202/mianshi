#!/usr/bin/env python3
"""Evaluate 2x2 keyword x language-style controlled lookup experiment (75 parents, models E10-A/E11)."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_experiment'
sys.path.insert(0,str(ROOT/'v7/scripts')); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'v6/scripts'))
import metric_v2 as mv
MODELS=['E10_A','E11']; VARIANTS=['A','B','C','D']; MODEL_NAMES={'E10_A':'E10-A','E11':'E11'}
BOOT_B=10000; SEED=42
EFFECT_METRICS=[
 ('raw_process_coverage','binary'),('parseable_process_coverage','binary'),('strict_format_rate','binary'),
 ('evidence_coverage','binary'),('expression_coverage','binary'),('evidence_f1_all_samples','continuous'),
 ('lookup_empty_expression_accuracy','binary'),
 ('original_process_fidelity','binary'),('semantic_process_fidelity','binary'),('answer_accuracy','binary'),
 ('unit_accuracy','binary'),('evidence_correct_rate','binary')]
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
def rate(n,d): return (n/d if d else None)
def mean(xs):
 xs=[float(x) for x in xs if x is not None]
 return sum(xs)/len(xs) if xs else None

def agg(items):
 n=len(items); raw=[x for x in items if x.get('raw_process_coverage') is True]; pars=[x for x in items if x.get('parseable_process_coverage') is True]
 ev=[x for x in items if x.get('evidence_f1') is not None]; evv=[x for x in ev if x.get('evidence_parse_valid') is True]
 def c(pred): return sum(1 for x in items if pred(x))
 return {
  'n':n,'raw_process_coverage':rate(c(lambda x:x.get('raw_process_coverage') is True),n),
  'parseable_process_coverage':rate(c(lambda x:x.get('parseable_process_coverage') is True),n),
  'strict_format_rate':rate(c(lambda x:x.get('strict_format_valid') is True),n),
  'evidence_coverage':rate(c(lambda x:x.get('evidence_parse_valid') is True),n),
  'expression_coverage':rate(c(lambda x:x.get('expression_valid') is True),n),
  'evidence_f1_all_samples':mean([float(x['evidence_f1']) for x in ev]) if ev else None,
  'evidence_f1_valid_output':mean([float(x['evidence_f1']) for x in evv]) if evv else None,
  'evidence_correct_rate':rate(c(lambda x:x.get('evidence_correct') is True),n),
  'lookup_empty_expression_accuracy':rate(c(lambda x:x.get('expression_semantic_correct') is True),n),
  'original_process_fidelity':rate(c(lambda x:x.get('original_process_fidelity') is True),n),
  'semantic_process_fidelity':rate(c(lambda x:x.get('semantic_process_fidelity') is True),n),
  'answer_accuracy':rate(c(lambda x:x.get('answer_correct') is True),n),
  'unit_accuracy':rate(c(lambda x:x.get('unit_correct') is True),n),
  'avg_output_tokens':mean([x.get('output_tokens') for x in items]),
  'avg_latency_ms':mean([x.get('latency_ms') for x in items]),
  '_raw_process_generated_n':len(raw),'_raw_ev_correct_rate':rate(sum(1 for x in raw if x.get('evidence_correct') is True),len(raw)),
  '_raw_ev_f1_mean':mean([x.get('evidence_f1') for x in raw]),'_raw_answer_acc':rate(sum(1 for x in raw if x.get('answer_correct') is True),len(raw)),
  '_parseable_n':len(pars),'_parseable_ev_correct_rate':rate(sum(1 for x in pars if x.get('evidence_correct') is True),len(pars)),
  '_parseable_ev_f1_mean':mean([x.get('evidence_f1') for x in pars]),'_parseable_answer_acc':rate(sum(1 for x in pars if x.get('answer_correct') is True),len(pars)),
 }

def item_val(x,metric):
 if metric=='raw_process_coverage': return float(bool(x.get('raw_process_coverage')))
 if metric=='parseable_process_coverage': return float(bool(x.get('parseable_process_coverage')))
 if metric=='strict_format_rate': return float(bool(x.get('strict_format_valid')))
 if metric=='evidence_coverage': return float(bool(x.get('evidence_parse_valid')))
 if metric=='expression_coverage': return float(bool(x.get('expression_valid')))
 if metric=='evidence_f1_all_samples': return (float(x['evidence_f1']) if x.get('evidence_f1') is not None else 0.0)
 if metric=='evidence_f1_valid_output': return (float(x['evidence_f1']) if x.get('evidence_parse_valid') and x.get('evidence_f1') is not None else None)
 if metric=='lookup_empty_expression_accuracy': return float(bool(x.get('expression_semantic_correct')))
 if metric=='original_process_fidelity': return (float(bool(x['original_process_fidelity'])) if x.get('original_process_fidelity') is not None else None)
 if metric=='semantic_process_fidelity': return (float(bool(x['semantic_process_fidelity'])) if x.get('semantic_process_fidelity') is not None else None)
 if metric=='answer_accuracy': return float(bool(x.get('answer_correct')))
 if metric=='unit_accuracy': return float(bool(x.get('unit_correct')))
 if metric=='evidence_correct_rate': return float(bool(x.get('evidence_correct')))
 raise KeyError(metric)

def boot(diffs, parents, B=BOOT_B, seed=SEED):
 diffs=np.asarray(diffs,dtype=float); cl=defaultdict(list)
 for i,p in enumerate(parents): cl[p].append(i)
 clusters=list(cl.values()); k=len(clusters)
 sums=np.array([diffs[idx].sum() for idx in clusters]); ns=np.array([len(idx) for idx in clusters])
 rng=np.random.default_rng(seed); draws=rng.integers(0,k,size=(B,k))
 vals=sums[draws].sum(axis=1)/ns[draws].sum(axis=1)
 est=float(diffs.mean()); lo=float(np.percentile(vals,2.5)); hi=float(np.percentile(vals,97.5))
 p=float(min(1.0,2*min(np.mean(vals<=0),np.mean(vals>=0))))
 return est,lo,hi,p

def mcnemar(a,b):
 a=np.asarray(a,dtype=bool); b=np.asarray(b,dtype=bool)
 corr=int(np.sum((~a)&b)); deg=int(np.sum(a&(~b))); disc=corr+deg
 p=float(binomtest(corr,disc,0.5,alternative='two-sided').pvalue) if disc else 1.0
 stat=float((abs(corr-deg)-1)**2/disc) if disc else 0.0
 return corr,deg,p,stat

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 qs=loadl(OUT/'questions_300.jsonl'); qby={q['experiment_id']:q for q in qs}
 freeze=json.loads((OUT/'manifest_freeze.json').read_text())
 pred_paths={'E10_A':ROOT/'v7/runs/e11_keyword_eval/e10a_direct','E11':ROOT/'v7/runs/e11_keyword_eval/e11_direct'}
 raw_by={}; checks={}
 for model in MODELS:
  d=pred_paths[model]; preds={p['id']:p for p in loadl(d/'predictions.jsonl')}; rc=json.loads((d/'run_config.json').read_text())
  checks[model]={'n300':len(preds)==300 and set(preds)==set(qby),'no_errors_trunc':all(p.get('error') in (None,'') and p.get('truncated') is False and str(p.get('raw_output') or '').strip() for p in preds.values()),
                 'config_ok':rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and rc.get('attn_implementation')=='sdpa' and rc.get('image_max_pixels')==16777216 and rc.get('image_min_pixels')==65536 and rc.get('record_prompt') is True and rc.get('manifest_sha256')==freeze['files']['questions_300_sha256'],
                 'adapter_ok':rc.get('adapter_sha256')==sha(ROOT/('v6/runs/full_e10_a_s42/checkpoint-432' if model=='E10_A' else 'v7/runs/full_e11_a_s42/checkpoint-432')/'adapter_model.safetensors')}
  raw_by[model]=preds
 if not all(all(v.values()) for v in checks.values()): raise AssertionError(checks)
 # score and save
 scored={}
 for model in MODELS:
  scored[model]={}
  rows=[]
  for q in qs:
   p=raw_by[model][q['experiment_id']]; raw=p.get('raw_output') or ''
   rec={'id':q['experiment_id'],'question':q['question'],'answer':q['gold_answer'],'evidence':q['gold_evidence'],'expression':q['gold_expression'],'_task_label':'lookup'}
   s=mv.score_raw_v2(rec,raw,'D2_training_prompt')
   row={'model':model,'model_name':MODEL_NAMES[model],'experiment_id':q['experiment_id'],'pair_id':q['pair_id'],'original_id':q['original_id'],
        'parent_chart_id':q['parent_chart_id'],'image':q['image'],'category':q['category'],'series':q['series'],'gold_answer':q['gold_answer'],
        'gold_evidence':q['gold_evidence'],'variant':q['variant'],'style':q['style'],'keyword_present':q['keyword_present'],
        'question':q['question'],'raw_output':raw,'output_tokens':p.get('output_tokens'),'latency_ms':p.get('latency_ms'),
        'source_kind':'fresh_direct','adapter_sha256':json.loads((pred_paths[model]/'run_config.json').read_text()).get('adapter_sha256'),**s}
   rows.append(row); scored[model][q['experiment_id']]=row
  write_jsonl(OUT/'predictions'/f'{model}.jsonl',rows)
 # metrics by model x variant
 mv_rows=[]; cond_rows=[]
 for model in MODELS:
  for v in VARIANTS:
   items=[scored[model][q['experiment_id']] for q in qs if q['variant']==v]
   a=agg(items); row={'model':model,'variant':v,'style':items[0]['style'],'keyword_present':items[0]['keyword_present'],'n':a['n']}
   row.update({k:round(val,6) if isinstance(val,float) else val for k,val in a.items() if k not in ('n','_raw_process_generated_n','_raw_ev_correct_rate','_raw_ev_f1_mean','_raw_answer_acc','_parseable_n','_parseable_ev_correct_rate','_parseable_ev_f1_mean','_parseable_answer_acc')})
   mv_rows.append(row)
   cond_rows.append({'model':model,'variant':v,'style':items[0]['style'],'keyword_present':items[0]['keyword_present'],'n_total':a['n'],
                     'n_raw_process_generated':a['_raw_process_generated_n'],'raw_process_evidence_correct_rate':a['_raw_ev_correct_rate'],
                     'raw_process_mean_evidence_f1':a['_raw_ev_f1_mean'],'raw_process_answer_accuracy':a['_raw_answer_acc'],
                     'n_parseable_process':a['_parseable_n'],'parseable_process_evidence_correct_rate':a['_parseable_ev_correct_rate'],
                     'parseable_process_mean_evidence_f1':a['_parseable_ev_f1_mean'],'parseable_process_answer_accuracy':a['_parseable_answer_acc']})
 write_csv(OUT/'metrics_by_variant.csv',mv_rows)
 write_csv(OUT/'conditional_evidence.csv',cond_rows)
 # effect construction
 summary_rows=[]; contrast_rows=[]
 parent_order=[q['pair_id'] for q in qs if q['variant']=='A']
 for model in MODELS:
  for metric,mtype in EFFECT_METRICS:
   vals={v:{} for v in VARIANTS}
   for q in qs:
    v=q['variant']; val=item_val(scored[model][q['experiment_id']],metric)
    if val is not None: vals[v][q['pair_id']]=val
   parents=[pid for pid in parent_order if all(pid in vals[v] for v in VARIANTS)]
   if not parents: continue
   A=np.array([vals['A'][p] for p in parents]); B=np.array([vals['B'][p] for p in parents]); C=np.array([vals['C'][p] for p in parents]); D=np.array([vals['D'][p] for p in parents])
   means={'A':float(A.mean()),'B':float(B.mean()),'C':float(C.mean()),'D':float(D.mean())}
   contrasts=[('A_minus_B',A-B,True,'keyword effect in synthetic style (A-B)'),('D_minus_C',D-C,True,'keyword effect in natural style (D-C)'),
              ('C_minus_B',C-B,True,'style effect without keyword (C-B)'),('D_minus_A',D-A,True,'style effect with keyword (D-A)'),
              ('keyword_main',(A+D-B-C)/2,False,'average keyword main effect (A+D-B-C)/2'),('style_main',(C+D-A-B)/2,False,'average style main effect (C+D-A-B)/2'),
              ('interaction',(D-C)-(A-B),False,'style x keyword interaction (D-C)-(A-B); positive = larger keyword effect in natural style')]
   for cname,diffs,is_pair,desc in contrasts:
    est,lo,hi,pboot=boot(diffs,parents)
    row={'model':model,'metric':metric,'metric_type':mtype,'contrast':cname,'estimate':est,'ci95_low':lo,'ci95_high':hi,'bootstrap_p_two_sided':pboot,
         'n_pairs':len(parents),'description':desc,'A':means['A'],'B':means['B'],'C':means['C'],'D':means['D']}
    if mtype=='binary' and is_pair:
     if cname=='A_minus_B': corr,deg,p,stat=mcnemar(A,B)
     elif cname=='D_minus_C': corr,deg,p,stat=mcnemar(D,C)
     elif cname=='C_minus_B': corr,deg,p,stat=mcnemar(C,B)
     elif cname=='D_minus_A': corr,deg,p,stat=mcnemar(D,A)
     row.update({'mcnemar_corrected':corr,'mcnemar_degraded':deg,'mcnemar_p_exact':p,'mcnemar_statistic':stat})
    else:
     row.update({'mcnemar_corrected':None,'mcnemar_degraded':None,'mcnemar_p_exact':None,'mcnemar_statistic':None})
    contrast_rows.append(row)
   summary_rows.append({'model':model,'metric':metric,'metric_type':mtype,**{f'value_{v}':means[v] for v in VARIANTS},
                        'A_minus_B':means['A']-means['B'],'D_minus_C':means['D']-means['C'],'C_minus_B':means['C']-means['B'],
                        'D_minus_A':means['D']-means['A'],'keyword_main':(means['A']+means['D']-means['B']-means['C'])/2,
                        'style_main':(means['C']+means['D']-means['A']-means['B'])/2,'interaction':(means['D']-means['C'])-(means['A']-means['B'])})
 write_csv(OUT/'contrasts.csv',contrast_rows)
 write_csv(OUT/'keyword_2x2_summary.csv',summary_rows)
 # manifest/report summary
 files={'questions_300.jsonl':sha(OUT/'questions_300.jsonl'),'metrics_by_variant.csv':sha(OUT/'metrics_by_variant.csv'),
        'conditional_evidence.csv':sha(OUT/'conditional_evidence.csv'),'contrasts.csv':sha(OUT/'contrasts.csv'),'keyword_2x2_summary.csv':sha(OUT/'keyword_2x2_summary.csv')}
 for model in MODELS: files[f'predictions/{model}.jsonl']=sha(OUT/'predictions'/f'{model}.jsonl')
 manifest={'schema':'v7_keyword_experiment_manifest_v1','generated_at':datetime.now().isoformat(timespec='seconds'),'status':'keyword_experiment_complete',
           'n_parents':75,'n_variants_per_parent':4,'n_questions_per_model':300,'n_prediction_records':600,'models':['E10_A','E11'],
           'protocol':freeze['protocol'],'variants':freeze['variants'],'templates':freeze['templates'],'checks':checks,
           'source_manifest_sha256':sha(OUT/'manifest_freeze.json'),'output_sha256':files,
           'boundary':{'no_training':True,'no_final_test_or_holdout_access':True,'only_75_lookup_parents':True,'all_same_image_gold':True}}
 (OUT/'evaluation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'checks':checks,'metrics_rows':len(mv_rows),'contrast_rows':len(contrast_rows),'summary':summary_rows},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
