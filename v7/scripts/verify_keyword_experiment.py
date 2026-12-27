#!/usr/bin/env python3
"""Independent recheck for keyword 2x2 experiment (600 predictions, reparse, metrics/effects)."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_experiment'
sys.path.insert(0,str(ROOT/'v7/scripts')); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'v6/scripts'))
import metric_v2 as mv
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def approx(a,b,tol=2e-5):
 if a in (None,'') and b in (None,''): return True
 if a in (None,'') or b in (None,''): return False
 try: return abs(float(a)-float(b))<=tol
 except Exception: return str(a)==str(b)
def agg(items):
 n=len(items)
 def rate(k): return (sum(1 for x in items if x.get(k) is True)/n if n else None)
 ev=[x for x in items if x.get('evidence_f1') is not None]; evv=[x for x in ev if x.get('evidence_parse_valid') is True]
 raw=[x for x in items if x.get('raw_process_coverage') is True]; pars=[x for x in items if x.get('parseable_process_coverage') is True]
 return {'raw_process_coverage':rate('raw_process_coverage'),'parseable_process_coverage':rate('parseable_process_coverage'),'strict_format_rate':rate('strict_format_valid'),
         'evidence_f1_all_samples':(sum(float(x['evidence_f1']) for x in ev)/len(ev) if ev else None),'evidence_f1_valid_output':(sum(float(x['evidence_f1']) for x in evv)/len(evv) if evv else None),
         'evidence_correct_rate':rate('evidence_correct'),'semantic_process_fidelity':rate('semantic_process_fidelity'),'answer_accuracy':rate('answer_correct'),'unit_accuracy':rate('unit_correct'),
         'lookup_empty_expression_accuracy':rate('expression_semantic_correct'),'evidence_coverage':rate('evidence_parse_valid'),'expression_coverage':rate('expression_valid'),
         'original_process_fidelity':rate('original_process_fidelity'),
         'raw_n':len(raw),'raw_ev_correct':(sum(1 for x in raw if x.get('evidence_correct') is True)/len(raw) if raw else None),
         'parse_n':len(pars),'parse_ev_correct':(sum(1 for x in pars if x.get('evidence_correct') is True)/len(pars) if pars else None)}
def itemv(x,m):
 if m=='raw_process_coverage': return float(bool(x.get('raw_process_coverage')))
 if m=='parseable_process_coverage': return float(bool(x.get('parseable_process_coverage')))
 if m=='evidence_f1_all_samples': return float(x['evidence_f1']) if x.get('evidence_f1') is not None else 0.0
 if m=='semantic_process_fidelity': return float(bool(x['semantic_process_fidelity']))
 if m=='answer_accuracy': return float(bool(x.get('answer_correct')))
 if m=='evidence_correct_rate': return float(bool(x.get('evidence_correct')))
 raise KeyError(m)
def boot(diffs,pars,B=10000,seed=42):
 d=np.asarray(diffs,float); cl=defaultdict(list)
 for i,p in enumerate(pars): cl[p].append(i)
 clusters=list(cl.values()); k=len(clusters); rng=np.random.default_rng(seed); draws=rng.integers(0,k,size=(B,k))
 sums=np.array([d[idx].sum() for idx in clusters]); ns=np.array([len(idx) for idx in clusters])
 vals=sums[draws].sum(1)/ns[draws].sum(1)
 return float(d.mean()),float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))
def main():
 checks=[]
 def add(n,ok,detail=None): checks.append({'name':n,'pass':bool(ok),'detail':detail})
 qs=loadl(OUT/'questions_300.jsonl'); qby={q['experiment_id']:q for q in qs}
 freeze=json.loads((OUT/'manifest_freeze.json').read_text())
 raw_by={}
 for model,path in [('E10_A',ROOT/'v7/runs/e11_keyword_eval/e10a_direct'),('E11',ROOT/'v7/runs/e11_keyword_eval/e11_direct')]:
  preds={p['id']:p for p in loadl(path/'predictions.jsonl')}; rc=json.loads((path/'run_config.json').read_text())
  raw_by[model]=preds
  adapter='v6/runs/full_e10_a_s42/checkpoint-432' if model=='E10_A' else 'v7/runs/full_e11_a_s42/checkpoint-432'
  add(f'{model}_300_complete',len(preds)==300 and set(preds)==set(qby))
  add(f'{model}_raw_and_config',all(p.get('error') in (None,'') and p.get('truncated') is False and str(p.get('raw_output') or '').strip() for p in preds.values()) and rc.get('adapter_sha256')==sha(ROOT/adapter/'adapter_model.safetensors') and rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and rc.get('record_prompt') is True and rc.get('manifest_sha256')==freeze['files']['questions_300_sha256'])
 add('questions_300_variants_images_gold_keyword',len(qs)==300 and len({q['parent_chart_id'] for q in qs})==75 and Counter(q['variant'] for q in qs)=={'A':75,'B':75,'C':75,'D':75} and all(q['category'] in q['question'] and q['series'] in q['question'] for q in qs) and all(bool(re.search(r'\bseries\b',q['question'],re.I))==(q['variant'] in ('A','D')) and not re.search(r'\bcolumn\b',q['question'],re.I) for q in qs))
 # fresh reparse & aggregate
 fresh={m:{} for m in ['E10_A','E11']}
 for m in ['E10_A','E11']:
  for q in qs:
   raw=raw_by[m][q['experiment_id']].get('raw_output') or ''
   rec={'id':q['experiment_id'],'question':q['question'],'answer':q['gold_answer'],'evidence':q['gold_evidence'],'expression':q['gold_expression'],'_task_label':'lookup'}
   s=mv.score_raw_v2(rec,raw,'D2_training_prompt')
   fresh[m][q['experiment_id']]={'variant':q['variant'],'pair_id':q['pair_id'],'parent_chart_id':q['parent_chart_id'],'raw_output':raw,**s}
 # metrics_by_variant
 rows=list(csv.DictReader(open(OUT/'metrics_by_variant.csv',encoding='utf-8'))); rmap={(r['model'],r['variant']):r for r in rows}; bad=[]
 for m in ['E10_A','E11']:
  for v in 'ABCD':
   vals=agg([fresh[m][q['experiment_id']] for q in qs if q['variant']==v]); r=rmap[(m,v)]
   for k in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','evidence_f1_valid_output','semantic_process_fidelity','answer_accuracy','lookup_empty_expression_accuracy','evidence_correct_rate']:
    if not approx(r[k],vals[k]): bad.append({'key':[m,v,k],'stored':r[k],'calc':vals[k]})
 add('metrics_by_variant_recompute',not bad,bad[:8])
 # conditional evidence
 crows=list(csv.DictReader(open(OUT/'conditional_evidence.csv',encoding='utf-8'))); cbad=[]
 for r in crows:
  m=r['model']; v=r['variant']; vals=agg([fresh[m][q['experiment_id']] for q in qs if q['variant']==v])
  for k,ck in [('n_raw_process_generated','raw_n'),('n_parseable_process','parse_n'),('raw_process_evidence_correct_rate','raw_ev_correct'),('parseable_process_evidence_correct_rate','parse_ev_correct')]:
   if not approx(r[k],vals[ck]): cbad.append({'key':[m,v,k],'stored':r[k],'calc':vals[ck]})
 add('conditional_evidence_recompute',not cbad,cbad[:8])
 # summary means and selected contrasts recompute
 srows=list(csv.DictReader(open(OUT/'keyword_2x2_summary.csv',encoding='utf-8'))); sbad=[]
 for r in srows:
  m=r['model']; metric=r['metric']; vals={v:agg([fresh[m][q['experiment_id']] for q in qs if q['variant']==v]).get(metric) for v in 'ABCD'}
  for v in 'ABCD':
   if not approx(r[f'value_{v}'],vals[v]): sbad.append({'key':[m,metric,v],'stored':r[f'value_{v}'],'calc':vals[v]})
 add('keyword_2x2_summary_recompute',not sbad,sbad[:8])
 # contrasts CIs for key metrics (all contrasts)
 prows=list(csv.DictReader(open(OUT/'contrasts.csv',encoding='utf-8'))); pmap={(r['model'],r['metric'],r['contrast']):r for r in prows}; cbad=[]
 key_metrics=['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity','answer_accuracy','evidence_correct_rate']
 for m in ['E10_A','E11']:
  for metric in key_metrics:
   vals={v:{q['pair_id']:itemv(fresh[m][q['experiment_id']],metric) for q in qs if q['variant']==v} for v in 'ABCD'}
   pids=sorted(vals['A']); pars=[next(q['parent_chart_id'] for q in qs if q['pair_id']==pid and q['variant']=='A') for pid in pids]
   A=np.array([vals['A'][p] for p in pids]); B=np.array([vals['B'][p] for p in pids]); C=np.array([vals['C'][p] for p in pids]); D=np.array([vals['D'][p] for p in pids])
   for cname,diffs in [('A_minus_B',A-B),('D_minus_C',D-C),('C_minus_B',C-B),('D_minus_A',D-A),('keyword_main',(A+D-B-C)/2),('style_main',(C+D-A-B)/2),('interaction',(D-C)-(A-B))]:
    est,lo,hi=boot(diffs,pars); r=pmap.get((m,metric,cname))
    if r is None or not approx(r['estimate'],est) or not approx(r['ci95_low'],lo) or not approx(r['ci95_high'],hi):
     cbad.append({'key':[m,metric,cname],'stored':None if r is None else [r['estimate'],r['ci95_low'],r['ci95_high']],'calc':[est,lo,hi]})
 add('contrasts_selected_recompute',not cbad,cbad[:8])
 # output manifest hashes
 mf=json.loads((OUT/'evaluation_manifest.json').read_text()); hbad=[f for f,h in mf['output_sha256'].items() if not (OUT/f).exists() or sha(OUT/f)!=h]
 add('manifest_output_hashes',not hbad,hbad[:8])
 # same image/gold across variants per parent
 add('same_image_gold_across_variants',all(len({(q['image'],json.dumps(q['gold_evidence'],sort_keys=True),q['gold_expression'],q['gold_answer']) for q in qs if q['pair_id']==pid})==1 for pid in {q['pair_id'] for q in qs}))
 allp=all(c['pass'] for c in checks)
 out={'schema':'v7_keyword_experiment_recheck_v1','generated_at':datetime.now().isoformat(timespec='seconds'),'all_pass':allp,'n_checks':len(checks),'n_failed':sum(not c['pass'] for c in checks),'checks':checks,'errors':[c for c in checks if not c['pass']],
      'verified_counts':{'questions':len(qs),'parents':len({q['parent_chart_id'] for q in qs}),'E10_A_predictions':len(raw_by['E10_A']),'E11_predictions':len(raw_by['E11']),'total_predictions':600}}
 (OUT/'independent_recheck.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'all_pass':allp,'n_checks':len(checks),'failed':[c for c in checks if not c['pass']]},ensure_ascii=False,indent=2))
 if not allp: raise SystemExit(1)
if __name__=='__main__': main()
