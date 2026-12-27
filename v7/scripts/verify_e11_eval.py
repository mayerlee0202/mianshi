#!/usr/bin/env python3
"""Independent recheck of E11 vs E10-A evaluation: 2100 records, reparse raw, recompute metrics/keywords/pairs."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_eval'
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
 calc=[x for x in items if x.get('task_label')=='calculate' and x.get('original_expression_exact_correct') is not None]
 gp=[x for x in items if x.get('original_process_fidelity') is not None]
 def mean(xs): return (sum(xs)/len(xs) if xs else None)
 return {'n':n,'raw_process_coverage':rate('raw_process_coverage'),'parseable_process_coverage':rate('parseable_process_coverage'),
         'strict_format_rate':rate('strict_format_valid'),'evidence_f1_all_samples':mean([float(x['evidence_f1']) for x in ev]) if ev else None,
         'evidence_f1_valid_output':mean([float(x['evidence_f1']) for x in evv]) if evv else None,
         'semantic_process_fidelity':(sum(1 for x in gp if x.get('semantic_process_fidelity') is True)/len(gp) if gp else None),
         'original_process_fidelity':(sum(1 for x in gp if x.get('original_process_fidelity') is True)/len(gp) if gp else None),
         'answer_accuracy':rate('answer_correct'),'original_expression_exact_accuracy':(sum(1 for x in calc if x.get('original_expression_exact_correct') is True)/len(calc) if calc else None),
         'expression_semantic_accuracy':(sum(1 for x in calc if x.get('expression_semantic_correct') is True)/len(calc) if calc else None),
         'expression_instance_accuracy':(sum(1 for x in calc if x.get('expression_instance_correct') is True)/len(calc) if calc else None)}

def itemv(x,m):
 if m=='answer_accuracy': return float(bool(x.get('answer_correct')))
 if m=='raw_process_coverage': return float(bool(x.get('raw_process_coverage')))
 if m=='parseable_process_coverage': return float(bool(x.get('parseable_process_coverage')))
 if m=='evidence_f1_all_samples': return float(x['evidence_f1']) if x.get('evidence_f1') is not None else None
 if m=='semantic_process_fidelity': return float(bool(x['semantic_process_fidelity'])) if x.get('semantic_process_fidelity') is not None else None
 if m=='original_process_fidelity': return float(bool(x['original_process_fidelity'])) if x.get('original_process_fidelity') is not None else None
 if m=='expression_semantic_accuracy': return float(bool(x['expression_semantic_correct'])) if x.get('expression_semantic_correct') is not None and x.get('task_label')=='calculate' else None
 return None

def boot(diffs,pars,B=10000,seed=42):
 diffs=np.asarray(diffs,float); cl=defaultdict(list)
 for i,p in enumerate(pars): cl[p].append(i)
 clusters=list(cl.values()); k=len(clusters); rng=np.random.default_rng(seed); draws=rng.integers(0,k,size=(B,k))
 sums=np.array([diffs[idx].sum() for idx in clusters]); ns=np.array([len(idx) for idx in clusters])
 vals=sums[draws].sum(1)/ns[draws].sum(1)
 return float(diffs.mean()),float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))

def main():
 checks=[]
 def add(n,ok,detail=None): checks.append({'name':n,'pass':bool(ok),'detail':detail})
 freeze=json.loads((OUT/'manifest_freeze.json').read_text()); gold=loadl(OUT/'gold_eval_1050.jsonl'); gold_by={g['eval_id']:g for g in gold}
 e10={r['eval_id']:r for r in loadl(OUT/'e10a_reused_predictions_1050.jsonl')}
 e11raw={p['id']:p for p in loadl(ROOT/'v7/runs/e11_eval/e11_direct_all/predictions.jsonl')}
 rc=json.loads((ROOT/'v7/runs/e11_eval/e11_direct_all/run_config.json').read_text())
 add('gold_1050_unique',len(gold)==1050 and len(gold_by)==1050 and Counter(g['dataset'] for g in gold)=={'stage3_original':150,'stage3_paraphrase':150,'h_full':300,'h_lookup':150,'dev300':300})
 add('e10_reused_1050',len(e10)==1050 and set(e10)==set(gold_by))
 add('e11_1050_raw',len(e11raw)==1050 and set(e11raw)==set(gold_by) and all(p.get('error') in (None,'') and p.get('truncated') is False and str(p.get('raw_output') or '').strip() for p in e11raw.values()))
 add('e11_config_matches_frozen',rc.get('adapter_sha256')==freeze['models']['E11']['adapter_sha256']==sha(ROOT/'v7/runs/full_e11_a_s42/checkpoint-432/adapter_model.safetensors') and rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and rc.get('attn_implementation')=='sdpa' and rc.get('image_max_pixels')==16777216 and rc.get('image_min_pixels')==65536 and rc.get('record_prompt') is True and rc.get('manifest_sha256')==freeze['files']['e11_manifest_sha256'])
 # fresh reparse all raw records
 fresh={}
 for model in ['E10_A','E11']:
  fresh[model]={}
  for gid,g in gold_by.items():
   raw=(e10[gid]['raw_output'] if model=='E10_A' else e11raw[gid].get('raw_output') or '')
   rec={'id':gid,'question':g['question'],'answer':g['gold_answer'],'evidence':g.get('gold_evidence'),'expression':g.get('gold_expression'),'_task_label':None if g['task_type']=='natural' else g['task_type']}
   s=mv.score_raw_v2(rec,raw,'D2_training_prompt')
   fresh[model][gid]={'eval_id':gid,'parent_chart_id':g['parent_chart_id'],'dataset':g['dataset'],'base_id':g['base_id'],'question':g['question'],'question_para':None,'task_type':g['task_type'],'variant':g['variant'],'sensitivity_eligible':g.get('sensitivity_eligible'),'raw_output':raw,'gold_evidence':g.get('gold_evidence'),'gold_expression':g.get('gold_expression'),**s}
 # metrics recompute
 groups={}
 for ds in ['stage3_original','stage3_paraphrase','h_full','h_lookup','dev300']:
  groups[ds]=[g['eval_id'] for g in gold if g['dataset']==ds]
 groups['stage3_sensitivity_148_original']=[g['eval_id'] for g in gold if g['dataset']=='stage3_original' and g.get('sensitivity_eligible') is True]
 groups['stage3_sensitivity_148_paraphrase']=[g['eval_id'] for g in gold if g['dataset']=='stage3_paraphrase' and g.get('sensitivity_eligible') is True]
 mrows=list(csv.DictReader(open(OUT/'metrics.csv',encoding='utf-8'))); mm={(r['model'],r['dataset_group']):r for r in mrows}
 fields=['n','raw_process_coverage','parseable_process_coverage','strict_format_rate','evidence_f1_all_samples','evidence_f1_valid_output','semantic_process_fidelity','original_process_fidelity','answer_accuracy','original_expression_exact_accuracy','expression_semantic_accuracy','expression_instance_accuracy']
 bad=[]
 for model in ['E10_A','E11']:
  for dg,ids in groups.items():
   calc=agg([fresh[model][i] for i in ids]); row=mm.get((model,dg))
   if row is None: bad.append({'missing':[model,dg]}); continue
   for k in fields:
    if not approx(row.get(k),calc.get(k)): bad.append({'key':[model,dg,k],'stored':row.get(k),'calc':calc.get(k)})
 add('metrics_csv_independent_reparse',not bad,bad[:10])
 # E10-A Stage3 baseline matches historical v2 metrics (same raw sources)
 hist=list(csv.DictReader(open(ROOT/'v7/reports/metric_v2/stage3_metrics_v2.csv',encoding='utf-8')))
 hmap={(r['model'],r['variant'],r['group']):r for r in hist}
 for model,ds,var in [('E10_A','stage3_original','original'),('E10_A','stage3_paraphrase','paraphrase')]:
  row=mm[(model,ds)]; h=hmap[('E10_A',var,'Overall_150')]
  for k in ['raw_process_coverage','parseable_process_coverage','evidence_f1','semantic_process_fidelity','answer_accuracy']:
   hk={'evidence_f1':'evidence_f1_all_samples'}.get(k,k)
   if not approx(row.get(hk),h.get(k)): bad.append({'baseline_mismatch':[model,ds,k],'new':row.get(hk),'historical':h.get(k)})
 add('e10a_stage3_matches_historical_v2', all(not x.get('baseline_mismatch') for x in bad), [x for x in bad if x.get('baseline_mismatch')][:5])
 # keyword rows recompute
 kwrows=list(csv.DictReader(open(OUT/'keyword_group_analysis.csv',encoding='utf-8'))); kwbad=[]
 def kwflags(q):
  return bool(re.search(r'\bseries\b',str(q or ''),re.I)),bool(re.search(r'\bcolumn\b',str(q or ''),re.I))
 # recompute all keyword rows by same group definitions from output keys (independent count/metrics from fresh)
 for r in kwrows:
  model=r['model']; ds=r['dataset']; side=r['question_side']; ana=r['analysis']; kg=r['keyword_group']
  if ana=='per_dataset':
   # map label to base dataset
   dsmap={'stage3_original_150':'stage3_original','stage3_paraphrase_150':'stage3_paraphrase','h_full_300':'h_full','h_lookup_150':'h_lookup','dev300_300':'dev300'}
   base_ds=dsmap.get(ds)
   if base_ds is None: kwbad.append({'bad_dataset':ds}); continue
   sel=[]
   for gid in groups[base_ds]:
    g=gold_by[gid]; hs,hc=kwflags(g['question'])
    ok={'contains_series':hs,'contains_column':hc,'contains_neither':(not hs and not hc),'contains_both':(hs and hc)}.get(kg)
    if ok: sel.append(gid)
  else:
   scope=ana.rsplit('_',1)[-1]
   s3=[g for g in gold if g['dataset']=='stage3_original' and (scope=='150' or g.get('sensitivity_eligible') is True)]
   sel=[]
   for g in s3:
    oq=g['question']; pq=gold_by['stage3_paraphrase:'+g['base_id']]['question']; os_,oc=kwflags(oq); ps,pc=kwflags(pq)
    cond={'series_disappeared':os_ and not ps,'column_disappeared':oc and not pc,'any_keyword_disappeared':(os_ or oc) and not (ps or pc),'both_absent_original_and_paraphrase':(not os_ and not oc) and (not ps and not pc)}.get(kg,False)
    if cond: sel.append(g['eval_id'] if side=='original' else 'stage3_paraphrase:'+g['base_id'])
  calc=agg([fresh[model][i] for i in sel])
  if int(r['n'])!=calc['n']: kwbad.append({'n':[model,ds,side,ana,kg],'stored':r['n'],'calc':calc['n']}); continue
  for k in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity','answer_accuracy']:
   if not approx(r.get(k),calc.get(k)): kwbad.append({'metric':[model,ds,side,ana,kg,k],'stored':r.get(k),'calc':calc.get(k)})
 add('keyword_group_independent_recompute',not kwbad,kwbad[:10])
 # targets recompute
 trows=list(csv.DictReader(open(OUT/'target_evaluation.csv',encoding='utf-8')))
 tbad=[]
 for r in trows:
  m=r['metric']; ds=r['dataset']
  a=agg([fresh['E10_A'][i] for i in groups[{'stage3_paraphrase_150':'stage3_paraphrase','stage3_original_150':'stage3_original','dev300_300':'dev300'}[ds]]])[m]
  b=agg([fresh['E11'][i] for i in groups[{'stage3_paraphrase_150':'stage3_paraphrase','stage3_original_150':'stage3_original','dev300_300':'dev300'}[ds]]])[m]
  if not approx(r['e10a_baseline'],a) or not approx(r['e11_value'],b): tbad.append({'target':r['target'],'stored':[r['e10a_baseline'],r['e11_value']],'calc':[a,b]})
 add('target_table_recompute',not tbad,tbad[:8])
 # paired comparison primary deltas/CIs from fresh
 prows=list(csv.DictReader(open(OUT/'paired_comparison.csv',encoding='utf-8')))
 pmap={(r['dataset'],r['metric']):r for r in prows if r['comparison']=='E11_minus_E10-A'}
 pbad=[]
 for ds in ['stage3_original','stage3_paraphrase','h_full','h_lookup','dev300']:
  for metric in ['answer_accuracy','raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity']:
   vals=[]; a=[]; b=[]; pars=[]
   if metric=='evidence_f1_all_samples':
    use=[i for i in groups[ds] if fresh['E10_A'][i].get('evidence_f1') is not None]
   elif metric=='semantic_process_fidelity':
    use=[i for i in groups[ds] if fresh['E10_A'][i].get('semantic_process_fidelity') is not None]
   else: use=groups[ds]
   for i in use:
    va=itemv(fresh['E10_A'][i],metric); vb=itemv(fresh['E11'][i],metric)
    if va is None or vb is None: continue
    a.append(va); b.append(vb); pars.append(fresh['E10_A'][i]['parent_chart_id'])
   if not a: continue
   d,lo,hi=boot(np.array(b)-np.array(a),pars)
   r=pmap.get((ds,metric))
   if r is None or not approx(r['delta_b_minus_a'],d) or not approx(r['ci95_low'],lo) or not approx(r['ci95_high'],hi):
    pbad.append({'key':[ds,metric],'stored':None if r is None else [r['delta_b_minus_a'],r['ci95_low'],r['ci95_high']],'calc':[d,lo,hi]})
   if metric!='evidence_f1_all_samples':
    A=np.array(a,bool); B=np.array(b,bool); corr=int(np.sum((~A)&B)); deg=int(np.sum(A&(~B))); p=float(binomtest(corr,corr+deg,0.5,alternative='two-sided').pvalue) if corr+deg else 1.0
    if r is None or int(r['mcnemar_corrected'])!=corr or int(r['mcnemar_degraded'])!=deg or not approx(r['mcnemar_p_exact'],p,1e-10):
     pbad.append({'key':[ds,metric,'mcnemar'],'stored':None if r is None else [r['mcnemar_corrected'],r['mcnemar_degraded'],r['mcnemar_p_exact']],'calc':[corr,deg,p]})
 add('paired_comparison_recompute_keys',not pbad,pbad[:8])
 # hashes
 mf=json.loads((OUT/'evaluation_manifest.json').read_text())
 hbad=[f for f,h in mf['output_sha256'].items() if not (OUT/f).exists() or sha(OUT/f)!=h]
 add('evaluation_manifest_output_hashes',not hbad,hbad[:8])
 add('smoke_validation_pass',json.loads((OUT/'smoke_validation.json').read_text()).get('all_pass') is True)
 allp=all(c['pass'] for c in checks)
 out={'schema':'v7_e11_eval_independent_recheck_v1','generated_at':datetime.now().isoformat(timespec='seconds'),'all_pass':allp,'n_checks':len(checks),'n_failed':sum(not c['pass'] for c in checks),'checks':checks,'errors':[c for c in checks if not c['pass']],
      'verified_counts':{'E10_A_records':len(e10),'E11_records':len(e11raw),'total':len(e10)+len(e11raw),'gold_sets':dict(Counter(g['dataset'] for g in gold)),'E11_raw_sha256':sha(ROOT/'v7/runs/e11_eval/e11_direct_all/predictions.jsonl')}}
 (OUT/'independent_recheck.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'all_pass':allp,'n_checks':len(checks),'failed':[c for c in checks if not c['pass']]},ensure_ascii=False,indent=2))
 if not allp: raise SystemExit(1)
if __name__=='__main__': main()
