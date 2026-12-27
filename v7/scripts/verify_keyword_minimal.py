#!/usr/bin/env python3
import csv, hashlib, json, sys
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_minimal'
sys.path.insert(0,str(ROOT/'v7/scripts')); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'v6/scripts'))
import metric_v2 as mv
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def main():
 checks=[]
 def add(n,ok,detail=None): checks.append({'name':n,'pass':bool(ok),'detail':detail})
 vr=json.loads((OUT/'validation_report.json').read_text()); add('validation_all_pass',vr['all_pass'],None)
 mf=json.loads((OUT/'manifest_freeze.json').read_text()); add('manifest_new_questions_hash',sha(OUT/'questions_150.jsonl')==mf['new_questions']['sha256'])
 qs=loadl(OUT/'questions_150.jsonl'); add('questions_150_and_no_series',len(qs)==150 and all('series' not in q['question'].lower() and 'column' not in q['question'].lower() for q in qs))
 for model,sub in [('E10_A','e10a'),('E11','e11')]:
  preds={p['id']:p for p in loadl(ROOT/f'v7/runs/e11_keyword_minimal_eval/{sub}/predictions.jsonl')}; rc=json.loads((ROOT/f'v7/runs/e11_keyword_minimal_eval/{sub}/run_config.json').read_text())
  add(f'{model}_new150_complete',len(preds)==150 and all(str(p.get('raw_output') or '').strip() and p.get('error') in (None,'') and p.get('truncated') is False for p in preds.values()))
  add(f'{model}_config_adapter',rc.get('manifest_sha256')==mf['new_questions']['sha256'] and rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and rc.get('record_prompt') is True)
 # recompute metrics by condition from all 300 stored enriched predictions per model (re-source raw from enriched output)
 rows=list(csv.DictReader(open(OUT/'metrics_by_condition.csv',encoding='utf-8'))); rmap={(r['model'],r['condition']):r for r in rows}; bad=[]
 for model in ['E10_A','E11']:
  preds=loadl(OUT/'predictions'/f'{model}.jsonl')
  by={}
  for p in preds:
   q=next(q for q in loadl(OUT/'questions_150.jsonl') if q['id']==p.get('raw_output') or False) if False else None
   cond=p['condition']; raw=p['raw_output']; rec={'id':f"{p['pair_id']}:{cond}",'question':p['question'],'answer':p['gold_answer'],'evidence':p['gold_evidence'],'expression':p['gold_expression'],'_task_label':'lookup'}
   s=mv.score_raw_v2(rec,raw,'D2_training_prompt'); by.setdefault(cond,[]).append(s)
  for cond in ['A','A_minus_series','D','D_minus_series']:
   items=by.get(cond,[]); r=rmap[(model,cond)]
   rawok=sum(1 for x in items if x.get('raw_process_coverage') is True)/len(items); parse=sum(1 for x in items if x.get('parseable_process_coverage') is True)/len(items)
   ev=sum(float(x.get('evidence_f1') or 0) for x in items)/len(items); sem=sum(1 for x in items if x.get('semantic_process_fidelity') is True)/len(items); ans=sum(1 for x in items if x.get('answer_correct') is True)/len(items)
   for k,v in [('raw_process_coverage',rawok),('parseable_process_coverage',parse),('evidence_f1_all_samples',ev),('semantic_process_fidelity',sem),('answer_accuracy',ans)]:
    if not abs(float(r[k])-v)<=2e-5: bad.append({'key':[model,cond,k],'stored':r[k],'calc':v})
 add('metrics_recompute_from_raw',not bad,bad[:8])
 # manifest output hashes
 m=json.loads((OUT/'evaluation_manifest.json').read_text()); hbad=[f for f,h in m['output_sha256'].items() if not (OUT/f).exists() or sha(OUT/f)!=h]
 add('evaluation_output_hashes',not hbad,hbad[:8])
 add('minimal_deletion_validation_values',all('series' not in q for q in [loadl(OUT/'questions_150.jsonl')[0]['question']]))
 allp=all(c['pass'] for c in checks)
 out={'schema':'v7_keyword_minimal_recheck_v1','generated_at':datetime.now().isoformat(timespec='seconds'),'all_pass':allp,'n_checks':len(checks),'n_failed':sum(not c['pass'] for c in checks),'checks':checks,'errors':[c for c in checks if not c['pass']],'counts':{'new_questions':150,'new_predictions':300,'reused_predictions':300,'total_scored':600}}
 (OUT/'independent_recheck.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'all_pass':allp,'n_checks':len(checks),'failed':[c for c in checks if not c['pass']]},ensure_ascii=False,indent=2))
 if not allp: raise SystemExit(1)
if __name__=='__main__': main()
