#!/usr/bin/env python3
"""Minimal intervention: delete only the word 'series' from A and D while keeping all other characters."""
import hashlib, json, re
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_minimal'; OLD=ROOT/'v7/reports/e11_keyword_experiment'; SUF='Answer the question using the chart.'
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def sha_text(s): return hashlib.sha256(str(s).encode('utf-8')).hexdigest()
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def series_np(s):
 s=str(s).strip(); return s if re.match(r'^(the|a|an)\b',s,re.I) else 'the '+s
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 qs=loadl(OLD/'questions_300.jsonl')
 # Use one canonical A and D per pair from prior experiment
 A={q['pair_id']:q for q in qs if q['variant']=='A'}; D={q['pair_id']:q for q in qs if q['variant']=='D'}
 assert len(A)==75 and len(D)==75
 out=[]; checks=[]
 for pid in sorted(A):
  a=A[pid]; d=D[pid]
  qa=a['question']; qd=d['question']
  # minimal deletion: only the exact substring ' series' removed, preserving 'the'
  if ' series' not in qa or ' series' not in qd: raise ValueError((pid,qa,qd))
  qam=qa.replace(' series','',1); qdm=qd.replace(' series','',1)
  checks.append({'pair_id':pid,'A_remove_series_equals_Aminus':qa.replace(' series','',1)==qam,
                 'D_remove_series_equals_Dminus':qd.replace(' series','',1)==qdm,
                 'A_minus_no_series':not bool(re.search(r'\bseries\b',qam,re.I)),
                 'D_minus_no_series':not bool(re.search(r'\bseries\b',qdm,re.I)),
                 'A_minus_no_column':not bool(re.search(r'\bcolumn\b',qam,re.I)),
                 'D_minus_no_column':not bool(re.search(r'\bcolumn\b',qdm,re.I)),
                 'A_minus_entities':a['category'] in qam and a['series'] in qam,
                 'D_minus_entities':d['category'] in qdm and d['series'] in qdm,
                 'same_image_gold':a['image']==d['image'] and a['gold_evidence']==d['gold_evidence'] and a['gold_answer']==d['gold_answer']})
  for base_id,base_q,new_variant,new_q in [('A',qa,'A_minus_series',qam),('D',qd,'D_minus_series',qdm)]:
   ev=a['gold_evidence'][0]
   out.append({'id':f"kwm:{pid}:{new_variant}",'experiment_id':f"kwm:{pid}:{new_variant}",'pair_id':pid,'original_id':a['original_id'],
               'parent_chart_id':a['parent_chart_id'],'image':a['image'],'chart_id':a['parent_chart_id'],'chart_type':a['chart_type'],
               'question':new_q,'answer':a['gold_answer'],'gold':a['gold_answer'],'gold_answer':a['gold_answer'],
               'gold_evidence':a['gold_evidence'],'gold_expression':a['gold_expression'],'gold_evidence_text':a['gold_evidence_text'],
               'category':a['category'],'series':a['series'],'unit':a['unit'],'value':a['value'],'task_type':'lookup','operation':'lookup',
               'variant':new_variant,'base_variant':base_id,'source_question':base_q,'source_variant':base_id,
               'style':'synthetic' if base_id=='A' else 'natural','keyword_present':False,'keyword_expected':'none',
               'keyword_count_series':len(re.findall(r'\bseries\b',new_q,re.I)),'keyword_count_column':len(re.findall(r'\bcolumn\b',new_q,re.I)),
               'prompt':f"{new_q}\n{SUF}",'prompt_sha256':sha_text(f"{new_q}\n{SUF}"),'source':'synthetic_h_lookup_minimal_series_deletion'})
 allpass=all(all(v for k,v in c.items() if isinstance(v,bool)) for c in checks)
 vd={'schema':'v7_keyword_minimal_validation_v1','n_new_questions':len(out),'n_parents':len(A),'all_pass':allpass,
     'templates':{'A':'What is the value for {category} in {series_np} series?','A_minus_series':'What is the value for {category} in {series_np}?',
                  'D':'Looking at {series_np} series, what was recorded for {category}?','D_minus_series':'Looking at {series_np}, what was recorded for {category}?'},
     'checks':checks}
 (OUT/'validation_report.json').write_text(json.dumps(vd,ensure_ascii=False,indent=2)+'\n')
 with open(OUT/'questions_150.jsonl','w',encoding='utf-8') as f:
  for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
 mf={'schema':'v7_keyword_minimal_manifest_frozen_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
     'status':'frozen_before_inference','n_parents':75,'n_new_variants_per_parent':2,'n_new_questions':150,'models':['E10_A','E11'],'new_prediction_records_planned':300,
     'reused_baseline_variants':{'A':{'path':'v7/reports/e11_keyword_experiment/predictions/E10_A.jsonl & E11.jsonl','variant':'A'},'D':{'path':'v7/reports/e11_keyword_experiment/predictions/E10_A.jsonl & E11.jsonl','variant':'D'}},
     'reused_files':{'questions_300':'v7/reports/e11_keyword_experiment/questions_300.jsonl','questions_300_sha256':sha(OLD/'questions_300.jsonl'),
                     'predictions_E10_A':'v7/reports/e11_keyword_experiment/predictions/E10_A.jsonl','predictions_E10_A_sha256':sha(OLD/'predictions/E10_A.jsonl'),
                     'predictions_E11':'v7/reports/e11_keyword_experiment/predictions/E11.jsonl','predictions_E11_sha256':sha(OLD/'predictions/E11.jsonl')},
     'new_questions':{'path':'v7/reports/e11_keyword_minimal/questions_150.jsonl','sha256':sha(OUT/'questions_150.jsonl')},
     'protocol':{'prompt':'{question}\\n'+SUF,'base_model':'/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct','dtype':'bfloat16','attn_implementation':'sdpa','do_sample':False,'max_new_tokens':512,'image_max_pixels':16777216,'image_min_pixels':65536,'record_prompt':True},
     'intervention':'remove only the word series from A and D; keep the, entities, numbers, grammar and all other characters unchanged'}
 (OUT/'manifest_freeze.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'all_pass':allpass,'n_new_questions':len(out),'sample':[{'id':r['id'],'question':r['question']} for r in out[:4]]},ensure_ascii=False,indent=2))
 if not allpass: raise SystemExit(1)
if __name__=='__main__': main()
