#!/usr/bin/env python3
"""Build 2x2 keyword x style controlled lookup experiment: 75 parents x 4 variants = 300 questions / model."""
import csv, hashlib, json, re
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_experiment'; SUF='Answer the question using the chart.'
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def sha_text(s): return hashlib.sha256(str(s).encode('utf-8')).hexdigest()
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def series_np(s):
 s=str(s).strip(); return s if re.match(r'^(the|a|an)\b',s,re.I) else 'the '+s
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 rows=[json.loads(l) for l in open(ROOT/'v6/data/e10_stage3/final/paired_eval_150.jsonl',encoding='utf-8') if l.strip()]
 look=[r for r in rows if r['task_type']=='lookup']
 if len(look)!=75 or len({r['parent_chart_id'] for r in look})!=75: raise ValueError((len(look),len({r['parent_chart_id'] for r in look})))
 variants=[('A','synthetic','present'),('B','synthetic','absent'),('C','natural','absent'),('D','natural','present')]
 out=[]; checks=[]; summary=[]
 for r in look:
  ev=r['gold_evidence'][0]; cat=str(ev['category']); ser=str(ev['series']); snp=series_np(ser)
  qs={
   'A':f'What is the value for {cat} in {snp} series?',
   'B':f'What is the value for {cat} in {ser}?',
   'C':f'Looking at {ser}, what was recorded for {cat}?',
   'D':f'Looking at {snp} series, what was recorded for {cat}?',
  }
  for code,style,kw in variants:
   q=qs[code]
   has_s=bool(re.search(r'\bseries\b',q,re.I)); has_c=bool(re.search(r'\bcolumn\b',q,re.I))
   checks.append({'pair_id':r['pair_id'],'variant':code,'cat_preserved':cat in q,'series_preserved':ser in q,'image':True,
                  'keyword_series':has_s,'keyword_column':has_c,'expected_keyword':kw=='present'})
   out.append({'id':f"kw:{r['pair_id']}:{code}",'experiment_id':f"kw:{r['pair_id']}:{code}",'pair_id':r['pair_id'],'original_id':r['original_id'],
               'parent_chart_id':r['parent_chart_id'],'image':r['image'],'chart_id':r['parent_chart_id'],'chart_type':r['chart_type'],
               'question':q,'answer':r['gold_answer'],'gold':r['gold_answer'],'gold_answer':r['gold_answer'],'gold_evidence':r['gold_evidence'],'gold_expression':r['gold_expression'],
               'gold_evidence_text':(f"a={ev['category']}|{ev['series']}|{ev['value']}|{ev['unit']}"),
               'category':cat,'series':ser,'unit':ev.get('unit',''),'value':ev.get('value'),'task_type':'lookup','operation':'lookup',
               'variant':code,'style':style,'keyword_present':kw=='present','keyword_expected':'series' if kw=='present' else 'none',
               'keyword_count_series':len(re.findall(r'\bseries\b',q,re.I)),'keyword_count_column':len(re.findall(r'\bcolumn\b',q,re.I)),
               'prompt':f"{q}\n{SUF}",'prompt_sha256':sha_text(f"{q}\n{SUF}"),'source':'synthetic_h_lookup_controlled_2x2'})
 # checks
 def group(c): return [x for x in out if x['variant']==c]
 all_same_invariant=all(len({(g['image'],json.dumps(g['gold_evidence'],sort_keys=True),g['gold_expression'],g['gold_answer'],g['category'],g['series']) for g in group(c)})==75 for c in 'ABCD')
 keyword_ok=all(g['keyword_count_series']==(1 if g['variant'] in ('A','D') else 0) and g['keyword_count_column']==0 for g in out)
 entity_ok=all(g['category'] in g['question'] and g['series'] in g['question'] for g in out)
 pair_set=all(set(x['variant'] for x in out if x['pair_id']==pid)==set('ABCD') for pid in {x['pair_id'] for x in out})
 prompt_ok=all(g['prompt']==g['question']+'\n'+SUF and g['prompt_sha256']==sha_text(g['prompt']) for g in out)
 num_ok=all(set(re.findall(r'\d+(?:\.\d+)?',g['question']))==set(re.findall(r'\d+(?:\.\d+)?',g['series']+' '+g['category'])) for g in out)
 checks_doc={'n_questions':len(out),'n_parents':len({x['parent_chart_id'] for x in out}),'n_variants_each':dict(Counter(x['variant'] for x in out)),
             'same_image_gold_within_parent':all_same_invariant,'keyword_presence_matches':keyword_ok,'entities_preserved':entity_ok,
             'each_parent_has_4_variants':pair_set,'prompt_exact':prompt_ok,'numbers_from_entities_only':num_ok}
 checks_doc['all_pass']=all(checks_doc.values())
 (OUT/'question_validation.json').write_text(json.dumps(checks_doc,ensure_ascii=False,indent=2)+'\n')
 with open(OUT/'questions_300.jsonl','w',encoding='utf-8') as f:
  for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
 # csv summary (question metadata only, no model output)
 with open(OUT/'questions_300.csv','w',newline='',encoding='utf-8') as f:
  fields=['experiment_id','pair_id','original_id','parent_chart_id','image','variant','style','keyword_present','category','series','gold_answer','question']
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows([{k:r.get(k) for k in fields} for r in out])
 mf={'schema':'v7_keyword_experiment_manifest_frozen_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
     'status':'frozen_before_inference','n_parents':75,'n_variants_per_parent':4,'n_questions_per_model':300,'models':['E10_A','E11'],
     'total_prediction_records_planned':600,'variants':{'A':{'style':'synthetic','keyword':'present'},'B':{'style':'synthetic','keyword':'absent'},
     'C':{'style':'natural','keyword':'absent'},'D':{'style':'natural','keyword':'present'}},
     'templates':{'A':'What is the value for {category} in {series_np} series?','B':'What is the value for {category} in {series}?',
                  'C':'Looking at {series}, what was recorded for {category}?','D':'Looking at {series_np} series, what was recorded for {category}?'},
     'protocol':{'prompt':'{question}\\n'+SUF,'base_model':'/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct','dtype':'bfloat16','attn_implementation':'sdpa','do_sample':False,'max_new_tokens':512,'image_max_pixels':16777216,'image_min_pixels':65536,'record_prompt':True},
     'parents_source':'v6/data/e10_stage3/final/paired_eval_150.jsonl task_type=lookup (75 unique parent charts; 75 H-lookup rows)',
     'files':{'questions_300':'v7/reports/e11_keyword_experiment/questions_300.jsonl','questions_300_sha256':sha(OUT/'questions_300.jsonl')},
     'selection_independent_of_model_predictions':True,'no_final_test_or_holdout_access':True}
 (OUT/'manifest_freeze.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'all_pass':checks_doc['all_pass'],'checks':checks_doc,'sample':[{k:r[k] for k in ['experiment_id','question','gold_answer']} for r in out[:4]]},ensure_ascii=False,indent=2))
 if not checks_doc['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()
