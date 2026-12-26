#!/usr/bin/env python3
"""Freeze Stage-2 diagnostic prompts D3/D4, build manifests, verify D2=Direct."""
import hashlib, json, sys
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); V6=ROOT/'v6'; OUT=V6/'reports/e10_stage2_diagnostics'
sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(V6/'scripts'))
from e10_prompts import build_direct_prompt
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def sha_text(s): return hashlib.sha256(s.encode()).hexdigest()
def load_jsonl(p): return [json.loads(l) for l in open(p) if l.strip()]
def write_jsonl(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
def dataset_rows(ds):
    if ds=='dev300': rows=load_jsonl(ROOT/'data/processed/dev_300/dev_300.jsonl')
    elif ds=='h_full': rows=load_jsonl(ROOT/'v4/data/h_full_300.jsonl')
    elif ds=='h_lookup': rows=load_jsonl(V6/'manifests/h_lookup.jsonl')
    else: raise ValueError(ds)
    return [{'id':r['id'],'chart_id':r.get('chart_id',''),'image':r['image'],'question':r['question'],'answer':r['answer'],'source':r.get('source',''),'chart_type':r.get('chart_type','')} for r in rows]
def main():
    prompts={}
    for name in ['D3','D4']:
        fname='D3_concise.txt' if name=='D3' else 'D4_concise_swapped.txt'
        p=OUT/'prompts'/fname; t=p.read_text(); assert '{question}' in t
        prompts[name]={'name':name,'path':str(p.relative_to(ROOT)),'sha256':sha(p),'template':t}
    datasets=['dev300','h_full','h_lookup']; recs={d:dataset_rows(d) for d in datasets}
    mans={}
    for name,info in prompts.items():
        combined=[]
        for ds in datasets:
            rows=[]
            for r in recs[ds]:
                rows.append({**r,'prompt':info['template'].replace('{question}',str(r['question']))})
            p=OUT/'manifests'/f'{ds}_{name}.jsonl'; write_jsonl(p,rows); combined+=rows
        cp=OUT/'manifests'/f'all_{name}.jsonl'; write_jsonl(cp,combined)
        mans[name]={'datasets':{ds:{'n':len(recs[ds]),'path':str((OUT/'manifests'/f'{ds}_{name}.jsonl').relative_to(ROOT)),'sha256':sha(OUT/'manifests'/f'{ds}_{name}.jsonl')} for ds in datasets},'combined':{'n':len(combined),'path':str(cp.relative_to(ROOT)),'sha256':sha(cp)}}
    # Verify D2 training prompt equivalence with Direct: training user text = <image>\nquestion\nAnswer...; Direct eval prompt = question\nAnswer...
    suffix='Answer the question using the chart.'
    checks={'e10_a_records':0,'e10_b_records':0,'eval_prompts_checked':0}
    bad=[]
    for arm in ['a','b']:
        rows=load_jsonl(V6/f'data/e10_{arm}.jsonl'); idx=load_jsonl(V6/f'manifests/e10_{arm}_index.jsonl')
        for r,m in zip(rows,idx):
            q=m['question']; expected=f'<image>\n{q}\n{suffix}'
            actual=r['messages'][0]['content']
            if actual!=expected: bad.append((arm,m['sample_id']))
            checks[f'e10_{arm}_records']+=1
    for ds in datasets:
        for r in recs[ds]:
            if build_direct_prompt(r)!=f"{r['question']}\n{suffix}": bad.append((ds,r['id']))
            checks['eval_prompts_checked']+=1
    d2={'equals_direct':len(bad)==0,'bad':bad[:10],'suffix':suffix,'training_step432_models':['E9','E10-A-432','E10-B-432'],
        'training_prompt_pattern':'<image>\\n{question}\\nAnswer the question using the chart.', 'eval_direct_prompt_pattern':'{question}\\nAnswer the question using the chart.',
        'note':'Processor inserts image token; text after image token is identical. D2 therefore reuses Stage-1 Direct predictions without new inference.'}
    prep={'schema':'v6_e10_stage2_manifest_prep_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
          'prompts':prompts,'manifests':mans,'d2_training_instruction_check':{**checks,**d2},
          'reused_original_outputs':{'Direct':str(V6/'reports/e10_stage1_eval/predictions'),'P2':str(V6/'reports/e10_stage1_eval/predictions'),'P3':str(V6/'reports/e10_stage1_eval/predictions')}}
    (OUT/'manifest_prep.json').write_text(json.dumps(prep,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'prompts':{k:v['sha256'] for k,v in prompts.items()},'manifests':{k:v['combined'] for k,v in mans.items()},'d2':{**checks,**d2}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
