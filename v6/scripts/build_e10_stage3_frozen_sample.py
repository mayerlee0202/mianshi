#!/usr/bin/env python3
"""Phase-B sampling: 75 lookup + 75 calculate from H-full/H-lookup, unique parents, seed42."""
import hashlib, json, random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v6/data/e10_stage3'; REP=ROOT/'v6/reports/e10_stage3/paraphrase_audit'; SEED=42
TARGET_OPS={'difference':19,'sum':19,'average':19,'ratio':18}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def main():
    OUT.mkdir(parents=True,exist_ok=True); REP.mkdir(parents=True,exist_ok=True)
    hf=load(ROOT/'v4/data/h_full_300.jsonl'); hl=load(ROOT/'v6/manifests/h_lookup.jsonl')
    assert len(hf)==300 and len(hl)==150
    hf_by_parent=defaultdict(list); hl_by_parent={}
    for r in hf: hf_by_parent[r['parent_chart_id']].append(r)
    for r in hl: hl_by_parent[r['parent_chart_id']]=r
    assert set(hf_by_parent)==set(hl_by_parent) and len(hf_by_parent)==150
    # Group parents by operation; both H-full rows per parent share operation.
    op_parents=defaultdict(list)
    for p,rows in hf_by_parent.items():
        ops={r['operation'] for r in rows}; assert len(ops)==1; op_parents[next(iter(ops))].append(p)
        assert hl_by_parent[p].get('h_full_operations') in ([next(iter(ops))], (next(iter(ops)),)) or hl_by_parent[p].get('h_full_operations')==[next(iter(ops))]
    rng=random.Random(SEED)
    calc_parents=[]; chosen_by_op={}
    # deterministic shuffled order per operation, allocate target counts using one seed-42 RNG
    for op in ['difference','sum','average','ratio']:
        pool=sorted(op_parents[op]); rng.shuffle(pool)
        need=TARGET_OPS[op]; chosen=pool[:need]; chosen_by_op[op]=chosen; calc_parents+=chosen
    calc_set=set(calc_parents); assert len(calc_set)==75 and len(calc_parents)==75
    lookup_parents=sorted(set(hf_by_parent)-calc_set); assert len(lookup_parents)==75
    assert Counter({op:len(v) for op,v in chosen_by_op.items()})==TARGET_OPS
    # One record per selected parent; calculate pick one of the two H-full rows deterministically with seed42.
    items=[]
    for p in lookup_parents:
        r=hl_by_parent[p]
        items.append({'source_kind':'lookup','parent_chart_id':p,'original':r,'record_id':r['id'],'task_type':'lookup','operation':'lookup',
                      'dataset':'H-lookup','template_family':r.get('template_family',''),'template_id':r.get('template_id',''),
                      'question':r['question'],'gold_answer':r['answer'],'gold_evidence':r.get('evidence') or [],'gold_expression':r.get('expression','')})
    for p in sorted(calc_parents):
        rows=sorted(hf_by_parent[p],key=lambda r:r['id']); r=rng.choice(rows)
        items.append({'source_kind':'calculate','parent_chart_id':p,'original':r,'record_id':r['id'],'task_type':'calculate','operation':r['operation'],
                      'dataset':'H-full','template_family':r.get('template_family_id',''),'template_id':r.get('template_family_id',''),
                      'question':r['question'],'gold_answer':r['answer'],'gold_evidence':r.get('evidence') or [],'gold_expression':r.get('expression','')})
    assert len(items)==150 and len({x['parent_chart_id'] for x in items})==150
    assert Counter(x['task_type'] for x in items)=={'lookup':75,'calculate':75}
    assert Counter(x['operation'] for x in items if x['task_type']=='calculate')==TARGET_OPS
    # stable pair IDs: sort by parent id
    items.sort(key=lambda x:x['parent_chart_id'])
    config={
        'schema':'v6_e10_stage3_sampling_config_v1','seed':SEED,'target_total':150,'target_lookup':75,'target_calculate':75,
        'target_operations':TARGET_OPS,'max_per_parent':1,'unique_parents_required':True,
        'source_pool':'H-full (300) and H-lookup (150), same 150-parent pool; no model predictions or performance read',
        'sampling_algorithm':'For each operation sorted parent list shuffle with random.Random(42) (op order difference,sum,average,ratio); take target counts for calculate parents; remaining 75 parents assigned lookup. For each calculate parent choose one H-full row with rng.choice on sorted records. Sort final 150 by parent_chart_id; assign S3P001..S3P150.',
        'data_and_config_sha256':{
            'v4/data/h_full_300.jsonl':sha(ROOT/'v4/data/h_full_300.jsonl'),
            'v6/manifests/h_lookup.jsonl':sha(ROOT/'v6/manifests/h_lookup.jsonl'),
            'v6/data/e10_a.jsonl':sha(ROOT/'v6/data/e10_a.jsonl'),
            'v6/data/e10_b.jsonl':sha(ROOT/'v6/data/e10_b.jsonl'),
            'v6/configs/e10_final_training_config.json':sha(ROOT/'v6/configs/e10_final_training_config.json'),
            'v6/reports/e10_stage1_eval/evaluation_manifest.json':sha(ROOT/'v6/reports/e10_stage1_eval/evaluation_manifest.json'),
            'v6/reports/e10_stage2_diagnostics/diagnostics_manifest.json':sha(ROOT/'v6/reports/e10_stage2_diagnostics/diagnostics_manifest.json'),
        },
        'selection_independence':'No model outputs, predictions, accuracy, plan behavior or error status used in sample selection.',
    }
    frozen=[]
    for i,x in enumerate(items,1):
        r=x['original']; pid=f'S3P{i:03d}'
        frozen.append({'pair_id':pid,'original_id':x['record_id'],'parent_chart_id':x['parent_chart_id'],'image':r['image'],
                       'dataset':x['dataset'],'chart_type':r['chart_type'],'task_type':x['task_type'],'operation':x['operation'],
                       'original_question':r['question'],'gold_answer':r['answer'],'gold_evidence':x['gold_evidence'],
                       'gold_expression':x['gold_expression'],'template_family':x['template_family'],'template_id':x['template_id'],
                       'source':r.get('source',''),
                       'dataset_sha256':config['data_and_config_sha256']['v4/data/h_full_300.jsonl' if x['dataset']=='H-full' else 'v6/manifests/h_lookup.jsonl'],
                       'config_sha256':config['data_and_config_sha256']['v6/configs/e10_final_training_config.json']})
    with open(OUT/'frozen_original_150.jsonl','w') as f:
        for r in frozen: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    config['actual_counts']={'total':len(frozen),'lookup':sum(r['task_type']=='lookup' for r in frozen),'calculate':sum(r['task_type']=='calculate' for r in frozen),
                             'operations_calculate':dict(Counter(r['operation'] for r in frozen if r['task_type']=='calculate')),
                             'chart_types':dict(Counter(r['chart_type'] for r in frozen)),
                             'datasets':dict(Counter(r['dataset'] for r in frozen)),
                             'template_families':dict(Counter(r['template_family'] for r in frozen)),
                             'unique_parents':len({r['parent_chart_id'] for r in frozen}),
                             'unique_original_ids':len({r['original_id'] for r in frozen})}
    assert config['actual_counts']['operations_calculate']==TARGET_OPS
    (OUT/'sampling_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    # distribution report
    import csv
    dist=[{'dimension':'task_type','value':k,'count':v} for k,v in Counter(r['task_type'] for r in frozen).items()]
    dist += [{'dimension':'operation','value':k,'count':v} for k,v in Counter(r['operation'] for r in frozen).items()]
    dist += [{'dimension':'chart_type','value':k,'count':v} for k,v in Counter(r['chart_type'] for r in frozen).items()]
    dist += [{'dimension':'template_family','value':k,'count':v} for k,v in Counter(r['template_family'] for r in frozen).items()]
    with open(REP/'distribution.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['dimension','value','count'],lineterminator='\n'); w.writeheader(); w.writerows(dist)
    print(json.dumps(config['actual_counts'],ensure_ascii=False,indent=2)); print('sample first5:',[(r['pair_id'],r['task_type'],r['operation'],r['original_question']) for r in frozen[:5]])
if __name__=='__main__': main()
