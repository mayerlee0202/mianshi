import unittest
import sys,json
from pathlib import Path
from chart_eval import evaluate
ROOT=Path(__file__).resolve().parents[1]
def ls(n):return [json.loads(l) for l in (ROOT/"v4"/n).read_text(encoding="utf8").splitlines() if l]
def data(n):return ls("data/clean_final/"+n+".jsonl")

import test_chart_eval as tests
from chart_eval import evaluate
unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(tests))
h=ls('manifests/v3/h_full_P2.jsonl')
def fmt(x,ex=None):
 es='; '.join(f"{e['id']}={e['category']}|{e['series']}|{e['value']}|{e['unit']}" for e in x['evidence'])
 return f"<evidence>{es}</evidence><expression>{ex or x['expression']}</expression><answer>{x['answer']}</answer>"
def count(result):
 return {k:sum(int(r[k]==1) for r in result) for k in result[0] if k not in ['pred_operation']}
def score(items):
 return count([evaluate(t,x) for t,x in items])
out={}
A=tests.ROWS
out['train']=score([(t['messages'][1]['content'],A[o['sample_id']]) for t,o in zip(data('E7'),data('order'))])
out['H']=score([(fmt(x),x) for x in h])
for op,ex in [('ratio','b/a'),('difference','b-a')]:
 rows=[x for x in h if x['operation']==op and x['evidence'][0]['value']!=x['evidence'][1]['value']]
 out[op]=[len(rows),score([(fmt(x,ex),x) for x in rows])]
print(out)
print('abs',score([(fmt(x,'abs(a-b)'),x) for x in h if x['operation']=='difference']))
for n in ['v3/val_selection_P1','v3/h_full_P2']:
 print(n,sum('a=<series>,<category>' in t['prompt'] for t in ls('manifests/'+n+'.jsonl')))
for t in ['<evidence></evidence><expression></expression><answer>yes</answer>','<answer>yes</answer>']:
 print(evaluate(t,{'answer':'yes'}))
print('unit',evaluate('<answer>6 billion</answer>',{'answer':'6 million'},prompt='P0'))
print('malformed',evaluate(fmt(h[0],'a+missing'),h[0]))
print('precision',sum(evaluate(tests.target(r),r)['evidence_f1']<1 for r in A.values()))
assert out['ratio'][1]['direction_aware_operation_accuracy']==0 and out['difference'][1]['execution_consistency']==0, "Direction or consistency check failed"