import sys,json,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
from chart_eval import evaluate
from select_checkpoint import eval_one
def load(name):
    return [json.loads(t) for t in (root/'v4/manifests/v3'/name).read_text(encoding='utf8').splitlines() if t.strip()]
v=load('val_selection_P1.jsonl')
src={r['id']:r for r in v}
assert len(src)==300
failed=[]
with tempfile.TemporaryDirectory() as tmp:
    for label,rows in [('incomplete',v[:1]),('duplicate',v[:1]*300)]:
        path=Path(tmp)/'pred.jsonl'
        path.write_text(''.join(json.dumps(dict(id=r['id'],raw_output='<answer>'+str(r['answer'])+'</answer>'))+chr(10) for r in rows),encoding='utf8')
        try:
            out=eval_one(path,src,'P0')
        except (ValueError,AssertionError,SystemExit):
            continue
        if out.get('answer_accuracy') is not None and out.get('eligible',True):
            failed.append(label)
            print(label,out)
h=load('h_full_P2.jsonl')
for op,expr in [('sum','a+a'),('average','(a+a)/2'),('difference','abs(a-b)')]:
    rows=[x for x in h if x['operation']==op and x['evidence'][0]['value']!=x['evidence'][1]['value']]
    n=0
    for r in rows:
        es='; '.join(f"{e['id']}={e['category']}|{e['series']}|{e['value']}|{e['unit']}" for e in r['evidence'])
        t=f"<evidence>{es}</evidence><expression>{expr}</expression><answer>{r['answer']}</answer>"
        n+=int(evaluate(t,r,prompt='P2')['direction_aware_operation_accuracy'])
    print(expr,n,len(rows))
    if op!='difference' and n:failed.append(expr)
if failed:raise SystemExit('Failed: '+str(failed))
