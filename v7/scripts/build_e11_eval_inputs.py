#!/usr/bin/env python3
"""Build frozen E11 eval matrix (Direct protocol) and validate E10-A reuse."""
import hashlib, json, math, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_eval'; MAN=OUT/'manifests'
sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'v7/scripts')); sys.path.insert(0,str(ROOT/'v6/scripts'))
from chart_eval import get_tag

def sha(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def sha_text(s): return hashlib.sha256(str(s).encode('utf-8')).hexdigest()
def loadl(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def write_jsonl(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')

MODEL_BASE=str(ROOT/'qwen/Qwen3-VL-2B-Instruct')
E10_ADAPTER='v6/runs/full_e10_a_s42/checkpoint-432'
E11_ADAPTER='v7/runs/full_e11_a_s42/checkpoint-432'
E11_ADAPTER_SHA=sha(ROOT/E11_ADAPTER/'adapter_model.safetensors')
E11_ADAPTER_CFG_SHA=sha(ROOT/E11_ADAPTER/'adapter_config.json')
E10_ADAPTER_SHA=sha(ROOT/E10_ADAPTER/'adapter_model.safetensors')
E10_ADAPTER_CFG_SHA=sha(ROOT/E10_ADAPTER/'adapter_config.json')
DIRECT_SUFFIX='Answer the question using the chart.'
DIRECT_PROMPT=lambda q: f'{q}\n{DIRECT_SUFFIX}'

def build_gold():
    stage3=loadl(ROOT/'v6/data/e10_stage3/final/paired_eval_150.jsonl')
    hfull=loadl(ROOT/'v4/data/h_full_300.jsonl')
    hlookup=loadl(ROOT/'v6/manifests/h_lookup.jsonl')
    dev=loadl(ROOT/'data/processed/dev_300/dev_300.jsonl')
    rows=[]
    for r in stage3:
        base={'pair_id':r['pair_id'],'parent_chart_id':r['parent_chart_id'],'image':r['image'],'chart_type':r['chart_type'],
              'task_type':r['task_type'],'operation':r['operation'],'template_family':r['template_family'],
              'gold_answer':r['gold_answer'],'gold_evidence':r['gold_evidence'],'gold_expression':r['gold_expression'],
              'sensitivity_eligible':r['sensitivity_eligible'],'source':'synthetic_h_stage3'}
        rows.append({**base,'dataset':'stage3_original','base_id':r['pair_id'],'eval_id':'stage3_original:'+r['pair_id'],
                     'variant':'original','question':r['original_question']})
        rows.append({**base,'dataset':'stage3_paraphrase','base_id':r['pair_id'],'eval_id':'stage3_paraphrase:'+r['pair_id'],
                     'variant':'paraphrase','question':r['final_paraphrase']})
    for r in hfull:
        rows.append({'dataset':'h_full','base_id':r['id'],'eval_id':'h_full:'+r['id'],'variant':'original','question':r['question'],
                     'parent_chart_id':r['parent_chart_id'],'image':r['image'],'chart_type':r['chart_type'],'task_type':'calculate',
                     'operation':r.get('operation',''),'template_family':r.get('template_family_id',''),'gold_answer':r['answer'],
                     'gold_evidence':r['evidence'],'gold_expression':r['expression'],'sensitivity_eligible':None,'source':r.get('source','synthetic_h')})
    for r in hlookup:
        rows.append({'dataset':'h_lookup','base_id':r['id'],'eval_id':'h_lookup:'+r['id'],'variant':'original','question':r['question'],
                     'parent_chart_id':r['parent_chart_id'],'image':r['image'],'chart_type':r['chart_type'],'task_type':'lookup',
                     'operation':'lookup','template_family':r.get('template_family',''),'gold_answer':r['answer'],
                     'gold_evidence':r['evidence'],'gold_expression':r.get('expression',''),'sensitivity_eligible':None,'source':r.get('source','synthetic_h_lookup')})
    for r in dev:
        rows.append({'dataset':'dev300','base_id':r['id'],'eval_id':'dev300:'+r['id'],'variant':'original','question':r['question'],
                     'parent_chart_id':r.get('image_sha256') or r['chart_id'],'image':r['image'],'chart_type':r['chart_type'],'task_type':'natural',
                     'operation':'','template_family':'','gold_answer':r['answer'],'gold_evidence':None,'gold_expression':None,
                     'sensitivity_eligible':None,'source':r.get('source','human')})
    return rows

def main():
    OUT.mkdir(parents=True,exist_ok=True); MAN.mkdir(parents=True,exist_ok=True)
    gold=build_gold()
    counts=Counter(r['dataset'] for r in gold)
    if counts!=Counter({'stage3_original':150,'stage3_paraphrase':150,'h_full':300,'h_lookup':150,'dev300':300}) or len(gold)!=1050:
        raise ValueError(counts)
    if len({r['eval_id'] for r in gold})!=1050: raise ValueError('eval id duplicate')
    # E10-A source predictions
    e10_rows=[]; src_info={}; errors=[]
    stage3_final={r['pair_id']:r for r in loadl(ROOT/'v6/data/e10_stage3/final/paired_eval_150.jsonl')}
    src_map={
      'stage3_original': ROOT/'v6/reports/e10_stage3/paired_eval/predictions/E10_A_original.jsonl',
      'stage3_paraphrase': ROOT/'v6/reports/e10_stage3/paired_eval/predictions/E10_A_paraphrase.jsonl',
      'h_full': ROOT/'v6/reports/e10_stage1_eval/predictions/E10_A/h_full_direct.jsonl',
      'h_lookup': ROOT/'v6/reports/e10_stage1_eval/predictions/E10_A/h_lookup_direct.jsonl',
      'dev300': ROOT/'v6/reports/e10_stage1_eval/predictions/E10_A/dev300_direct.jsonl',
    }
    rc_paths={'stage3_original':ROOT/'v6/runs/e10_stage1_eval/e10a_direct/run_config.json',
              'stage3_paraphrase':ROOT/'v6/runs/e10_stage3_eval/e10a_paraphrase/run_config.json',
              'h_full':ROOT/'v6/runs/e10_stage1_eval/e10a_direct/run_config.json',
              'h_lookup':ROOT/'v6/runs/e10_stage1_eval/e10a_direct/run_config.json',
              'dev300':ROOT/'v6/runs/e10_stage1_eval/e10a_direct/run_config.json'}
    for ds,path in src_map.items():
        rows=loadl(path); pred_by={}
        for r in rows:
            key=r.get('pair_id') if ds.startswith('stage3') else r.get('id')
            if key in pred_by: errors.append(f'dup_pred_key:{ds}:{key}')
            pred_by[key]=r
        targets=[g for g in gold if g['dataset']==ds]
        missing=[g['base_id'] for g in targets if g['base_id'] not in pred_by]
        extra=sorted(set(pred_by)-{g['base_id'] for g in targets})
        good=0; raw_ok=0; prompt_ok=0
        for g in targets:
            p=pred_by.get(g['base_id'])
            if p is None: continue
            raw=str(p.get('raw_output') or '')
            q=p.get('question')
            # stage3 enriched row question; stage1 row question
            prompt=DIRECT_PROMPT(g['question']); psha=sha_text(prompt)
            c_id=(p.get('pair_id')==g['base_id']) if ds.startswith('stage3') else (p.get('id')==g['base_id'])
            c_raw=bool(raw.strip()) and p.get('error') in (None,'')
            c_prompt=(p.get('prompt_sha256')==psha) and q==g['question']
            c_img=p.get('image')==g['image']
            c_gold=(str(p.get('gold_answer'))==str(g['gold_answer'])) if ds.startswith('stage3') else (str(p.get('gold'))==str(g['gold_answer']))
            if ds.startswith('stage3'):
                c_adapter=True
            else:
                c_adapter=(p.get('adapter_sha256')==E10_ADAPTER_SHA and p.get('adapter_config_sha256')==E10_ADAPTER_CFG_SHA and p.get('model_base')==MODEL_BASE)
            if c_id and c_img and c_gold and c_adapter: good+=1
            if c_raw: raw_ok+=1
            if c_prompt: prompt_ok+=1
            if not (c_id and c_img and c_prompt and c_gold and c_raw and c_adapter):
                errors.append({'dataset':ds,'base_id':g['base_id'],'checks':{'id':c_id,'image':c_img,'prompt':c_prompt,'gold':c_gold,'raw':c_raw,'adapter':c_adapter}})
            e10_rows.append({'eval_id':g['eval_id'],'dataset':ds,'base_id':g['base_id'],'raw_output':raw,'question':g['question'],
                             'prompt_sha256':p.get('prompt_sha256'),'source_file':str(path.relative_to(ROOT)),
                             'source_id':p.get('id'),'parent_chart_id':g['parent_chart_id'],'image':g['image'],
                             'gold_answer':g['gold_answer'],'gold_evidence':g.get('gold_evidence'),'gold_expression':g.get('gold_expression'),
                             'task_type':g['task_type'],'operation':g['operation'],'chart_type':g['chart_type'],
                             'variant':g['variant'],'sensitivity_eligible':g.get('sensitivity_eligible')})
        rc=json.loads(rc_paths[ds].read_text())
        rc_ok=(rc.get('adapter_sha256')==E10_ADAPTER_SHA and rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and
               rc.get('attn_implementation')=='sdpa' and rc.get('image_max_pixels')==16777216 and rc.get('image_min_pixels')==65536 and rc.get('record_prompt') is True)
        src_info[ds]={'source':str(path.relative_to(ROOT)),'source_sha256':sha(path),'n_source':len(rows),'n_eval':len(targets),
                      'missing':missing[:5],'extra':extra[:5],'n_full_checks_ok':good,'n_raw_ok':raw_ok,'n_prompt_ok':prompt_ok,
                      'run_config':str(rc_paths[ds].relative_to(ROOT)),'run_config_sha256':sha(rc_paths[ds]),'run_config_ok':rc_ok}
        if missing or extra: errors.append({'dataset':ds,'missing':missing[:5],'extra':extra[:5]})
    e10_ok=not errors and len(e10_rows)==1050 and all(v['run_config_ok'] and v['n_full_checks_ok']==v['n_eval'] and v['n_raw_ok']==v['n_eval'] and v['n_prompt_ok']==v['n_eval'] for v in src_info.values())
    # E11 inference manifest (1050)
    manifest=[]
    for g in gold:
        prompt=DIRECT_PROMPT(g['question'])
        manifest.append({'id':g['eval_id'],'eval_id':g['eval_id'],'dataset_group':g['dataset'],'base_id':g['base_id'],
                         'pair_id':g.get('pair_id',''),'original_id':g['base_id'],'parent_chart_id':g['parent_chart_id'],
                         'chart_id':g['parent_chart_id'],'image':g['image'],'question':g['question'],'answer':g['gold_answer'],
                         'gold':g['gold_answer'],'source':g.get('source',''),'chart_type':g['chart_type'],'task_type':g['task_type'],
                         'operation':g['operation'],'variant':g['variant'],'prompt':prompt,'prompt_sha256':sha_text(prompt)})
    man_path=MAN/'e11_direct_1050.jsonl'; write_jsonl(man_path,manifest)
    lookup_first=next(r for r in manifest if r['dataset_group']=='h_lookup')
    hlookup3=[r for r in manifest if r['dataset_group']=='h_lookup'][:3]
    hfull3=[r for r in manifest if r['dataset_group']=='h_full'][:3]
    smoke=hlookup3+hfull3
    smoke_path=MAN/'smoke_6_direct.jsonl'; write_jsonl(smoke_path,smoke)
    write_jsonl(OUT/'gold_eval_1050.jsonl',gold)
    write_jsonl(OUT/'e10a_reused_predictions_1050.jsonl',e10_rows)
    # E11 config / adapter
    e11_rc=json.loads((ROOT/'v7/runs/full_e11_a_s42/args.json').read_text())
    e11_train_report=json.loads((ROOT/'v7/reports/e11_training/training_report.json').read_text())
    manifest_freeze={
      'schema':'v7_e11_eval_manifest_frozen_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
      'status':'frozen_before_E11_inference','models':{
        'E10_A':{'adapter':'v6/runs/full_e10_a_s42/checkpoint-432','adapter_sha256':E10_ADAPTER_SHA,'adapter_config_sha256':E10_ADAPTER_CFG_SHA},
        'E11':{'adapter':'v7/runs/full_e11_a_s42/checkpoint-432','adapter_sha256':E11_ADAPTER_SHA,'adapter_config_sha256':E11_ADAPTER_CFG_SHA,'training_report':'v7/reports/e11_training/training_report.json','training_all_pass':e11_train_report.get('all_pass')}},
      'protocol':{'name':'Direct','prompt':'{question}\\n'+DIRECT_SUFFIX,'base_model':MODEL_BASE,'torch_dtype':'bfloat16','attn_implementation':'sdpa','do_sample':False,'max_new_tokens':512,'image_max_pixels':16777216,'image_min_pixels':65536,'record_prompt':True,'same_chat_template':True,'no_plan_evidence_expression_instruction':True},
      'datasets':dict(counts),'total_eval_items':1050,'total_models':2,'total_prediction_records_planned':2100,
      'primary_sets':['stage3_original','stage3_paraphrase','stage3_sensitivity_148','h_full','h_lookup','dev300'],
      'e10a_reuse_ok':e10_ok,'reuse_source_info':src_info,'reuse_errors':errors[:20],
      'files':{'gold_eval':'v7/reports/e11_eval/gold_eval_1050.jsonl','gold_eval_sha256':sha(OUT/'gold_eval_1050.jsonl'),
               'e10a_reused':str((OUT/'e10a_reused_predictions_1050.jsonl').relative_to(ROOT)),'e10a_reused_sha256':sha(OUT/'e10a_reused_predictions_1050.jsonl'),
               'e11_manifest':'v7/reports/e11_eval/manifests/e11_direct_1050.jsonl','e11_manifest_sha256':sha(man_path),
               'smoke_manifest':'v7/reports/e11_eval/manifests/smoke_6_direct.jsonl','smoke_manifest_sha256':sha(smoke_path)},
      'boundary':{'no_training_during_eval':True,'no_clean_official_chartqapro_holdout':True,'E10_A_predictions_reused_only_after_checks':True,'E11_predictions_fresh':True}
    }
    (OUT/'manifest_freeze.json').write_text(json.dumps(manifest_freeze,ensure_ascii=False,indent=2)+'\n')
    (OUT/'reuse_validation.json').write_text(json.dumps({'all_pass':e10_ok,'errors':errors[:30],'source_info':src_info,'e10_n':len(e10_rows),'e11_adapter_sha256':E11_ADAPTER_SHA},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'all_reuse_ok':e10_ok,'n_gold':len(gold),'counts':dict(counts),'n_e10':len(e10_rows),'n_manifest':len(manifest),'smoke_ids':[r['id'] for r in smoke],'manifest_sha256':sha(man_path)},ensure_ascii=False,indent=2))
    if not e10_ok: raise SystemExit(1)

if __name__=='__main__': main()
