#!/usr/bin/env python3
"""Evaluate E10-A vs E11 checkpoint432 under frozen Direct protocol on all requested sets + keyword groups."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v7/reports/e11_eval'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import metric_v2 as mv

MODELS = ['E10_A', 'E11']
MODEL_NAMES = {'E10_A': 'E10-A', 'E11': 'E11'}
BOOT_B = 10000; SEED = 42
DS_GROUPS = ['stage3_original', 'stage3_paraphrase', 'stage3_sensitivity_148_original', 'stage3_sensitivity_148_paraphrase', 'h_full', 'h_lookup', 'dev300']
MAIN_SETS = {'stage3_original': 'stage3_original_150', 'stage3_paraphrase': 'stage3_paraphrase_150',
             'stage3_sensitivity_148_original': 'stage3_sensitivity_148_original',
             'stage3_sensitivity_148_paraphrase': 'stage3_sensitivity_148_paraphrase',
             'h_full': 'h_full_300', 'h_lookup': 'h_lookup_150', 'dev300': 'dev300_300'}
SERIES_RE = re.compile(r'\bseries\b', flags=re.I)
COLUMN_RE = re.compile(r'\bcolumn\b', flags=re.I)

def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

def loadl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')

def write_csv(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8'); return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader()
        for r in rows:
            w.writerow({k: ('|'.join(r[k]) if isinstance(r.get(k), list) else (json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), dict) else r.get(k))) for k in fields})

def rate(num, den): return (num / den if den else None)

def agg(items):
    n = len(items)
    def cnt(key): return sum(1 for x in items if x.get(key) is True)
    ev_items = [x for x in items if x.get('evidence_f1') is not None]
    ev_valid = [x for x in items if x.get('evidence_parse_valid') is True and x.get('evidence_f1') is not None]
    calc_items = [x for x in items if x.get('task_label') == 'calculate' and x.get('original_expression_exact_correct') is not None]
    lookup_items = [x for x in items if x.get('task_label') == 'lookup']
    gold_proc = [x for x in items if x.get('original_process_fidelity') is not None]
    def mean_vals(xs): return (sum(xs) / len(xs) if xs else None)
    return {
        'n': n, 'n_gold_process': len(gold_proc), 'n_gold_evidence': len(ev_items), 'n_evidence_valid': len(ev_valid),
        'n_calculate_expr': len(calc_items), 'n_lookup': len(lookup_items),
        'raw_process_coverage': rate(cnt('raw_process_coverage'), n),
        'raw_evidence_coverage': rate(cnt('raw_evidence_coverage'), n),
        'raw_expression_coverage': rate(cnt('raw_expression_coverage'), n),
        'raw_answer_coverage': rate(cnt('raw_answer_coverage'), n),
        'raw_plan_process_coverage': rate(cnt('raw_plan_process_coverage'), n),
        'parseable_process_coverage': rate(cnt('parseable_process_coverage'), n),
        'strict_format_rate': rate(cnt('strict_format_valid'), n),
        'process_parse_failure_given_generated': rate(sum(1 for x in items if x.get('process_parse_failure_given_generated') is True), cnt('raw_process_coverage')),
        'evidence_f1_all_samples': mean_vals([float(x['evidence_f1']) for x in ev_items]) if ev_items else None,
        'evidence_f1_valid_output': mean_vals([float(x['evidence_f1']) for x in ev_valid]) if ev_valid else None,
        'evidence_coverage': rate(cnt('evidence_parse_valid'), n),
        'expression_coverage': rate(cnt('expression_valid'), n),
        'answer_accuracy': rate(cnt('answer_correct'), n),
        'unit_accuracy': rate(cnt('unit_correct'), n),
        'original_expression_exact_accuracy': rate(sum(1 for x in calc_items if x.get('original_expression_exact_correct') is True), len(calc_items)) if calc_items else None,
        'aligned_expression_exact_accuracy': rate(sum(1 for x in calc_items if x.get('aligned_expression_exact_correct') is True), len(calc_items)) if calc_items else None,
        'expression_semantic_accuracy': rate(sum(1 for x in calc_items if x.get('expression_semantic_correct') is True), len(calc_items)) if calc_items else None,
        'expression_instance_accuracy': rate(sum(1 for x in calc_items if x.get('expression_instance_correct') is True), len(calc_items)) if calc_items else None,
        'lookup_empty_expression_accuracy': rate(sum(1 for x in lookup_items if x.get('expression_semantic_correct') is True), len(lookup_items)) if lookup_items else None,
        'original_process_fidelity': rate(sum(1 for x in gold_proc if x.get('original_process_fidelity') is True), len(gold_proc)) if gold_proc else None,
        'plan_aware_process_fidelity': rate(sum(1 for x in gold_proc if x.get('plan_aware_process_fidelity') is True), len(gold_proc)) if gold_proc else None,
        'semantic_process_fidelity': rate(sum(1 for x in gold_proc if x.get('semantic_process_fidelity') is True), len(gold_proc)) if gold_proc else None,
        'semantic_plan_aware_fidelity': rate(sum(1 for x in gold_proc if x.get('semantic_plan_aware_fidelity') is True), len(gold_proc)) if gold_proc else None,
        'plan_coverage': rate(sum(1 for x in items if x.get('plan_valid') is True), n),
        'avg_output_tokens': mean_vals([float(x['output_tokens']) for x in items if x.get('output_tokens') is not None]),
        'avg_latency_ms': mean_vals([float(x['latency_ms']) for x in items if x.get('latency_ms') is not None]),
    }

def item_value(x, metric):
    if metric == 'answer_accuracy': return float(bool(x.get('answer_correct')))
    if metric == 'unit_accuracy': return float(bool(x.get('unit_correct')))
    if metric == 'raw_process_coverage': return float(bool(x.get('raw_process_coverage')))
    if metric == 'parseable_process_coverage': return float(bool(x.get('parseable_process_coverage')))
    if metric == 'strict_format_rate': return float(bool(x.get('strict_format_valid')))
    if metric == 'evidence_f1_all_samples': return (float(x.get('evidence_f1')) if x.get('evidence_f1') is not None else None)
    if metric == 'evidence_coverage': return float(bool(x.get('evidence_parse_valid')))
    if metric == 'expression_coverage': return float(bool(x.get('expression_valid')))
    if metric == 'original_expression_exact_accuracy': return (float(bool(x.get('original_expression_exact_correct'))) if x.get('original_expression_exact_correct') is not None else None)
    if metric == 'aligned_expression_exact_accuracy': return (float(bool(x.get('aligned_expression_exact_correct'))) if x.get('aligned_expression_exact_correct') is not None else None)
    if metric == 'expression_semantic_accuracy': return (float(bool(x.get('expression_semantic_correct'))) if x.get('expression_semantic_correct') is not None else None)
    if metric == 'expression_instance_accuracy': return (float(bool(x.get('expression_instance_correct'))) if x.get('expression_instance_correct') is not None else None)
    if metric == 'original_process_fidelity': return (float(bool(x.get('original_process_fidelity'))) if x.get('original_process_fidelity') is not None else None)
    if metric == 'plan_aware_process_fidelity': return (float(bool(x.get('plan_aware_process_fidelity'))) if x.get('plan_aware_process_fidelity') is not None else None)
    if metric == 'semantic_process_fidelity': return (float(bool(x.get('semantic_process_fidelity'))) if x.get('semantic_process_fidelity') is not None else None)
    if metric == 'semantic_plan_aware_fidelity': return (float(bool(x.get('semantic_plan_aware_fidelity'))) if x.get('semantic_plan_aware_fidelity') is not None else None)
    if metric == 'plan_coverage': return float(bool(x.get('plan_valid')))
    raise KeyError(metric)

METRICS = ['answer_accuracy','unit_accuracy','raw_process_coverage','parseable_process_coverage','strict_format_rate',
           'evidence_f1_all_samples','evidence_coverage','expression_coverage','original_expression_exact_accuracy',
           'aligned_expression_exact_accuracy','expression_semantic_accuracy','expression_instance_accuracy',
           'original_process_fidelity','plan_aware_process_fidelity','semantic_process_fidelity','semantic_plan_aware_fidelity','plan_coverage']
MAIN_FOR_REPORT = ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','evidence_f1_valid_output',
                   'original_process_fidelity','semantic_process_fidelity','plan_aware_process_fidelity',
                   'semantic_plan_aware_fidelity','original_expression_exact_accuracy','expression_semantic_accuracy',
                   'expression_instance_accuracy','answer_accuracy','unit_accuracy','strict_format_rate','plan_coverage']

def boot_ci(diffs, parents, seed=SEED, B=BOOT_B):
    diffs = np.asarray(diffs, dtype=float)
    cl = defaultdict(list)
    for i, p in enumerate(parents): cl[p].append(i)
    clusters = list(cl.values()); k = len(clusters)
    sums = np.array([diffs[idx].sum() for idx in clusters], dtype=float)
    ns = np.array([len(idx) for idx in clusters], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    vals = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
    return float(diffs.mean()) if len(diffs) else None, float(np.percentile(vals, 2.5)) if len(diffs) else None, float(np.percentile(vals, 97.5)) if len(diffs) else None, k

def paired_values(items_a, items_b, ids, metric):
    a=[]; b=[]; use=[]; pars=[]
    for pid in ids:
        x=items_a[pid]; y=items_b[pid]
        va=item_value(x,metric); vb=item_value(y,metric)
        if va is None or vb is None: continue
        a.append(va); b.append(vb); use.append(pid); pars.append(x['parent_chart_id'])
    if not use: return None
    return a,b,use,pars

def comparison_row(model_a, items_a, model_b, items_b, dataset, ids, metric, mtype):
    vals = paired_values(items_a, items_b, ids, metric)
    if vals is None: return None
    a,b,use,pars = vals
    delta,lo,hi,k = boot_ci(np.array(b)-np.array(a), pars)
    corr=deg=disc=0; p=1.0; stat=0.0
    if mtype == 'binary':
        aa=np.array(a,dtype=bool); bb=np.array(b,dtype=bool)
        corr=int(np.sum((~aa)&bb)); deg=int(np.sum(aa&(~bb))); disc=corr+deg
        p=float(binomtest(corr,disc,0.5,alternative='two-sided').pvalue) if disc else 1.0
        stat=float((abs(corr-deg)-1)**2/disc) if disc else 0.0
    return {'comparison': f'{MODEL_NAMES[model_b]}_minus_{MODEL_NAMES[model_a]}', 'model_a': model_a, 'model_b': model_b,
            'dataset': dataset, 'metric': metric, 'metric_type': mtype, 'n': len(use), 'model_a_value': float(np.mean(a)), 'model_b_value': float(np.mean(b)),
            'delta_b_minus_a': delta, 'ci95_low': lo, 'ci95_high': hi, 'bootstrap_B': BOOT_B, 'bootstrap_seed': SEED,
            'n_clusters': k, 'cluster_unit': 'parent_chart_id', 'mcnemar_corrected': corr if mtype=='binary' else None,
            'mcnemar_degraded': deg if mtype=='binary' else None, 'mcnemar_p_exact': p if mtype=='binary' else None,
            'mcnemar_statistic': stat if mtype=='binary' else None}

def keyword_flags(q):
    hs=bool(SERIES_RE.search(str(q or ''))); hc=bool(COLUMN_RE.search(str(q or '')))
    return hs,hc

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold = loadl(OUT/'gold_eval_1050.jsonl')
    gold_by = {g['eval_id']: g for g in gold}
    manifest = loadl(OUT/'manifests/e11_direct_1050.jsonl')
    man_by = {r['id']: r for r in manifest}
    e10_rows = {r['eval_id']: r for r in loadl(OUT/'e10a_reused_predictions_1050.jsonl')}
    e11_path = ROOT/'v7/runs/e11_eval/e11_direct_all/predictions.jsonl'
    if not e11_path.exists():
        raise FileNotFoundError(e11_path)
    e11_raw = loadl(e11_path)
    if len(e11_raw)!=1050 or {p['id'] for p in e11_raw}!=set(gold_by):
        raise ValueError(f'E11 inference ID/count mismatch: n={len(e11_raw)}')
    e11_by={p['id']:p for p in e11_raw}
    # Validate E11 config/run
    rc_path=ROOT/'v7/runs/e11_eval/e11_direct_all/run_config.json'; rc=json.loads(rc_path.read_text())
    freeze=json.loads((OUT/'manifest_freeze.json').read_text())
    e11_adapter=sha(ROOT/'v7/runs/full_e11_a_s42/checkpoint-432/adapter_model.safetensors')
    checks={
      'e10_reuse_records_1050': len(e10_rows)==1050 and set(e10_rows)==set(gold_by),
      'e11_records_1050': len(e11_raw)==1050 and set(e11_by)==set(gold_by),
      'e11_no_errors_truncation': all(p.get('error') in (None,'') and p.get('truncated') is False and str(p.get('raw_output') or '').strip() for p in e11_raw),
      'e11_run_adapter_sha': rc.get('adapter_sha256')==e11_adapter==freeze['models']['E11']['adapter_sha256'],
      'e11_run_config_match': rc.get('do_sample') is False and rc.get('max_new_tokens')==512 and rc.get('attn_implementation')=='sdpa' and rc.get('image_max_pixels')==16777216 and rc.get('image_min_pixels')==65536 and rc.get('record_prompt') is True and rc.get('manifest_sha256')==freeze['files']['e11_manifest_sha256'],
      'e11_ids_questions_images_match': all(e11_by[i].get('question')==g['question'] and e11_by[i].get('image')==g['image'] and str(e11_by[i].get('gold'))==str(g['gold_answer']) for i,g in gold_by.items()),
      'e10_questions_images_match': all(e10_rows[i].get('question')==g['question'] and e10_rows[i].get('image')==g['image'] and str(e10_rows[i].get('gold_answer'))==str(g['gold_answer']) for i,g in gold_by.items()),
    }
    sm=json.loads((OUT/'smoke_validation.json').read_text()) if (OUT/'smoke_validation.json').exists() else {'all_pass':False}
    checks['smoke_all_pass']=bool(sm.get('all_pass'))
    if not all(checks.values()):
        raise AssertionError({k:v for k,v in checks.items() if not v})
    # Score both models and write per-model-dataset enriched predictions (full raw_output)
    scored={}; pred_dir=OUT/'predictions'
    for model in MODELS:
        scored[model]={}
        for g in gold:
            gid=g['eval_id']
            if model=='E10_A':
                raw=e10_rows[gid]['raw_output']; q=e10_rows[gid]['question']; tokens=e10_rows[gid].get('output_tokens'); latency=e10_rows[gid].get('latency_ms')
            else:
                p=e11_by[gid]; raw=p.get('raw_output') or ''; q=p.get('question'); tokens=p.get('output_tokens'); latency=p.get('latency_ms')
            rec={'id':gid,'question':g['question'],'answer':g['gold_answer'],'evidence':g.get('gold_evidence'),'expression':g.get('gold_expression'),
                 '_task_label':None if g['task_type']=='natural' else g['task_type']}
            s=mv.score_raw_v2(rec,raw,'D2_training_prompt')
            item={'model':model,'model_name':MODEL_NAMES[model],'dataset':g['dataset'],'dataset_group':g['dataset'],'base_id':g['base_id'],'eval_id':gid,
                  'pair_id':g.get('pair_id',''),'parent_chart_id':g['parent_chart_id'],'image':g['image'],'question':g['question'],
                  'gold_answer':g['gold_answer'],'gold_evidence':g.get('gold_evidence'),'gold_expression':g.get('gold_expression'),
                  'task_type':g['task_type'],'operation':g.get('operation',''),'chart_type':g['chart_type'],'variant':g.get('variant','original'),
                  'sensitivity_eligible':g.get('sensitivity_eligible'),'raw_output':raw,
                  'output_tokens':tokens if tokens is not None else p.get('output_tokens') if model=='E11' else None,
                  'latency_ms':latency if latency is not None else p.get('latency_ms') if model=='E11' else None,
                  'source_prediction_kind':'reused_e10a_direct' if model=='E10_A' else 'fresh_e11_direct',**s}
            scored[model][gid]=item
        for ds in ['stage3_original','stage3_paraphrase','h_full','h_lookup','dev300']:
            rows=[scored[model][g['eval_id']] for g in gold if g['dataset']==ds]
            write_jsonl(pred_dir/model/f'{ds}.jsonl',rows)
    # dataset item id groups
    groups={}
    for ds in ['stage3_original','stage3_paraphrase','h_full','h_lookup','dev300']:
        groups[ds]=[g['eval_id'] for g in gold if g['dataset']==ds]
    groups['stage3_sensitivity_148_original']=[g['eval_id'] for g in gold if g['dataset']=='stage3_original' and g.get('sensitivity_eligible') is True]
    groups['stage3_sensitivity_148_paraphrase']=[g['eval_id'] for g in gold if g['dataset']=='stage3_paraphrase' and g.get('sensitivity_eligible') is True]
    # metrics table
    metric_rows=[]
    for model in MODELS:
        for dg in DS_GROUPS:
            items=[scored[model][i] for i in groups[dg]]
            m=agg(items)
            row={'model':model,'model_name':MODEL_NAMES[model],'dataset_group':dg,'dataset_label':MAIN_SETS.get(dg,dg),'n':m['n']}
            row.update({k:round(v,6) if isinstance(v,float) else v for k,v in m.items() if k!='n'})
            metric_rows.append(row)
    write_csv(OUT/'metrics.csv',metric_rows)
    # paired comparisons E11 vs E10-A per dataset/group and within-model Stage3 gaps/DID
    comp_rows=[]
    for dg in DS_GROUPS:
        ids=groups[dg]
        for metric in METRICS:
            # determine type
            binary = metric not in ('evidence_f1_all_samples',)
            # skip if no applicable pairs
            row=comparison_row('E10_A',scored['E10_A'],'E11',scored['E11'],dg,ids,metric,'binary' if binary else 'continuous')
            if row: comp_rows.append(row)
    write_csv(OUT/'paired_comparison.csv',comp_rows)
    # Stage3 paired original->paraphrase gaps + DID
    gap_rows=[]; did_rows=[]
    paired_sets={}
    e10_o={g['eval_id']:scored['E10_A'][g['eval_id']] for g in gold if g['dataset']=='stage3_original'}
    e10_p={g['eval_id']:scored['E10_A'][g['eval_id']] for g in gold if g['dataset']=='stage3_paraphrase'}
    e11_o={g['eval_id']:scored['E11'][g['eval_id']] for g in gold if g['dataset']=='stage3_original'}
    e11_p={g['eval_id']:scored['E11'][g['eval_id']] for g in gold if g['dataset']=='stage3_paraphrase'}
    s3_pairs=[g for g in gold if g['dataset']=='stage3_original']
    for scope, pair_scope in [('150',s3_pairs),('148',[g for g in s3_pairs if g.get('sensitivity_eligible') is True])]:
        pid_orig=[g['eval_id'] for g in pair_scope]
        pid_para=['stage3_paraphrase:'+g['base_id'] for g in pair_scope]
        parents=[g['parent_chart_id'] for g in pair_scope]
        for model,o,p in [('E10_A',e10_o,e10_p),('E11',e11_o,e11_p)]:
            for metric in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','evidence_f1_valid_output' if False else 'evidence_f1_all_samples','original_process_fidelity','semantic_process_fidelity','answer_accuracy','expression_semantic_accuracy']:
                if metric=='evidence_f1_all_samples': metric='evidence_f1_all_samples'
                # unique list
            for metric in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','original_process_fidelity','semantic_process_fidelity','answer_accuracy','expression_semantic_accuracy','expression_instance_accuracy']:
                aa=[]; bb=[]; use=[]
                for io,ip in zip(pid_orig,pid_para):
                    va=item_value(o[io],metric); vb=item_value(p[ip],metric)
                    if va is None or vb is None: continue
                    aa.append(va); bb.append(vb); use.append(io)
                if not use: continue
                delta,lo,hi,k=boot_ci(np.array(bb)-np.array(aa), [o[io]['parent_chart_id'] for io in use])
                # mcnemar for binary
                mtype='continuous' if metric=='evidence_f1_all_samples' else 'binary'
                corr=deg=pv=stat=None
                if mtype=='binary':
                    A=np.array(aa,dtype=bool); B=np.array(bb,dtype=bool); corr=int(np.sum((~A)&B)); deg=int(np.sum(A&(~B))); disc=corr+deg
                    pv=float(binomtest(corr,disc,0.5,alternative='two-sided').pvalue) if disc else 1.0; stat=float((abs(corr-deg)-1)**2/disc) if disc else 0.0
                gap_rows.append({'model':model,'scope':scope,'metric':metric,'metric_type':mtype,'n':len(use),'original_value':float(np.mean(aa)),'paraphrase_value':float(np.mean(bb)),
                                 'delta_paraphrase_minus_original':delta,'gap_original_minus_paraphrase':float(np.mean(aa)-np.mean(bb)),'ci95_low':lo,'ci95_high':hi,'bootstrap_B':BOOT_B,'bootstrap_seed':SEED,
                                 'mcnemar_corrected':corr,'mcnemar_degraded':deg,'mcnemar_p_exact':pv,'mcnemar_statistic':stat})
        # DID E11-E10A for sensitivity (gap reduction)
        for metric in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','original_process_fidelity','semantic_process_fidelity','answer_accuracy','expression_semantic_accuracy','expression_instance_accuracy']:
            A_o=[]; A_p=[]; E_o=[]; E_p=[]; use=[]; pars=[]
            for io,ip,g in zip(pid_orig,pid_para,pair_scope):
                va1=item_value(e10_o[io],metric); va2=item_value(e10_p[ip],metric); ve1=item_value(e11_o[io],metric); ve2=item_value(e11_p[ip],metric)
                if None in (va1,va2,ve1,ve2): continue
                A_o.append(va1); A_p.append(va2); E_o.append(ve1); E_p.append(ve2); use.append(io); pars.append(g['parent_chart_id'])
            if not use: continue
            dA=np.array(A_p)-np.array(A_o); dE=np.array(E_p)-np.array(E_o); did=dE-dA
            delta,lo,hi,k=boot_ci(did,pars)
            did_rows.append({'scope':scope,'metric':metric,'n':len(use),'E10A_delta_para_minus_orig':float(dA.mean()),'E11_delta_para_minus_orig':float(dE.mean()),
                             'DiD_E11_minus_E10A':delta,'ci95_low':lo,'ci95_high':hi,'bootstrap_B':BOOT_B,'bootstrap_seed':SEED,
                             'note':'positive DiD = E11 less negative sensitivity / smaller original-minus-paraphrase drop than E10-A' if metric!='evidence_f1_all_samples' else 'Evidence F1 all-sample mean difference-in-differences'})
    write_csv(OUT/'stage3_gap_and_did.csv',gap_rows)
    write_csv(OUT/'stage3_did.csv',did_rows)
    # Keyword group analysis
    def kw_metrics_rows(model, ds_name, ids, question_side, analysis_group, kw_group, items):
        m=agg(items)
        return {'analysis':analysis_group,'dataset':ds_name,'question_side':question_side,'model':model,'keyword_group':kw_group,
                'n':m['n'],'n_gold_evidence':m['n_gold_evidence'],'n_gold_process':m['n_gold_process'],
                'raw_process_coverage':m['raw_process_coverage'],'parseable_process_coverage':m['parseable_process_coverage'],
                'evidence_f1_all_samples':m['evidence_f1_all_samples'],'evidence_f1_valid_output':m['evidence_f1_valid_output'],
                'semantic_process_fidelity':m['semantic_process_fidelity'],'answer_accuracy':m['answer_accuracy'],
                'original_expression_exact_accuracy':m['original_expression_exact_accuracy'],'expression_semantic_accuracy':m['expression_semantic_accuracy'],
                'original_process_fidelity':m['original_process_fidelity'],'strict_format_rate':m['strict_format_rate']}
    kw_rows=[]
    per_ds_side=[('stage3_original_150','stage3_original','original'),('stage3_paraphrase_150','stage3_paraphrase','paraphrase'),
                 ('h_full_300','h_full','original'),('h_lookup_150','h_lookup','original'),('dev300_300','dev300','original')]
    for label,ds,side in per_ds_side:
        ids=groups[ds]
        for model in MODELS:
            for kg in ['contains_series','contains_column','contains_neither','contains_both']:
                sel=[]
                for gid in ids:
                    g=gold_by[gid]; hs,hc=keyword_flags(g['question'])
                    ok={'contains_series':hs,'contains_column':hc,'contains_neither':(not hs and not hc),'contains_both':(hs and hc)}[kg]
                    if ok: sel.append(gid)
                if not sel: continue
                kw_rows.append(kw_metrics_rows(model,label,sel,side,'per_dataset',kg,[scored[model][i] for i in sel]))
    # Stage3 paired transition groups
    for scope,sub in [('150',s3_pairs),('148',[g for g in s3_pairs if g.get('sensitivity_eligible') is True])]:
        group_defs=Counter()
        members=defaultdict(list)
        for g in sub:
            orig=g['question']; para=gold_by['stage3_paraphrase:'+g['base_id']]['question']
            os_,oc=keyword_flags(orig); ps,pc=keyword_flags(para)
            conds={
              'series_disappeared': os_ and not ps,
              'column_disappeared': oc and not pc,
              'any_keyword_disappeared': (os_ or oc) and not (ps or pc),
              'both_absent_original_and_paraphrase': (not os_ and not oc) and (not ps and not pc),
            }
            for name,ok in conds.items():
                if ok: members[name].append(g)
        for kg,gs in members.items():
            for side,ds_key,idfn in [('original','stage3_original_150',lambda g:g['eval_id']),('paraphrase','stage3_paraphrase_150',lambda g:'stage3_paraphrase:'+g['base_id'])]:
                ids=[idfn(g) for g in gs]
                for model in MODELS:
                    kw_rows.append(kw_metrics_rows(model,ds_key,ids,side,f'stage3_paired_transition_{scope}',kg,[scored[model][i] for i in ids]))
    write_csv(OUT/'keyword_group_analysis.csv',kw_rows)
    # Target table
    m_by={(r['model'],r['dataset_label']):r for r in metric_rows}
    targets=[]
    specs=[
      ('rewritten_effective_process_coverage','stage3_paraphrase_150','parseable_process_coverage',0.75,'≥'),
      ('rewritten_evidence_f1_all_samples','stage3_paraphrase_150','evidence_f1_all_samples',0.60,'≥'),
      ('rewritten_semantic_process_accuracy','stage3_paraphrase_150','semantic_process_fidelity',None,'显著提升（相对 E10-A）'),
      ('rewritten_answer_accuracy','stage3_paraphrase_150','answer_accuracy',0.92,'≥'),
      ('original_answer_accuracy','stage3_original_150','answer_accuracy',0.92,'≥'),
      ('dev300_direct_answer_accuracy','dev300_300','answer_accuracy',0.76,'≥'),
    ]
    for name,ds,metric,target,op in specs:
        a=m_by[('E10_A',ds)][metric]; b=m_by[('E11',ds)][metric]
        met=(b>=target) if target is not None else None
        targets.append({'target':name,'dataset':ds,'metric':metric,'e10a_baseline':a,'e11_value':b,'delta_e11_minus_e10a':(b-a if a is not None and b is not None else None),'threshold':target,'rule':op,'threshold_met':met})
    write_csv(OUT/'target_evaluation.csv',targets)
    # manifest/output files
    files={
      'gold_eval_1050.jsonl':sha(OUT/'gold_eval_1050.jsonl'),'e10a_reused_predictions_1050.jsonl':sha(OUT/'e10a_reused_predictions_1050.jsonl'),
      'manifest_freeze.json':sha(OUT/'manifest_freeze.json'),'reuse_validation.json':sha(OUT/'reuse_validation.json'),
      'smoke_validation.json':sha(OUT/'smoke_validation.json'),'metrics.csv':sha(OUT/'metrics.csv'),
      'paired_comparison.csv':sha(OUT/'paired_comparison.csv'),'stage3_gap_and_did.csv':sha(OUT/'stage3_gap_and_did.csv'),
      'stage3_did.csv':sha(OUT/'stage3_did.csv'),'keyword_group_analysis.csv':sha(OUT/'keyword_group_analysis.csv'),'target_evaluation.csv':sha(OUT/'target_evaluation.csv')}
    for model in MODELS:
        for f in sorted((pred_dir/model).glob('*.jsonl')): files[str(f.relative_to(OUT))]=sha(f)
    manifest_out={'schema':'v7_e11_eval_manifest_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
        'status':'e11_eval_complete_pending_report','models':{'E10_A':{'adapter':'v6/runs/full_e10_a_s42/checkpoint-432','adapter_sha256':freeze['models']['E10_A']['adapter_sha256'],'prediction_source':'reused_r10a_stage3_and_stage1_direct'},
        'E11':{'adapter':'v7/runs/full_e11_a_s42/checkpoint-432','adapter_sha256':freeze['models']['E11']['adapter_sha256'],'prediction_source':'fresh_inference_1050'}},
        'protocol':freeze['protocol'],'datasets':freeze['datasets'],'total_prediction_records':2100,'checks':checks,
        'smoke_all_pass':bool(sm.get('all_pass')),'sources':{'e11_raw_predictions':'v7/runs/e11_eval/e11_direct_all/predictions.jsonl','e11_raw_predictions_sha256':sha(e11_path),'e11_run_config':'v7/runs/e11_eval/e11_direct_all/run_config.json','e11_run_config_sha256':sha(rc_path),'e10a_reused_sha256':freeze['files']['e10a_reused_sha256']},
        'output_sha256':files,'evaluation_files':{'evaluate_e11.py':sha(ROOT/'v7/scripts/evaluate_e11.py'),'metric_v2.py':sha(ROOT/'v7/scripts/metric_v2.py')},
        'boundary':{'no_training_during_eval':True,'no_clean_official_holdout':True,'seen_diagnostics_only':True,'no_weight_upload':True},
        'note':'E10-A predictions reused only after full source/config/prompt/adapter checks; E11 newly inferred 1050 items. No final test/holdout access.'}
    (OUT/'evaluation_manifest.json').write_text(json.dumps(manifest_out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checks':checks,'metrics_count':len(metric_rows),'comparison_rows':len(comp_rows),'gap_rows':len(gap_rows),'did_rows':len(did_rows),'keyword_rows':len(kw_rows),'targets':targets},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
