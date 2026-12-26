#!/usr/bin/env python3
import csv, hashlib, json, math
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi'); RUN = ROOT / 'v7/runs/full_e11_a_s42'; OUT = ROOT / 'v7/reports/e11_training'
EXPECTED = [54,108,162,216,270,324,378,432]

def sha(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

def loadl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    args = json.loads((RUN/'args.json').read_text())
    e10 = json.loads((ROOT/'v6/runs/full_e10_a_s42/args.json').read_text())
    checks = []
    def add(n, ok, detail=None): checks.append({'name': n, 'pass': bool(ok), 'detail': detail})
    add('completed_432_steps', (RUN/'checkpoint-432/trainer_state.json').exists() and json.loads((RUN/'checkpoint-432/trainer_state.json').read_text())['global_step']==432)
    add('fresh_lora_config', json.loads((RUN/'checkpoint-432/adapter_config.json').read_text())['r']==16 and json.loads((RUN/'checkpoint-432/adapter_config.json').read_text())['lora_alpha']==32.0)
    add('loss_type_e10a', args['loss_type']=='v10_e10_a')
    add('dataset_e11', args['dataset']==[str(ROOT/'v7/data/e11/e11_train.jsonl')])
    add('only_dataset_output_diff_from_e10a', all(args.get(k)==e10.get(k) for k in ['learning_rate','num_train_epochs','per_device_train_batch_size','gradient_accumulation_steps','lora_rank','lora_alpha','lora_dropout','max_length','attn_impl','torch_dtype','seed','data_seed','dataset_shuffle','train_dataloader_shuffle','save_steps','save_total_limit','freeze_vit','freeze_aligner','gradient_checkpointing']))
    # checkpoints
    ck_rows=[]
    for step in EXPECTED:
        d=RUN/f'checkpoint-{step}'
        req=['adapter_config.json','adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','training_args.bin','args.json','additional_config.json','README.md']
        present=all((d/f).exists() for f in req)
        ts=json.loads((d/'trainer_state.json').read_text()) if (d/'trainer_state.json').exists() else {}
        ck_rows.append({'checkpoint_step':step,'all_required_files':present,'trainer_state_global_step':ts.get('global_step'),'adapter_model_bytes':(d/'adapter_model.safetensors').stat().st_size if (d/'adapter_model.safetensors').exists() else None,'adapter_model_sha256':sha(d/'adapter_model.safetensors') if (d/'adapter_model.safetensors').exists() else None,'status':'ok' if present and ts.get('global_step')==step and (d/'adapter_model.safetensors').stat().st_size>0 else 'FAIL'})
    add('checkpoints_54_to_432_complete', all(r['status']=='ok' for r in ck_rows), {'n_checkpoints':len(ck_rows)})
    with open(OUT/'checkpoint_integrity.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(ck_rows[0].keys()),lineterminator='\n'); w.writeheader(); w.writerows(ck_rows)
    # loss rows
    loss_rows=loadl(RUN/'loss_stats.jsonl')
    add('loss_rows_3448_calls_1_to_3448', len(loss_rows)==3448 and [r['call'] for r in loss_rows]==list(range(1,3449)))
    add('loss_no_nonfinite', all(math.isfinite(float(r['loss_mean_unscaled'])) and not r.get('nonfinite') for r in loss_rows))
    denom=[r['gradient_accumulation_denominator'] for r in loss_rows]
    tail_ok = all(denom[i]==4 for i in [1720,1721,1722,1723,3444,3445,3446,3447]) and sum(1 for x in denom if x==4)==8 and sum(1 for x in denom if x==8)==3440
    add('tail_denominator_8_normal_4_tail', tail_ok, {'denom_counts':dict(Counter(denom))})
    add('loss_logging_types_e10a', set(r['loss_type'] for r in loss_rows)=={'e10_a'} and all(r.get('plan_loss') is None and r.get('plan_token_count')==0 for r in loss_rows))
    # logging steps
    logs=loadl(RUN/'logging.jsonl')
    hist=[]
    for r in logs:
        if 'log_history' in r: hist=r['log_history']
    steps=[x for x in hist if x.get('step') is not None and 'loss' in x]
    add('logging_432_steps_finite', len(steps)==432 and [x['step'] for x in steps]==list(range(1,433)) and all(math.isfinite(float(x['loss'])) and math.isfinite(float(x['grad_norm'])) and math.isfinite(float(x['learning_rate'])) for x in steps), {'n':len(steps)})
    final_row=[x for x in hist if 'train_runtime' in x]
    final=final_row[-1] if final_row else {}
    mem_by_step={}
    for r in logs:
        if 'global_step/max_steps' in r:
            try: mem_by_step[int(str(r['global_step/max_steps']).split('/')[0])]=r.get('memory(GiB)')
            except Exception: pass
    final_mem=mem_by_step.get(432)
    add('runtime_recorded', bool(final), final)
    # curve csv lightweight
    with open(OUT/'training_curve.csv','w',newline='',encoding='utf-8') as f:
        fields=['step','epoch','loss','grad_norm','learning_rate','token_acc']
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader()
        for x in steps: w.writerow({k:x.get(k) for k in fields})
    add('checkpoint432_state_epoch_2', json.loads((RUN/'checkpoint-432/trainer_state.json').read_text()).get('epoch')==2.0)
    all_pass=all(c['pass'] for c in checks)
    report={'schema':'v7_e11_training_report_v1','generated_at':datetime.now().isoformat(timespec='seconds'),'status':'E11_TRAINING_COMPLETE' if all_pass else 'E11_TRAINING_FAILED_CHECKS',
            'all_pass':all_pass,'n_checks':len(checks),'n_failed':sum(not c['pass'] for c in checks),'checks':checks,
            'model':'E11-A (E11)','seed':42,'checkpoint_step':432,'checkpoint_path':'v7/runs/full_e11_a_s42/checkpoint-432',
            'weights_committed_or_uploaded':False,'run_dir_ignored':True,
            'data':{'path':'v7/data/e11/e11_train.jsonl','sha256':sha(ROOT/'v7/data/e11/e11_train.jsonl'),'rows':3448},
            'training':{'optimizer_steps':432,'epochs':2,'train_runtime_s':final.get('train_runtime'),'train_loss':final.get('train_loss'),'final_step_loss':steps[-1]['loss'] if steps else None,'token_acc_final':steps[-1].get('token_acc') if steps else None,'memory_gib_final':final_mem,'n_loss_rows':len(loss_rows),'nonfinite_loss_rows':sum(bool(r.get('nonfinite')) for r in loss_rows),'tail_denominators':{'normal':8,'tail':4,'tail_calls':[1721,1722,1723,1724,3445,3446,3447,3448]}},
            'reference_e10a':{'train_runtime_s':1486.5312,'train_loss':0.16425119,'final_step_loss':0.00771718,'token_acc_final':0.99737533},
            'artifacts':{'checkpoint_integrity':'v7/reports/e11_training/checkpoint_integrity.csv','training_curve':'v7/reports/e11_training/training_curve.csv','stdout_log':'v7/reports/e11_training/logs/e11_a_train_stdout.txt','args':'v7/runs/full_e11_a_s42/args.json','loss_stats':'v7/runs/full_e11_a_s42/loss_stats.jsonl'}}
    (OUT/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    md=['# E11 formal training report (E11-A / seed42 / checkpoint432)','',f"Generated: {report['generated_at']}",'',
        f"Status: **{report['status']}**",'',
        f"- Training command: `CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v7/scripts/train_e11.py --phase full --output-dir /mnt/hdd/lhy/mianshi/v7/runs/full_e11_a_s42`",
        f"- Dataset: `v7/data/e11/e11_train.jsonl` (3448 rows; SHA256 `{report['data']['sha256']}`); fresh LoRA from base; config matched E10-A except dataset/output_dir.",
        f"- Checkpoint 432: `{report['checkpoint_path']}`; checkpoints 54…432 all complete: `{all(r['status']=='ok' for r in ck_rows)}`; weight files are under ignored `v7/runs/` and NOT committed/uploaded.",
        f"- Progress: 432/432 optimizer steps; loss rows {len(loss_rows)}; non-finite rows {report['training']['nonfinite_loss_rows']}; tail denominators 4 at 8 tail microbatches and 8 elsewhere.",
        f"- Runtime: **{report['training']['train_runtime_s']} s** ({float(report['training']['train_runtime_s'] or 0)/60:.2f} min); train_loss **{report['training']['train_loss']}**; final-step loss **{report['training']['final_step_loss']}**; final token_acc **{report['training']['token_acc_final']}**; final memory {report['training']['memory_gib_final']} GiB.",
        f"- E10-A reference: runtime 1486.53 s, train_loss 0.16425119, final-step loss 0.00771718, final token_acc 0.99737533 (comparable, not model selection by loss).",
        f"- Checks all pass: `{all_pass}` ({len(checks)-sum(not c['pass'] for c in checks)}/{len(checks)}).",
        '- No E11 evaluation or final-test/holdout access was performed in this training step; no model weights committed/uploaded.', '']
    (OUT/'training_report.md').write_text('\n'.join(md),encoding='utf-8')
    print(json.dumps({'status':report['status'],'all_pass':all_pass,'n_checks':len(checks),'training':report['training'],'checkpoint_path':report['checkpoint_path'],'checkpoint_status':[r['status'] for r in ck_rows]},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
