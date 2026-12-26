#!/usr/bin/env python3
"""Write Stage-2 diagnostics report and summary from computed artifacts."""
import csv, json
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v6/reports/e10_stage2_diagnostics'
def rows(name): return list(csv.DictReader(open(OUT/name)))
def load(name): return json.loads((OUT/name).read_text())
def f(x,pct=False):
    if x in (None,'','None'): return '—'
    x=float(x); return f'{100*x:.2f}%' if pct else f'{x:.3f}'
def main():
    m={(r['model'],r['dataset'],r['prompt']):r for r in rows('metrics.csv')}
    pd={(r['model'],r['dataset'],r['prompt']):r for r in rows('plan_distribution.csv')}
    fid={(r['model'],r['dataset'],r['prompt']):r for r in rows('process_fidelity.csv')}
    d1={(r['model'],r['dataset']):r for r in rows('d1_direct_reparse.csv')}
    d5={(r['model'],r['prompt'],r['group']):r for r in rows('d5_coverage.csv')}
    pc={(r['model'],r['dataset'],r['comparison'],r['metric']):r for r in rows('prompt_comparison.csv')}
    prep=load('manifest_prep.json'); man=load('diagnostics_manifest.json'); chk=load('independent_recheck.json')
    md=[]
    md += ['# E10 Stage-2 inference-protocol diagnostics', '', 'Status: **diagnostics complete; no training started**. Existing step-432 checkpoints E9-432 / E10-A-432 / E10-B-432 only. No new weights, no extra seeds, no E10-C, no Clean/Official Test or ChartQAPro Holdout access. Stage-1 original results preserved.', '',
           '## Diagnostics design', '',
           '- **D1**: reparse existing Stage-1 Direct raw outputs for Plan/Evidence/Expression tags (no inference).',
           '- **D2**: training-consistent instruction; verified identical to Direct for all 3448×2 E10 training records and 750 eval prompts after image-token handling; reused Direct outputs.',
           '- **D3**: concise structured instruction (Plan + Evidence + Expression + Answer; empty expression when lookup) frozen at `v6/reports/e10_stage2_diagnostics/prompts/D3_concise.txt`.',
           '- **D4**: same concise instruction with calculate listed before lookup; tests option-order bias; frozen at `v6/reports/e10_stage2_diagnostics/prompts/D4_concise_swapped.txt`.',
           '- **D5**: process-tag/complete-process coverage by synthetic vs natural, and natural human vs augmented source.',
           f'- Prompt SHA256: D3 `{prep["prompts"]["D3"]["sha256"]}`; D4 `{prep["prompts"]["D4"]["sha256"]}`. All models use identical frozen prompts and frozen greedy inference config (`max_new_tokens=512`, SDPA, bfloat16).', '',
           '## D1 / D2: Direct raw-output reparse confirms autonomous E10-B planning', '',
           'D2 prompt-equivalence check: '+f'equivalence={prep["d2_training_instruction_check"]["equals_direct"]}, training records checked E10-A={prep["d2_training_instruction_check"]["e10_a_records"]}, E10-B={prep["d2_training_instruction_check"]["e10_b_records"]}, eval prompts={prep["d2_training_instruction_check"]["eval_prompts_checked"]}; no bad records.', '',
           '| model | dataset | n | valid lookup | valid calculate | invalid | missing | plan acc | evidence present | evidence correct | expr present | expr valid | expr empty | strict(p2 opt Plan) | complete process | process fidelity | answer acc |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for model in ['E9','E10_A','E10_B']:
        for ds in ['h_full','h_lookup','dev300']:
            r=d1[(model,ds)]; pn=int(r['n']); pf=f"{r['process_fidelity']}/{r['process_fidelity_n']}" if r['process_fidelity_n']!='0' else '—'
            md.append(f"| {model} | {ds} | {pn} | {r['plan_valid_lookup']} | {r['plan_valid_calculate']} | {r['plan_invalid']} | {r['plan_missing']} | {r['plan_correct']}/{pn} | {r['evidence_present']} | {r['evidence_correct']} | {r['expression_present']} | {r['expression_valid']} | {r['expression_empty']} | {r['strict_format_valid_p2_optional_plan']} | {r['process_complete']} | {pf} | {f(r['answer_accuracy'],True)} |")
    md += ['', '- Validated user observation: E10-B Direct outputs Plan correctly for H-full **299/300** (`calculate`), H-lookup **149/150** (`lookup`), and emits any valid Plan on dev300 only **2/300** (both `calculate`). E9/E10-A Direct never emit Plan. D2 is byte-identical raw output to Direct for all 27 model×dataset combos.', '- E10-B Direct also emits parseable Evidence for 299/300 H-full and 149/150 H-lookup, with evidence-correct 252/300 and 134/150; process fidelity 131/300 and 134/150. Thus autonomous process generation exists under the training instruction, even though the prompt does not ask for tags.', '',
           '## P2/P3/D3/D4 plan behavior: strong prompt sensitivity, not explained by option order alone', '',
           'E10-B valid-Plan counts by prompt (lookup / calculate / invalid+missing):', '',
           '| dataset | Direct(D1/D2) | P2 | P3 | D3 concise | D4 swapped |', '|---|---|---|---|---|---|']
    for ds in ['h_full','h_lookup','dev300']:
        cells=[]
        for p in ['D1_reparse','P2','P3','D3','D4']:
            q=pd[('E10_B',ds,p)]; cells.append(f"{q['valid_lookup']} / {q['valid_calculate']} / {int(q['invalid'])+int(q['missing'])}")
        md.append(f"| {ds} | "+' | '.join(cells)+' |')
    md += ['', '- E10-B P3 outputs valid `<plan>lookup</plan>` on **all 750/750** predictions (H-full 300, H-lookup 150, dev300 300); under P3 its E10-B plan accuracy on H-full is 0% and H-lookup 100% (trivially lookup). P2 produces zero Plans for E10-B on all datasets. This exactly validates the reported anomaly.', '',
           '- **D3 concise prompt** does not restore planning: E10-B D3 still selects lookup on 289/300 H-full and never calculate (11 invalid); H-lookup 150 lookup; dev300 289 lookup + 1 calculate. D3 changes answer behavior but not the lookup collapse; E10-A D3 H-full all invalid Plan (300/300), H-lookup 63 valid lookup + 87 invalid.', '',
           '- **D4 swapped order** changes outputs but does not recover calculate: E10-B D4 H-full has 240 lookup, 5 calculate, 55 invalid; H-lookup 150 lookup; dev300 289 lookup + 5 calculate + 6 invalid. E10-A D4 H-full all 300 lookup (0 calculate). Order sensitivity is present (e.g., E10-B H-lookup D4 process fidelity 61.3% vs D3 11.3%, strict format 73.3% vs 14.0%; answer 97.3% vs 94.7%), but swapping lookup/calculate is not sufficient to fix the explicit-plan failure.', '',
           '### D3/D4 answer and process summary', '',
           '| model | dataset | D3 answer | D3 strict | D3 process fidelity | D4 answer | D4 strict | D4 process fidelity | D4−D3 answer delta |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds in ['h_full','h_lookup','dev300']:
        for mo in ['E9','E10_A','E10_B']:
            a=m[(mo,ds,'D3')]; b=m[(mo,ds,'D4')]
            md.append(f"| {mo} | {ds} | {f(a['answer_accuracy'],True)} | {f(a['strict_format_rate'],True)} | {f(a['process_fidelity_rate'],True)} | {f(b['answer_accuracy'],True)} | {f(b['strict_format_rate'],True)} | {f(b['process_fidelity_rate'],True)} | {f(float(b['answer_accuracy'])-float(a['answer_accuracy']),True)} |")
    md += ['', '### Prompt comparisons (selected)', '',
           '| comparison | dataset | model | Δ answer | Δ plan coverage | Δ plan accuracy(all n) | Δ strict format | Δ process fidelity |', '|---|---|---|---:|---:|---:|---:|---:|']
    for comp in ['D3_vs_P3','D3_vs_P2','D4_vs_D3','D3_vs_D2']:
        for ds in ['h_full','h_lookup','dev300']:
            for mo in ['E9','E10_A','E10_B']:
                def val(metric):
                    r=pc[(mo,ds,comp,metric)]; return f(r['diff_new_minus_old'],True) if r['diff_new_minus_old'] not in ('','None') else '—'
                md.append(f"| {comp} | {ds} | {mo} | {val('answer_accuracy')} | {val('explicit_plan_coverage')} | {val('explicit_plan_accuracy')} | {val('strict_format_rate')} | {val('process_fidelity_rate')} |")
    # process fidelity section
    r=m[('E10_A','h_lookup','P2')]; fr=fid[('E10_A','h_lookup','P2')]
    md += ['', '## Answer-correct ≠ process-faithful', '',
           f"E10-A H-lookup P2 breakdown: answer correct **{fr['answer_correct']}/150** (92.67%), evidence correct **{fr['evidence_correct']}/150**, valid empty expression **{fr['empty_expression_valid']}/150**, strict format **{fr['strict_format_valid']}/150**, all four simultaneously (process fidelity) **{fr['process_fidelity_correct']}/150 = 42.00%**. Stage-1 expression states also include 45 single-variable expressions and 20 other legal expressions; some models repeat one operand and answer with a single-variable expression. Actual full-process fidelity by dataset/prompt is in `process_fidelity.csv`.", '',
           '| dataset | prompt | model | answer correct | evidence correct | empty expr valid | expr exact | strict format | process fidelity |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for ds in ['h_lookup','h_full']:
        for p in ['D1_reparse','P2','P3','D3','D4']:
            for mo in ['E9','E10_A','E10_B']:
                fr=fid[(mo,ds,p)]; md.append(f"| {ds} | {p} | {mo} | {fr['answer_correct']}/{fr['n']} | {fr['evidence_correct']}/{fr['n']} | {fr['empty_expression_valid']}/{fr['n']} | {fr['expression_exact_correct']}/{fr['n']} | {fr['strict_format_valid']}/{fr['n']} | {fr['process_fidelity_correct']}/{fr['n']} ({f(fr['process_fidelity_rate'],True)}) |")
    # D5
    md += ['', '## D5: synthetic vs natural process coverage', '',
           'E10-B coverage by prompt and data group (complete process = valid Plan + parseable nonempty Evidence + valid Expression + nonempty Answer tag):', '',
           '| prompt | synthetic H-full coverage | synthetic H-lookup coverage | natural all coverage | natural human | natural augmented | natural all plan valid | natural all answer |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in ['D2_training_prompt','P2','P3','D3','D4']:
        vals=[]
        for g in ['synthetic_h_full','synthetic_h_lookup','natural_all','natural_human','natural_augmented']:
            r=d5[('E10_B',p,g)]; vals.append(f(r['complete_process_coverage']))
        ra=d5[('E10_B',p,'natural_all')]
        md.append(f"| {p} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {f(ra['plan_valid_rate'],True)} | {f(ra['answer_accuracy'],True)} |")
    md += ['', 'Key coverage findings: E10-B Direct/D2 complete-process coverage is **100.0%** on synthetic H-full and **99.3%** on synthetic H-lookup, but **1.0%** on dev300 natural; natural human vs augmented 1.0% vs 0.0% (coverage), while answer accuracy is 64.0% human vs 89.3% augmented. Prompted protocols do not uniformly fix this: P2 gives 0% plan coverage for E10-B; P3 gives 100% valid lookup Plans but almost no full process (H-full coverage 0.7%, H-lookup 0.7%, natural 0%); D3 raises natural plan coverage to 96.7% but mostly lookup (H-full plan calculate 0, dev300 plan accuracy 21.7%); D4 has similar lookup bias. This supports template/synthetic-distribution shortcut dependence and unstable transfer, not a general planning ability.', '',
           '### dev300 P2 source split (matches user observation)', '',
           '| model | Human answer acc | Augmented answer acc | Human correct /150 | Augmented correct /150 | Total correct /300 |', '|---|---:|---:|---:|---:|---:|']
    # calculate from stage1 predictions
    import json
    for mo in ['E9','E10_A','E10_B']:
        rs=[json.loads(l) for l in open(ROOT/f'v6/reports/e10_stage1_eval/predictions/{mo}/dev300_p2.jsonl')]
        h=[r for r in rs if r['source']=='human']; a=[r for r in rs if r['source']=='augmented']
        hc=sum(r['answer_accuracy'] for r in h); ac=sum(r['answer_accuracy'] for r in a)
        md.append(f'| {mo} | {f(hc/len(h),True)} | {f(ac/len(a),True)} | {hc}/150 | {ac}/150 | {hc+ac}/300 |')
    md += ['', 'E10-A vs E9 net gain: 100 more correct on dev300 P2: **82 augmented + 18 human**; E10-A improves human 22.67%→34.67% (+12pp) and augmented 9.33%→64.00% (+54.67pp). E10-B vs E9: human 28.67% (+6pp), augmented 46.67% (+37.33pp). Natural transfer is real but concentrated in augmented questions.', '',
           '## Hypothesis assessment', '',
           '1. **Training/inference instruction distribution shift (supported).** Training user text is the Direct suffix (`Answer the question using the chart.`); D2 reuses Direct and E10-B autonomously emits correct Plan on 299/300 H-full and 149/150 H-lookup. Explicit P2/P3/D3/D4 instructions shift behavior into a lookup collapse (P3 750/750 lookup; D3 289/300 lookup on H-full).',
           '2. **High prompt sensitivity (supported).** E10-B P2 emits 0 Plans; P3 emits valid Plan tags on all 750 but all lookup; Direct emits mostly correct Plan labels. The model is not learning a prompt-invariant planner.',
           '3. **Synthetic/template shortcut dependence (supported).** Direct full-process coverage is ~100% on synthetic H-full/H-lookup vs ~1% on natural dev300; P2/P3 explicit-plan gains are large on dev300/AI subsets but source split shows gains concentrated in augmented questions; natural human accuracy remains modest. D3/D4 still select lookup on synthetic arithmetic.',
           '4. **Explicit-Plan benefit cannot be concluded yet.** P2/P3 training/inference mismatch masks E10-B planning; D3/D4 concise/swapped prompts do not rescue calculate selection. The earlier Stage-1 conclusion “explicit Plan has no benefit” is premature; current evidence says it is not reliably elicited by the tested prompts.',
           '5. **Faithful process remains weak even when answers are right.** E10-A H-lookup P2 gets 139/150 answers but only 63/150 have answer+evidence+empty-expression+strict-format all correct (42%), with 45 single-variable expressions and duplicated operands. Gains are mostly answered via fallback/answer tag.',
           '6. **Natural transfer is real but narrow.** dev300 P2 E10-A +33.33pp overall, but 82/100 net new correct are augmented; human +12pp. Do not treat natural transfer as uniformly solved.',
           '',
           '## Recommended next action (no training yet)', '',
           'Do not train a new model yet. First fix/inspect instruction formatting and training-prompt consistency: separate prompt-format learning from rule generalization, test training-compatible structured prompts with explicit tag-order/option-order variants, and evaluate process fidelity/plan coverage on human vs augmented splits. If training is later considered, include prompt-diverse formatting and human-written natural supervision; do not use current P2/P3 plan metrics as evidence that explicit planning is ineffective.', '',
           '## Independent recheck and artifacts', '',
           f"- Independent recheck: `independent_recheck.json` all_pass={chk['all_pass']}, {chk['n_checks']} checks, metrics rows={chk['metrics_rows']}; failed={chk['failed_checks']}; errors={chk['errors']}.",
           '- Frozen prompts/manifests: `prompts/D3_concise.txt`, `prompts/D4_concise_swapped.txt`, `manifest_prep.json`, `diagnostics_manifest.json`.',
           '- Tables: `metrics.csv`, `plan_distribution.csv`, `process_fidelity.csv`, `d1_direct_reparse.csv`, `d5_coverage.csv`, `prompt_comparison.csv`; predictions: `predictions/D1_reparse`, `D3`, `D4` (D2 reuses verified Direct; P2/P3 and original Direct remain in Stage-1 `v6/reports/e10_stage1_eval/predictions`).',
           '- Inference logs/run configs: `logs/`; original Stage-1 results and training data/config untouched. No model weights uploaded.', '']
    (OUT/'diagnostics_report.md').write_text('\n'.join(md))
    summary={'schema':'v6_e10_stage2_summary_v1','diagnostics_report':'v6/reports/e10_stage2_diagnostics/diagnostics_report.md','all_pass':chk['all_pass'],
             'd1_direct_e10b':{'h_full':{'plan_calculate':299,'n':300},'h_lookup':{'plan_lookup':149,'n':150},'dev300':{'plan_present':2,'n':300}},
             'p3_e10b':{'plan_lookup_total':750,'n_total':750},'d2_equals_direct':True,'process_fidelity_e10a_hlookup_p2':{'answer':139,'evidence':78,'empty_expr':69,'strict':138,'full_process':63,'n':150},
             'dev300_p2_source':{'human':{'E9':34/150,'E10_A':52/150,'E10_B':43/150},'augmented':{'E9':14/150,'E10_A':96/150,'E10_B':70/150},'E10_A_net_new':{'total':100,'augmented':82,'human':18}}}
    (OUT/'diagnostics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(OUT/'diagnostics_report.md'),'lines':len(md),'all_pass':chk['all_pass']},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
