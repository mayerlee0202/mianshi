#!/usr/bin/env python3
import csv, json
from collections import Counter
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_eval'
def rows(n): return list(csv.DictReader(open(OUT/n,encoding='utf-8')))
def fmt(x,pct=False,nd=4):
    if x in (None,''): return 'NA'
    try: v=float(x)
    except Exception: return str(x)
    if pct: return f'{100*v:.2f}%'
    if abs(v)<1e-3 and v!=0: return f'{v:.2e}'
    return f'{v:.{nd}f}'
metrics=rows('metrics.csv'); m={(r['model'],r['dataset_label']):r for r in metrics}
paired=rows('paired_comparison.csv'); p={(r['dataset'],r['metric']):r for r in paired}
gaps=rows('stage3_gap_and_did.csv'); g={(r['model'],r['scope'],r['metric']):r for r in gaps}
did=rows('stage3_did.csv'); dm={(r['scope'],r['metric']):r for r in did}
kw=rows('keyword_group_analysis.csv'); km={(r['analysis'],r['dataset'],r['question_side'],r['keyword_group'],r['model']):r for r in kw}
targets=rows('target_evaluation.csv'); tg={r['target']:r for r in targets}
mf=json.loads((OUT/'evaluation_manifest.json').read_text())

lines=['# E11 vs E10-A paired evaluation report (checkpoint 432, frozen Direct protocol)', '',
 f"Generated: {mf['generated_at']}", '', 'Status: **evaluation complete**; 1,050 E11 fresh Direct predictions + 1,050 verified reused E10-A Direct predictions = 2,100 scored records. No training during evaluation; no Clean/Official Test or ChartQAPro Holdout access.', '',
 '## 1. Scope, models, data, protocol', '',
 '- Primary comparison: E10-A seed42 checkpoint432 (`v6/runs/full_e10_a_s42/checkpoint-432`) vs E11 seed42 checkpoint432 (`v7/runs/full_e11_a_s42/checkpoint-432`). E10-B is not part of this evaluation.',
 '- Frozen Direct prompt: `{question}\\nAnswer the question using the chart.`; Qwen3-VL-2B-Instruct base + checkpoint adapter; BF16; SDPA; greedy `do_sample=false`; max_new_tokens=512; image max/min pixels 16777216/65536; same chat template/parser/scorer.',
 f"- E10-A predictions reused only after all 1,050 source/config/prompt/adapter/hash checks: `{mf['checks']['e10_reuse_records_1050']}`. E11 newly inferred 1,050 items on GPU2 (`v7/runs/e11_eval/e11_direct_all`), 0 errors/no truncation: `{mf['checks']['e11_no_errors_truncation']}`; smoke 6 items passed: `{mf['smoke_all_pass']}`. All inputs frozen in `manifest_freeze.json`.",
 '- Evaluation sets (Direct): Stage3 Original 150, Stage3 Paraphrase 150, Stage3 Sensitivity 148 (both Original and Paraphrase sides), H-full 300, H-lookup 150, dev300 300. dev300 has no gold Evidence/Expression: process-quality fields are NA (not 0); raw tag coverage is still reported as a generation diagnostic.', '',
 '## 2. Main metrics: E10-A vs E11 (Direct)', '',
 '| Dataset | Model | n | Raw process | Parseable/effective process | Evidence F1 all | Evidence F1 valid | Semantic Process Fidelity | Answer Acc | Original PF | Semantic Expr Acc |',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for ds in ['stage3_original_150','stage3_paraphrase_150','stage3_sensitivity_148_original','stage3_sensitivity_148_paraphrase','h_full_300','h_lookup_150','dev300_300']:
    for model in ['E10_A','E11']:
        r=m[(model,ds)]
        lines.append(f"| {ds} | {model} | {r['n']} | {fmt(r['raw_process_coverage'],True)} | {fmt(r['parseable_process_coverage'],True)} | {fmt(r['evidence_f1_all_samples'])} | {fmt(r['evidence_f1_valid_output'])} | {fmt(r['semantic_process_fidelity'],True)} | {fmt(r['answer_accuracy'],True)} | {fmt(r['original_process_fidelity'],True)} | {fmt(r['expression_semantic_accuracy'],True)} |")
lines += ['', 'Notes: Evidence F1 is reported both all-sample and valid-output conditional; expression/semantic metrics are over the applicable calculate-expression items (75 for Stage3, 300 for H-full, NA for lookup-only/dev300); dev300 process fields are NA (no gold Evidence/Expression). E11 original-stage raw process includes labels even if not parseable; parseable is the effective process coverage target. Full metrics including unit accuracy, evidence/expression coverage, plan coverage, aligned/instance expression accuracy and strict format are in `metrics.csv`.', '',
 '## 3. Target observation (exploratory targets; NOT hard gates)', '',
 '| Target | Dataset/metric | E10-A baseline | E11 actual | Delta | Threshold/rule | Meets? |',
 '|---|---|---:|---:|---:|---|---|']
for r in targets:
    meets='NA' if r['threshold_met'] in ('',None) else ('YES' if r['threshold_met']=='True' else 'NO')
    th=(f"≥{float(r['threshold'])*100:.1f}%" if r['threshold'] not in ('',None) else r['rule'])
    lines.append(f"| {r['target']} | {r['dataset']} / {r['metric']} | {fmt(r['e10a_baseline'],True if r['metric']!='evidence_f1_all_samples' else False)} | {fmt(r['e11_value'],True if r['metric']!='evidence_f1_all_samples' else False)} | {fmt(r['delta_e11_minus_e10a'],True if r['metric']!='evidence_f1_all_samples' else False)} | {th} | {meets} |")
lines += ['', '**Observed result**: E11 does **not** reach the stated process/evidence targets on Stage3 Paraphrase. The answer-accuracy thresholds are met (paraphrase 92.00%, original 95.33%, dev300 78.67%). Semantic Process Fidelity is +0.67pp (24.67%→25.33%; paired difference CI [−2.67, +4.00]pp, exact McNemar p=1.0) and is not a significant improvement. Target values are exploratory and were not used to modify data or metrics.', '',
 '## 4. E11 − E10-A paired comparisons (same items, parent-cluster bootstrap B=10k, seed42)', '',
 '| Dataset | Metric | E10-A | E11 | Delta (E11−E10-A) [95% CI] | exact McNemar p |',
 '|---|---|---:|---:|---|---:|']
show=[('stage3_original_150','stage3_original','answer_accuracy'),('stage3_original_150','stage3_original','parseable_process_coverage'),('stage3_original_150','stage3_original','evidence_f1_all_samples'),('stage3_original_150','stage3_original','semantic_process_fidelity'),('stage3_original_150','stage3_original','expression_semantic_accuracy'),
      ('stage3_paraphrase_150','stage3_paraphrase','answer_accuracy'),('stage3_paraphrase_150','stage3_paraphrase','raw_process_coverage'),('stage3_paraphrase_150','stage3_paraphrase','parseable_process_coverage'),('stage3_paraphrase_150','stage3_paraphrase','evidence_f1_all_samples'),('stage3_paraphrase_150','stage3_paraphrase','semantic_process_fidelity'),('stage3_paraphrase_150','stage3_paraphrase','original_process_fidelity'),('stage3_paraphrase_150','stage3_paraphrase','expression_semantic_accuracy'),
      ('stage3_sensitivity_148_original','stage3_sensitivity_148_original','answer_accuracy'),('stage3_sensitivity_148_original','stage3_sensitivity_148_original','parseable_process_coverage'),('stage3_sensitivity_148_original','stage3_sensitivity_148_original','semantic_process_fidelity'),
      ('stage3_sensitivity_148_paraphrase','stage3_sensitivity_148_paraphrase','answer_accuracy'),('stage3_sensitivity_148_paraphrase','stage3_sensitivity_148_paraphrase','parseable_process_coverage'),('stage3_sensitivity_148_paraphrase','stage3_sensitivity_148_paraphrase','semantic_process_fidelity'),
      ('h_full_300','h_full','answer_accuracy'),('h_full_300','h_full','parseable_process_coverage'),('h_full_300','h_full','evidence_f1_all_samples'),('h_full_300','h_full','semantic_process_fidelity'),
      ('h_lookup_150','h_lookup','answer_accuracy'),('h_lookup_150','h_lookup','parseable_process_coverage'),('h_lookup_150','h_lookup','evidence_f1_all_samples'),('h_lookup_150','h_lookup','semantic_process_fidelity'),
      ('dev300_300','dev300','answer_accuracy')]
for ds,key,metric in show:
    r=p[(key,metric)]
    pv=r.get('mcnemar_p_exact','')
    lines.append(f"| {ds} | {metric} | {fmt(r['model_a_value'],True)} | {fmt(r['model_b_value'],True)} | {fmt(r['delta_b_minus_a'],True)} [{fmt(r['ci95_low'],True)}, {fmt(r['ci95_high'],True)}] | {fmt(pv) if pv not in ('',None) else 'continuous'} |")
lines += ['', 'All paired metrics (including unit, coverage, expression instance, original expression exact, etc.) are in `paired_comparison.csv`; sensitivity-148 is separately reported in the same file and in `metrics.csv`.', '',
 '## 5. Stage3 Original→Paraphrase gaps and difference-in-differences', '',
 '| Scope | Model/Metric | Original | Paraphrase | Gap (orig−para) | Delta (para−orig) [95% CI] | p |',
 '|---|---|---:|---:|---:|---|---:|']
for scope in ['150','148']:
    for model in ['E10_A','E11']:
        for metric in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity','answer_accuracy']:
            r=g.get((model,scope,metric))
            if not r: continue
            lines.append(f"| {scope} | {model} / {metric} | {fmt(r['original_value'],True)} | {fmt(r['paraphrase_value'],True)} | {fmt(r['gap_original_minus_paraphrase'],True)} | {fmt(r['delta_paraphrase_minus_original'],True)} [{fmt(r['ci95_low'],True)}, {fmt(r['ci95_high'],True)}] | {fmt(r['mcnemar_p_exact']) if r.get('mcnemar_p_exact') not in ('',None) else 'continuous'} |")
lines += ['', 'Difference-in-differences (E11 minus E10-A sensitivity; positive = E11 less negative paraphrase drop):', '',
 '| Scope | Metric | E10-A delta (para−orig) | E11 delta (para−orig) | DiD [95% CI] |',
 '|---|---|---:|---:|---|']
for scope in ['150','148']:
    for metric in ['raw_process_coverage','parseable_process_coverage','evidence_f1_all_samples','semantic_process_fidelity','answer_accuracy','expression_semantic_accuracy']:
        r=dm.get((scope,metric))
        if not r: continue
        lines.append(f"| {scope} | {metric} | {fmt(r['E10A_delta_para_minus_orig'],True)} | {fmt(r['E11_delta_para_minus_orig'],True)} | {fmt(r['DiD_E11_minus_E10A'],True)} [{fmt(r['ci95_low'],True)}, {fmt(r['ci95_high'],True)}] |")
lines += ['', 'Observed: E11 does not close the Original−Paraphrase coverage gap; for parseable coverage the 150-item gap is 58.67pp (E10-A) vs 60.67pp (E11), DiD −2.00pp CI [−7.33, +3.33] (not significant). The Stage3 Original improvement is larger than the Paraphrase improvement; E11 also raises some original/synthetic lookup metrics (see below), so the smaller/larger gap cannot be read as a naturalized generalization gain. Full 150/148 gap and DID rows including other metrics are in `stage3_gap_and_did.csv` and `stage3_did.csv`.', '',
 '## 6. Keyword group analysis', '',
 'Definition: `has_series` = whole word “series” in the question text; `has_column` = whole word “column”; `neither` = neither word. Groups are question-side groups (groups overlap only if both words occur; counts show actual membership). Transition groups use each Stage3 original→paraphrase pair: keyword present in original and absent in paraphrase (series/column/any), and both sides containing neither. Metrics: raw process coverage, parseable/effective process coverage, Evidence F1 (all), semantic process fidelity, answer accuracy.', '',
 '### 6.1 Per-question keyword groups (Stage3 and evaluation sets)', '',
 '| Dataset | Side | Group | Model | n | Raw proc | Parseable proc | Ev F1 | Semantic PF | Answer Acc |',
 '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
for ds in ['stage3_original_150','stage3_paraphrase_150','h_full_300','h_lookup_150','dev300_300']:
    side='original' if ds!='stage3_paraphrase_150' else 'paraphrase'
    for kg in ['contains_series','contains_column','contains_neither']:
        for model in ['E10_A','E11']:
            r=km.get(('per_dataset',ds,side,kg,model))
            if not r: continue
            lines.append(f"| {ds} | {side} | {kg} | {model} | {r['n']} | {fmt(r['raw_process_coverage'],True)} | {fmt(r['parseable_process_coverage'],True)} | {fmt(r['evidence_f1_all_samples'])} | {fmt(r['semantic_process_fidelity'],True)} | {fmt(r['answer_accuracy'],True)} |")
lines += ['', '### 6.2 Stage3 transition groups (original→paraphrase keyword change)', '',
 '| Transition group | Side | Group n | Model | Raw proc | Parseable proc | Ev F1 | Semantic PF | Answer Acc |',
 '|---|---|---:|---|---:|---:|---:|---:|---:|']
for kg in ['series_disappeared','column_disappeared','any_keyword_disappeared','both_absent_original_and_paraphrase']:
    for side,ds in [('original','stage3_original_150'),('paraphrase','stage3_paraphrase_150')]:
        for model in ['E10_A','E11']:
            r=km.get(('stage3_paired_transition_150',ds,side,kg,model))
            if not r: continue
            lines.append(f"| {kg} | {side} | {r['n']} | {model} | {fmt(r['raw_process_coverage'],True)} | {fmt(r['parseable_process_coverage'],True)} | {fmt(r['evidence_f1_all_samples'])} | {fmt(r['semantic_process_fidelity'],True)} | {fmt(r['answer_accuracy'],True)} |")
lines += ['', 'Key keyword-group observations:',
 '- Stage3 Original: `series` group n=74, parseable 90.54%→100.00%, semantic PF 85.14%→91.89%, answer 98.65%→100%; `column` group n=70, parseable 97.14%→98.57%, semantic PF 60.00%→62.86%, answer 92.86%→92.86%; `neither` group is n=6 (parseable 66.67%→50.00%, semantic PF 33.33%→16.67%; tiny group).',
 '- Stage3 Paraphrase: only 11/150 retain `series`, none retains `column`, 139 have neither. In the `neither` group E10-A→E11 parseable is 28.78%→31.65%, semantic PF 20.14%→20.86%, Ev F1 20.14%→21.22%, answer 91.37%→91.37%; both models collapse on the 139 keyword-free paraphrases, and the 11 with `series` are 100%/81.82%/100% for both.',
 '- Transition groups: among 64 `series_disappeared` pairs, original parseable is 93.75%→100% but paraphrase is 10.94% for both models, semantic PF 7.81% for both; among 70 `column_disappeared` pairs, original 97.14%→98.57% but paraphrase parseable 44.29%→47.14%, semantic PF 31.43%→32.86%; among 133 `any_keyword_disappeared` pairs, paraphrase parseable 27.82%→29.32%, semantic PF 19.55%→20.30%, answer 92.48% for both. In the 6 `both_absent` pairs, paraphrase parseable 50.00%→83.33% but semantic PF 33.33% for both (tiny n).',
 '- H-full: `column` group n=274, parseable 96.72%→99.27%, semantic PF 62.77%→67.15%, answer 93.07%→94.53%; `neither` n=26, parseable 50.00%→50.00%, semantic PF 23.08%→15.38%, answer 65.38%→61.54%. H-lookup: `series` n=148, parseable 85.81%→99.32%, semantic PF 79.05%→88.51%, answer 97.30%→97.97%; 1 row `column` 100% both; 1 `neither` 0%→100% (tiny). dev300 all 300 `neither`: answer 77.67%→78.67%, raw/process tags near 0% (no process gold), so process metrics NA.',
 '- The keyword groups are observational and unbalanced/small for several slices; they do not show a consistent keyword-specific rescue of paraphrased process behavior. Complete per-group metrics, including original expression exact/semantic and strict-format columns, are in `keyword_group_analysis.csv`.', '',
 '## 7. Interpretation and claims we can/cannot make', '',
 '- **No evidence of substantial naturalized generalization improvement** on Stage3 Paraphrase: parseable process coverage 34.00%→36.67% (target ≥75%, not met), Evidence F1 24.67%→25.67% (target ≥60%, not met), semantic process fidelity 24.67%→25.33% (delta +0.67pp, CI [−2.67,+4.00], p=1.0; not a significant improvement). Answer accuracy remains 92.00% on paraphrase (meets target set), 95.33% on original and 78.67% on dev300 (both meet thresholds).',
 '- **E11 improves several seen/original diagnostics**: Stage3 Original parseable +4.67pp (CI +1.33..+8.67, McNemar p=0.039 uncorrected), Stage3 Original semantic PF +4.00pp; H-full parseable +2.33pp, Evidence F1 +2.50pp, semantic PF +3.33pp (p=0.0129); H-lookup parseable +14.0pp (p=9.54e-7), Evidence F1 +10.0pp, semantic PF +10.0pp (p=0.0015); dev300 answer +1.0pp (p=0.508). These do not translate into Stage3 paraphrase gains; the synthetic H-lookup gain is strong but is a seen diagnostic and does not substitute for an unseen naturalized evaluation.',
 '- **Original−Paraphrase sensitivity did not shrink**: E11’s larger Original gain widens the Stage3 parseable gap slightly (58.67pp→60.67pp, DiD −2.00pp CI [−7.33,+3.33]); semantic PF gap 46.67pp→50.00pp (DiD −3.33pp CI [−8.67,+1.33]); Evidence F1 gap 59.33pp→62.00pp (DiD −2.67pp CI [−7.67,+2.33]); all CIs include 0. Do not claim E11 solved template/shortcut dependence.',
 '- **Sensitivity 148**: conclusions unchanged (paraphrase parseable 34.46%→36.49%, semantic PF 25.00%→25.68%, both non-significant; answer 93.24% both; original answer 95.95%→96.62%).',
 '- The keyword analysis shows the hardest residual group is paraphrases without `series`/`column` keywords (139/150), where parseable coverage remains ~29–32% and semantic PF ~20–21% for both models. Removing literal `series`/`column` wording in paraphrase is associated with the collapse, but this is observational (language change also alters length/entities and question style); no causal claim.',
 '- **Boundaries/limitations**: Stage3, H-full, H-lookup, dev300 are seen diagnostic sets; Stage3 review was AI-assisted, not human gold; single seed/checkpoint; E10-A reused predictions were revalidated; no Clean/Official Test or ChartQAPro Holdout access; no new training or algorithm. These results do not establish real natural-user generalization or invalidate the E11 hypothesis across unseen data; they show that the current E11 seed42 checkpoint432 does not meet the exploratory process target on seen Stage3 paraphrases. No conclusion should be extended beyond these conditions.', '',
 '## 8. Artifacts and verification', '',
 '- `metrics.csv`, `paired_comparison.csv`, `stage3_gap_and_did.csv`, `stage3_did.csv`, `keyword_group_analysis.csv`, `target_evaluation.csv`.',
 '- `predictions/{E10_A,E11}/{stage3_original,stage3_paraphrase,h_full,h_lookup,dev300}.jsonl` — 2,100 records with complete `raw_output` and per-item v2 fields.',
 '- `manifest_freeze.json`, `reuse_validation.json`, `smoke_validation.json`, `evaluation_manifest.json`, `independent_recheck.json` (11/11 checks pass).',
 '- Raw E11 inference outputs: `v7/runs/e11_eval/e11_direct_all/predictions.jsonl` (ignored weights/run directory; not uploaded).',
 '- Primary files are reproducible from `v7/scripts/build_e11_eval_inputs.py`, `v7/scripts/evaluate_e11.py`, `v7/scripts/verify_e11_eval.py`, `v7/scripts/build_e11_eval_report.py`.', '']
(OUT/'evaluation_report.md').write_text('\n'.join(lines),encoding='utf-8')
print('wrote',OUT/'evaluation_report.md',len('\n'.join(lines)))
