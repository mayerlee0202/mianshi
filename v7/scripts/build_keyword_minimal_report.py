#!/usr/bin/env python3
import csv, hashlib, json
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v7/reports/e11_keyword_minimal'
def rows(n): return list(csv.DictReader(open(OUT/n,encoding='utf-8')))
def f(x,pct=False):
 if x in (None,''): return 'NA'
 try: v=float(x)
 except Exception: return str(x)
 if pct: return f'{100*v:.2f}%'
 if abs(v)<1e-3 and v!=0: return f'{v:.2e}'
 return f'{v:.4f}'
m=rows('metrics_by_condition.csv'); mm={(r['model'],r['condition']):r for r in m}
c=rows('contrasts_minimal.csv'); cm={(r['model'],r['metric'],r['contrast']):r for r in c}
ce=rows('conditional_evidence_minimal.csv'); cem={(r['model'],r['condition']):r for r in ce}
man=json.loads((OUT/'evaluation_manifest.json').read_text())
lines=['# Minimal keyword-only intervention report (delete only `series`; keep `the` and all other characters)', '',
 f"Generated: {man['generated_at']}", '',
 'Status: **complete**; 75 lookup parent charts × 2 minimal deletion variants (A_minus_series, D_minus_series) × 2 models = **300 fresh Direct predictions**, plus 300 reused A/D baseline predictions from the prior keyword experiment = 600 scored records. 0 errors, 0 truncation; independent recheck passed 10/10 (`independent_recheck.json`).', '',
 '## 1. Minimal intervention correction', '',
 '- Prior 2×2 experiment changed both `the` and `series` between A/B (and between C/D): A `in the {series} series` vs B `in {series}`, C `Looking at {series}` vs D `Looking at the {series} series`. It therefore could not attribute the whole effect specifically to `series` alone.',
 '- This minimal intervention removes **only the exact substring ` series`**, preserving `the`, grammar, entities, numbers, punctuation and all other characters:', '',
 '| Base variant | Source question | Minimal deletion question |', '|---|---|---|',
 '| A (synthetic+kw) | `What is the value for {category} in the {series} series?` | A_minus: `What is the value for {category} in the {series}?` |',
 '| D (natural+kw) | `Looking at the {series} series, what was recorded for {category}?` | D_minus: `Looking at the {series}, what was recorded for {category}?` |',
 '- Validation: 150/150 new questions have no `series` or `column`; A_minus/D_minus preserve all entities and differ from A/D only by exact ` series` removal; all 75 parents have same image/evidence/expression/answer across variants. Same frozen Direct prompt (`{question}\\nAnswer the question using the chart.`), same checkpoint-432 models E10-A/E11, BF16/SDPA/greedy/max512, same image pixels/parser. No training or final test/holdout access.', '',
 '## 2. Results', '',
 '| Model | Condition | Raw/parseable process | Evidence F1 all | Semantic PF | Answer Acc | Raw process n | Evidence correct given raw process |',
 '|---|---|---:|---:|---:|---:|---:|---:|']
for model in ['E10_A','E11']:
 for cond in ['A','A_minus_series','D','D_minus_series']:
  r=mm[(model,cond)]; cr=cem[(model,cond)]
  lines.append(f"| {model} | {cond} | {f(r['raw_process_coverage'],True)} / {f(r['parseable_process_coverage'],True)} | {f(r['evidence_f1_all_samples'])} | {f(r['semantic_process_fidelity'],True)} | {f(r['answer_accuracy'],True)} | {r['n_raw_process']}/75 | {f(cr['raw_evidence_correct_rate'],True)} ({cr['n_raw_process']}) |")
lines += ['', '### Minimal single-word deletion effects', '',
 '| Model | Contrast | Raw/parseable process left → right | Delta left−right [95% CI] | exact McNemar p | Evidence F1 delta | Semantic PF delta | Answer delta |',
 '|---|---|---|---:|---:|---:|---:|---:|']
for model in ['E10_A','E11']:
 for cname,label in [('A_minus_Aminus','A − A_minus_series (synthetic)'),('D_minus_Dminus','D − D_minus_series (natural)')]:
  r=cm[(model,'raw_process_coverage',cname)]; re=cm[(model,'evidence_f1_all_samples',cname)]; rs=cm[(model,'semantic_process_fidelity',cname)]; ra=cm[(model,'answer_accuracy',cname)]
  lines.append(f"| {model} | {label} | {f(r['left_value'],True)} → {f(r['right_value'],True)} | {f(r['estimate_left_minus_right'],True)} [{f(r['ci95_low'],True)}, {f(r['ci95_high'],True)}] | {f(r['mcnemar_p_exact'])} | {f(re['estimate_left_minus_right'],True)} | {f(rs['estimate_left_minus_right'],True)} | {f(ra['estimate_left_minus_right'],True)} |")
lines += ['', '- **Single-word deletion effect is decisive** with `the` preserved: E10-A A→A_minus drops raw/parseable process **97.33%→14.67%** (A−A_minus **+82.67pp**, CI [+73.33,+90.67], p=4.34e-19); D→D_minus **50.67%→2.67%** (**+48.00pp**, CI [+37.33,+58.67], p=2.91e-11). E11 A→A_minus **96.00%→4.00%** (**+92.00pp**, CI [+85.33,+97.33], p=3.39e-21) and D→D_minus **96.00%→8.00%** (**+88.00pp**, CI [+80.00,+94.67], p=2.71e-20).',
 '- Evidence F1 and semantic process fidelity drop in the same direction (A−A_minus: E10-A +77.33pp/+77.33pp, E11 +86.67pp/+86.67pp; D−D_minus: E10-A +46.67pp/+46.67pp, E11 +82.67pp/+82.67pp).',
 '- Answer accuracy remains high and is not significantly changed by deleting `series` (all 96.00–100.00%; exact McNemar p=0.25–1.0).',
 '- Conditional on process being generated, evidence remains mostly correct: E10-A A 94.52% (73 rows), A_minus 100% (11), D 97.37% (38), D_minus 100% (2); E11 A 94.44% (72), A_minus 100% (3), D 94.44% (72), D_minus 100% (6); answer accuracy among generated-process rows is 100% in all eight model/condition cells.',
 '- In the no-keyword residual cells, natural style A_minus vs D_minus differs modestly (E10-A 14.67% vs 2.67%, D−A −12.00pp CI [−20.00,−5.33], exact p=0.0039; E11 4.00% vs 8.00%, +4.00pp, see CSV); with `series` present A and D are identical in raw/parseable coverage (E10-A 97.33%; E11 96.00%). The dominant manipulation is the word `series`, not the `the` wording.', '',
 '## 3. Interpretation boundary (important for interview wording)', '',
 '- **Observed**: holding image, task semantics, entities, operands and gold answers fixed, the single word `series` (and, more broadly, surface language markers) strongly changes whether the model emits structured Evidence/Expression/Answer tags and therefore coverage metrics; deleting only `series` collapses process generation. This is a **language-marker-conditioned output-mode shortcut** (structured process emission), not evidence about whether the model performs internal reasoning. We must **not** claim “the model does not reason internally”; the correct claim is: “特定语言标记显著影响模型是否输出结构化证据和表达式，表明存在输出模式上的捷径学习现象。”',
 '- Process generation != internal reasoning. Answer accuracy and conditional evidence correctness remain high in many no-process rows, indicating the requested structured trace is an output behavior/gating phenomenon, not a direct readout of internal computation.',
 '- Limitations: 75 lookup parents, one keyword (`series`), 2 models, synthetic controlled templates, single seed; no human review; no final/holdout. This minimal experiment corrects the earlier attribution to the `the ... series` multi-token phrase and localizes the effect to the word `series` itself for these stimuli.', '',
 '## 4. Artifacts', '',
 '- `questions_150.jsonl`, `manifest_freeze.json`, `validation_report.json`, `metrics_by_condition.csv`, `contrasts_minimal.csv`, `conditional_evidence_minimal.csv`, `predictions/{E10_A,E11}.jsonl` (300 new + 300 reused scored records, full raw_output), `independent_recheck.json`.</p>']
(OUT/'minimal_keyword_report.md').write_text('\n'.join(lines),encoding='utf-8')
print('wrote',OUT/'minimal_keyword_report.md')
