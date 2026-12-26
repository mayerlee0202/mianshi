#!/usr/bin/env python3
import csv, json
from collections import Counter
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v7/reports/metric_v2'
def fmt(x, pct=False, nd=4):
    if x in (None, ''): return 'NA'
    try: v = float(x)
    except Exception: return str(x)
    if pct: return f'{100*v:.2f}%'
    if abs(v) < 1e-3 and v != 0: return f'{v:.2e}'
    return f'{v:.{nd}f}'
def rows(name): return list(csv.DictReader(open(OUT / name, encoding='utf-8')))
s3 = rows('stage3_metrics_v2.csv'); s3m = {(r['model'], r['variant'], r['group']): r for r in s3}
paired = rows('stage3_paired_comparison_v2.csv')
hist = rows('historical_metrics.csv'); diff = rows('difference_direction_audit.csv')
common = rows('common_subset_analysis.csv'); rec = rows('semantic_recovery_cases.csv'); align = rows('expression_alignment_cases.csv')
summary = json.loads((OUT / 'audit_summary.json').read_text())
recheck = json.loads((OUT / 'independent_recheck.json').read_text())
lines = ['# E10 / Metric v2 audit report: raw generation vs parseable process and semantic expression evaluation', '',
         'Status: **Phase A evaluator correction + Phase B historical re-scoring complete (CPU only; no model load/re-inference).** All historical files in `v6/` remain untouched; v2 fields are additive and existing metrics were retained.', '',
         '## 1. Scope and integrity', '',
         '- Inputs: E10 Stage-3 frozen 600 predictions (`v6/reports/e10_stage3/paired_eval/predictions/`), Stage-1 27 prediction files (E9, E10-A, E10-B × H-full/H-lookup/dev300 × Direct/P2/P3), and Stage-2 D3/D4 recovered raw outputs (18 files). No GPU/model loading was performed.',
         '- Metric implementation: `v7/scripts/metric_v2.py`; definitions: `metric_definition.md`; unit tests: 22/22 pass (`unit_test_results.txt`); independent recheck: **10/10 checks pass** (`independent_recheck.json`).',
         '- Frozen data and historical v6 evaluation files were read only; no v4/v5/v6 frozen data, labels, or model weights were modified. Natural dev300 rows without gold Evidence/Expression remain NA for process-quality metrics, not zero.', '',
         '## 2. Raw tag generation vs parseable process (expected check)', '',
         '| Model | Variant | Raw process | Parseable process | Raw plan process | Strict format | Parse failure given generated |',
         '|---|---|---:|---:|---:|---:|---|']
for model in ['E10_A', 'E10_B']:
    for var in ['original', 'paraphrase']:
        r = s3m[(model, var, 'Overall_150')]
        lines.append(f"| {model} | {var} | {r['raw_process_coverage_num']}/{r['n']} ({fmt(r['raw_process_coverage'], True)}) | {r['parseable_process_coverage_num']}/{r['n']} ({fmt(r['parseable_process_coverage'], True)}) | {r['raw_plan_process_coverage_num']}/{r['n']} ({fmt(r['raw_plan_process_coverage'], True)}) | {fmt(r['strict_format_rate'], True)} | {r['process_parse_failure_given_generated_num']}/{r['process_parse_failure_given_generated_den']} ({fmt(r['process_parse_failure_given_generated'], True)}) |")
lines += ['',
          'Expected check: E10-A Original raw 139/150 and E10-A Paraphrase raw 54/150 (parseable 51/150), E10-B Original raw 150/150, E10-B Paraphrase raw 65/150 (parseable 51/150) — **all match exactly**. E10-A Paraphrase has 3 complete-tag outputs with field parse failure (5.56% conditional); E10-B Paraphrase has 14/65 (21.54%) due to complete tags whose Evidence fields fail the frozen parser (e.g. missing series/extra unit fields).', '',
          'Raw coverage counts complete open/close tag pairs only; duplicates and order anomalies are recorded separately (`raw_tag_duplicate_count`, `raw_tag_order_anomaly_count`) and do not silently replace historical `strict_format_rate`. Raw plan tag coverage is 0 for E10-A and 150→65 for E10-B, matching raw plan generation rather than valid-plan coverage.', '',
          '## 3. Stage-3 Metric v2 (Overall and prespecified groups)', '',
          '### 3.1 Overall n=150', '',
          '| Model | Variant | Raw Proc | Parse Proc | Strict | Ev F1 | Orig Expr Exact | Aligned Expr Exact | Semantic Expr | Instance Expr | Orig PF | Semantic PF | Sem Plan-aware PF |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for model in ['E10_A', 'E10_B']:
    for var in ['original', 'paraphrase']:
        r = s3m[(model, var, 'Overall_150')]
        lines.append(f"| {model} | {var} | {fmt(r['raw_process_coverage'], True)} | {fmt(r['parseable_process_coverage'], True)} | {fmt(r['strict_format_rate'], True)} | {fmt(r['evidence_f1'])} | {fmt(r['original_expression_exact_accuracy'], True)} | {fmt(r['aligned_expression_exact_accuracy'], True)} | {fmt(r['expression_semantic_accuracy'], True)} | {fmt(r['expression_instance_accuracy'], True)} | {fmt(r['original_process_fidelity'], True)} | {fmt(r['semantic_process_fidelity'], True)} | {fmt(r['semantic_plan_aware_fidelity'], True)} |")
lines += ['', 'Expression metrics use the 75 calculate items as denominator; lookup empty-expression accuracy is separate (E10-A 68/75 orig, 17/75 para; E10-B 75/75 orig, 20/75 para). Semantic expression requires valid `aligned` variable mapping; original exact strings whose Evidence cannot be aligned are recorded separately as `original_exact_but_alignment_failed` and are not counted as semantic successes.', '',
          '### 3.2 Group breakdown (raw process → parseable process; semantic process fidelity)', '',
          '| Group | n | Model | Raw orig→para | Parseable orig→para | Semantic PF orig→para |',
          '|---|---:|---|---|---|---|']
def grp_pair(model, group, field):
    o = s3m[(model, 'original', group)][field]; p = s3m[(model, 'paraphrase', group)][field]
    return f'{fmt(o, True)} → {fmt(p, True)}'
for g in ['Overall_150', 'Lookup_75', 'Calculate_75', 'Difference_19', 'Sum_19', 'Average_19', 'Ratio_18']:
    n = s3m[('E10_A', 'original', g)]['group_n']
    for m in ['E10_A', 'E10_B']:
        lines.append(f"| {g} | {n} | {m} | {grp_pair(m, g, 'raw_process_coverage')} | {grp_pair(m, g, 'parseable_process_coverage')} | {grp_pair(m, g, 'semantic_process_fidelity')} |")
lines += ['',
          'All group metrics (including Evidence F1, original/aligned/semantic/instance expression accuracy, original PF/Plan-aware PF) are in `stage3_metrics_v2.csv`. Small operation groups (n=18–19) are exploratory.', '',
          '### 3.3 Paired Original → Paraphrase changes (Overall 150; bootstrap 10k parent clusters, seed 42)', '',
          '| Model | Metric | Original | Paraphrase | Δ (para−orig) [95% CI] | exact McNemar p |',
          '|---|---|---:|---:|---|---:|']
sel = ['raw_process_coverage', 'parseable_process_coverage', 'strict_format_rate', 'evidence_f1', 'original_expression_exact_accuracy', 'aligned_expression_exact_accuracy', 'expression_semantic_accuracy', 'expression_instance_accuracy', 'original_process_fidelity', 'plan_aware_process_fidelity', 'semantic_process_fidelity', 'semantic_plan_aware_fidelity']
pby = {(r['model'], r['group'], r['metric']): r for r in paired}
for m in ['E10_A', 'E10_B']:
    for metric in sel:
        r = pby[(m, 'Overall_150', metric)]
        p = r.get('mcnemar_p_exact', '')
        lines.append(f"| {m} | {metric} | {fmt(r['original_value'], True)} | {fmt(r['paraphrase_value'], True)} | {fmt(r['delta_paraphrase_minus_original'], True)} [{fmt(r['ci95_low'], True)}, {fmt(r['ci95_high'], True)}] | {fmt(p) if p else 'continuous'} |")
lines += ['', 'Full group/scope paired rows (including Sensitivity_148) are in `stage3_paired_comparison_v2.csv`.', '',
          '## 4. Variable alignment and semantic recovery cases', '',
          '- Stage-3 calculate alignment status (n=75 each): E10-A original 60 aligned / 15 failed / 0 ambiguous; E10-A paraphrase 24 aligned / 51 failed / 0 ambiguous; E10-B original 62 aligned / 13 failed / 0 ambiguous; E10-B paraphrase 14 aligned / 61 failed / 0 ambiguous. Ambiguous cases were not forced; failures remain explicit.',
          '- Semantic recovery (original exact false → semantic true) counts vs expected minimum:', '',
          '| Model | Variant | Recovered semantic cases | Expected minimum | All ratio variable-swap? |',
          '|---|---|---:|---:|---|']
rc = Counter((r['model'], r['variant']) for r in rec)
for m in ['E10_A', 'E10_B']:
    for v in ['original', 'paraphrase']:
        lines.append(f"| {m} | {v} | {rc[(m, v)]} | {summary['semantic_recovery_expected_min'][m+'|'+v]} | {all(r['operation'] == 'ratio' for r in rec if r['model']==m and r['variant']==v)} |")
lines += ['', 'All 39 recovery cases are **ratio variable swaps** where predicted Evidence entities are in the opposite variable order and the expression is `b/a`, mapping to gold `a/b`; every mapping is a bijective category+series+unit+value match. Examples:',
          '', '| Model | Variant | Pair | Gold expr | Pred expr | Mapping | Reason |', '|---|---|---|---|---|---|---|']
for r in rec[:12]:
    lines.append(f"| {r['model']} | {r['variant']} | {r['pair_id']} | `{r['gold_expression']}` | `{r['pred_expression']}` | `{r['variable_mapping']}` | {r['semantic_recovery_reason']} |")
lines += ['', 'Per-question details for all 39 are in `semantic_recovery_cases.csv`; alignment/failure/abs/instance-only diagnostic rows (255 rows) are in `expression_alignment_cases.csv`. Counts exceed the stated minimum (9/4/10/3); rules were not tuned to match expected counts. Additional recovered cases are the same verified ratio variable-swap rule, not looser matching.', '',
          '### 4.1 Score-rule recovery vs model capability', '',
          '- These 39 recoveries are **scoring-rule corrections**, not model capability improvements; raw outputs are unchanged. Original `process_fidelity` vs `semantic_process_fidelity` (Overall 150): E10-A original 63.33%→71.33% (+8.00pp; 95/150→107/150), E10-A paraphrase 18.67%→24.67% (+6.00pp; 28→37), E10-B original 66.00%→75.33% (+9.33pp; 99→113), E10-B paraphrase 15.33%→18.00% (+2.67pp; 23→27).',
          '- Semantic expression accuracy is not simply exact accuracy: safe entity alignment is required. Of originally exact expression strings, some have malformed/swapped Evidence fields and are `original_exact_but_alignment_failed` (8 A-orig, 10 A-para, 9 B-orig, 15 B-para), so they are not counted as semantic successes. This preserves the distinction between surface expression match and justified entity mapping.', '',
          '## 5. Mathematical semantics vs current-instance numeric agreement', '',
          '- Stage-3 instance-correct count is much larger than semantic-expression-correct count: e.g. E10-A original instance 86.67% vs semantic expression 58.67%; E10-B original 89.33% vs 60.00%. Instance-only rows (instance true, semantic false) are 21/7/22/12 for E10-A-original/paraphrase and E10-B-original/paraphrase (calculate n=75).',
          '- `abs_difference_variant` occurs 17/0/19/3 times among Stage-3 calculate outputs for E10-A-original/paraphrase and E10-B-original/paraphrase. `abs(a-b)` is semantically distinct from directed `a-b` even when the current numeric result happens to match; it is never promoted to semantic equivalence by this evaluator.', '',
          '## 6. Difference-direction audit (audit only; no labels changed)', '',
          '| Source | Model | Prompt | n diff | a>b | a<b | a=b | Gold a-b | Gold abs(a-b) | NL direction explicit | Pred abs count | Rate all diff | Rate valid expr |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in diff:
    lines.append(f"| {r['source']} | {r['model'] or '-'} | {r['prompt'] or '-'} | {r['n_difference']} | {r['a_gt_b'] or '-'} | {r['a_lt_b'] or '-'} | {r['a_eq_b'] or '-'} | {r['gold_a_minus_b'] or '-'} | {r['gold_abs_a_minus_b'] or '-'} | {r['nl_direction_explicit'] or '-'} | {r['pred_abs_difference_count'] or '-'} | {fmt(r['pred_abs_difference_rate_all_difference'], True) if r['pred_abs_difference_rate_all_difference'] != '' else '-'} | {fmt(r['pred_abs_difference_rate_valid_expression'], True) if r['pred_abs_difference_rate_valid_expression'] != '' else '-'} |")
lines += ['', '**Key risk finding**: E10-A training synthetic difference has 293 `abs(a-b)` targets (216 a>b, 77 a<b, 0 a=b; no `a-b` targets); H-full has 76 directed `a-b` targets all with a>b (stage-3 difference subset 19 also all a>b); H-full natural-language direction is explicit in only 2/76, while stage-3 paraphrased difference questions explicitly mark direction in 19/19. Existing models frequently emit `abs(a-b)` on H-full/Stage-3 differences (e.g. E10-B Direct H-full 76/76; E10-A Direct 66/76; E10-B Stage-3 original 19/19; E10-B Stage-3 paraphrase 3/19). Thus the training target cannot teach directed subtraction vs absolute difference, and current-instance agreement cannot be treated as semantic equality. This is an audit finding only; no difference samples or labels were modified in this phase.', '',
          '## 7. Common-subset analysis (fixed composition check)', '',
          '| Model | Common subset | n pairs | n metric | Answer orig→para | Evidence F1 orig→para | Semantic expr orig→para | Original PF orig→para | Semantic PF orig→para |',
          '|---|---|---:|---:|---|---|---|---|---|']
cm = {(r['model'], r['common_subset'], r['metric']): r for r in common}
for m in ['E10_A', 'E10_B']:
    for s in ['both_raw_process_generated', 'both_parseable_evidence', 'both_evidence_correct']:
        a = cm[(m, s, 'answer_accuracy')]; ev = cm[(m, s, 'evidence_f1')]; ex = cm[(m, s, 'expression_semantic_accuracy')]; pf = cm[(m, s, 'original_process_fidelity')]; sp = cm[(m, s, 'semantic_process_fidelity')]
        lines.append(f"| {m} | {s} | {a['n_subset_pairs']} | {a['n_metric_applicable']} | {fmt(a['original_value'], True)} → {fmt(a['paraphrase_value'], True)} | {fmt(ev['original_value'])} → {fmt(ev['paraphrase_value'])} | {fmt(ex['original_value'], True)} → {fmt(ex['paraphrase_value'], True)} | {fmt(pf['original_value'], True)} → {fmt(pf['paraphrase_value'], True)} | {fmt(sp['original_value'], True)} → {fmt(sp['paraphrase_value'], True)} |")
lines += ['', 'On the fixed **both raw process generated** subset (n=49 E10-A, 65 E10-B), Evidence F1 and semantic process fidelity still decline (E10-A evidence F1 85.71%→69.39%, semantic PF 81.63%→69.39%; E10-B 82.31%→44.62%, semantic PF 67.69%→41.54%), so the Overall drop is not solely composition of which rows generate tags. On the tiny **both evidence correct** subset (n=32/27), quality is high and semantic PF is roughly stable (E10-A 96.88%→100%; E10-B 96.30%→96.30%). Small common subsets are descriptive; no causal claim.', '',
          '## 8. Historical re-scoring summary (no re-inference)', '',
          '`historical_metrics.csv` has 45 rows: 27 Stage-1 combinations (3 models × 3 datasets × Direct/P2/P3) and 18 Stage-2 D3/D4 combinations (3 models × 2 prompts × 3 datasets). Natural dev300 rows have NA process-quality metrics (no gold Evidence/Expression). Representative rows:', '',
          '| Stage | Model | Dataset | Prompt | n | Raw proc | Parseable | Strict | Ev F1 | Orig Expr Exact | Semantic Expr | Instance | Orig PF | Semantic PF |',
          '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
show = [('stage1','E10_A','h_full','direct'),('stage1','E10_A','h_lookup','direct'),('stage1','E10_B','h_full','direct'),('stage1','E10_B','h_lookup','direct'),
        ('stage1','E10_A','h_full','p2'),('stage1','E10_A','h_lookup','p2'),('stage1','E10_B','h_full','p2'),('stage1','E10_B','h_lookup','p2'),
        ('stage2','E10_A','h_full','D3'),('stage2','E10_A','h_full','D4'),('stage2','E10_B','h_full','D3'),('stage2','E10_B','h_full','D4')]
hm = {(r['source_family'], r['model'], r['dataset'], r['prompt']): r for r in hist}
for k in show:
    r = hm[k]
    lines.append(f"| {r['source_family']} | {r['model']} | {r['dataset']} | {r['prompt']} | {r['n']} | {fmt(r['raw_process_coverage'], True)} | {fmt(r['parseable_process_coverage'], True)} | {fmt(r['strict_format_rate'], True)} | {fmt(r['evidence_f1'])} | {fmt(r['original_expression_exact_accuracy'], True)} | {fmt(r['expression_semantic_accuracy'], True)} | {fmt(r['expression_instance_accuracy'], True)} | {fmt(r['original_process_fidelity'], True)} | {fmt(r['semantic_process_fidelity'], True)} |")
lines += ['', 'E9 rows and all remaining protocols/datasets are in `historical_metrics.csv`; all scores come from frozen raw outputs. `stage3_metrics_v2.csv` and `stage3_paired_comparison_v2.csv` contain stage-3 group and paired details. No historical metric file in `v6/` was overwritten.', '',
          '## 9. Interpretation and limitations', '',
          '- Raw tag generation and parseable process are different: E10-B paraphrase raw 43.33% vs parseable 34.00% (14/65 generated processes fail field parsing), while E10-A paraphrase 36.00% vs 34.00% (3/54). Treating raw coverage and strict/parseable coverage interchangeably would overstate usable process supervision.',
          '- The semantic-expression recovery is a **scoring correction**: 39 ratio variable-swap cases are recovered, all supported by bijective entity/value/unit alignment; no model output changed. Conversely, alignment failures and original-exact-but-alignment-failed cases are explicitly not counted as semantic successes.',
          '- Current-instance numeric correctness overstates mathematical correctness (especially for `abs(a-b)` and swapped ratio variables); `expression_instance_correct != expression_semantic_correct`. The difference audit shows training uses absolute differences while H-full uses directed `a-b` and stage-3 observations are all a>b; directed difference generalization remains an unresolved data/label risk, not fixed here.',
          '- Historical metrics show that semantic expression re-scoring changes fidelity specifically where variable-swapped ratios or semantically equivalent forms occur; these are rule-recovery effects, not evidence of new model capability. Historical natural dev300 has no process labels, so all process-quality fields are NA.',
          '- Independent recheck `10/10` passed; unit tests `22/22` passed. This phase did not load any model, re-infer, train, or access Clean/Official Test/ChartQAPro Holdout.', '']
(OUT / 'metric_audit_report.md').write_text('\n'.join(lines), encoding='utf-8')
print('wrote', OUT / 'metric_audit_report.md', len('\n'.join(lines)))
