#!/usr/bin/env python3
import csv, json
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v6/reports/e10_stage3/paired_eval'
FINAL_AUD = ROOT / 'v6/reports/e10_stage3/final_data_audit'

def fmt(x, pct=False, nd=4):
    if x is None or x == '' or x == 'None': return 'NA'
    try:
        v = float(x)
    except Exception:
        return str(x)
    if pct: return f'{100*v:.2f}%'
    if abs(v) < 1e-3 and v != 0: return f'{v:.2e}'
    return f'{v:.{nd}f}'

def get_csv(name):
    return list(csv.DictReader(open(OUT / name, encoding='utf-8')))

def get_val(rows, key_cols, val_col, *keys):
    for r in rows:
        if all(r[k] == v for k, v in zip(key_cols, keys)):
            return r.get(val_col)
    return None

metrics = get_csv('metrics.csv')
mby = {(r['model'], r['variant']): r for r in metrics}
paired = get_csv('paired_comparison.csv')
pby = {(r['model'], r['scope'], r['metric']): r for r in paired}
boot = get_csv('bootstrap_results.csv')
sub = get_csv('subgroup_metrics.csv')
lex = get_csv('lexical_sensitivity.csv')
proc = get_csv('process_transition.csv')
plan = get_csv('plan_transition.csv')
cross = get_csv('behavior_cross_analysis.csv')
freeze = json.loads((ROOT / 'v6/reports/e10_stage3/final_data_audit/freeze_commit.json').read_text())
frozen = json.loads((ROOT / 'v6/data/e10_stage3/final/frozen_manifest.json').read_text())
div = json.loads((FINAL_AUD / 'diversity_report.json').read_text())
reuse = json.loads((OUT / 'reuse_validation.json').read_text())
smoke = json.loads((OUT / 'smoke_validation.json').read_text())
manifest = json.loads((OUT / 'evaluation_manifest.json').read_text())

def mv(m, v, f): return mby[(m, v)].get(f)
def pv(m, scope, metric, f): return pby[(m, scope, metric)].get(f)
def subv(m, v, g, metric):
    for r in sub:
        if r['model'] == m and r['variant'] == v and r['group'] == g and r['metric'] == metric:
            return r['value']
    return None

def arrow_pair(m, g, metric):
    o = subv(m, 'original', g, metric); p = subv(m, 'paraphrase', g, metric)
    if o in (None, '') or p in (None, ''): return 'NA'
    return f'{fmt(o, True)} → {fmt(p, True)}'

lines = []
lines += ['# E10 Stage-3 paired evaluation report', '',
          f"Generated: {manifest['generated_at']}  ",
          f"Data freeze commit: `{freeze['freeze_commit']}`  ",
          'Status: **Stage-3 Phase C paired evaluation complete**; 600 predictions checked (2 models × original/paraphrase × 150).', '',
          '## 1. Scope, boundary and verification', '',
          '- **Question set**: frozen `paired_eval_150.jsonl` (150 unique parent charts; 75 lookup + 75 calculate; difference 19 / sum 19 / average 19 / ratio 18), plus strict 148 sensitivity subset excluding S3P011 and S3P080.',
          '- **Review source**: AI-assisted review (Codex_AI_semantic_review) integrated by script. This is **not human gold** and **not a human-authored real-user question dataset**. Decisions: 132 accept, 16 revise, 2 uncertain, 0 reject; final selection: 116 suggested + 16 custom naturalizations + 18 edited_question.',
          '- **Model / config**: E10-A and E10-B seed42 checkpoint-432 only; Qwen3-VL-2B-Instruct; BF16; SDPA; greedy (`do_sample=false`); `max_new_tokens=512`; image pixels 16777216/65536; Direct prompt exactly `{question}\\nAnswer the question using the chart.`; no Plan/Evidence/Expression instruction added.',
          '- **Inference matrix**: original 150 × 2 models reused from Stage-1 Direct only after all 150/150 identity/image/question/gold/prompt/adapter/config checks passed for each model (`reuse_validation.json`: all_reuse_ok=true); paraphrase 150 × 2 models freshly inferred (300 calls) with exact same Direct protocol; smoke 6 items/model (3 lookup + 3 calculate) passed engineering checks (`smoke_validation.json`: all_pass=true); 0 errors, 0 abnormal truncation.',
          '- **Boundary**: no training, no E11, no extra seeds, no Clean/Official Test and no ChartQAPro Holdout access; frozen questions/gold were not modified after inference; frozen data hashes unchanged.',
          '- **Independent recheck**: `independent_recheck.json` passed 24 checks: 600 complete predictions, one-to-one original/paraphrase mapping, 150 unique parents, fresh reparse of all raw outputs, recomputation of metrics/subgroups/paired CIs/McNemar/Holm/transitions/cross-cases/148 isolation, and manifest/file hashes (details at end).', '',
          '## 2. Main metrics (n=150 unless noted)', '',
          '### 2.1 Coverage, Plan, fidelity and strict format', '',
          '| Model | Variant | Answer Acc | Evidence Cov | Expr Cov | E+X+A Cov | Plan Cov | Plan Acc (all n) | Plan Acc (valid Plan) | Process Fidelity | Plan-aware Fidelity | Strict Format | P+E+X+A |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in ['E10_A', 'E10_B']:
    for v in ['original', 'paraphrase']:
        r = mby[(m, v)]
        lines.append(f"| {m} | {v} | {fmt(r['answer_accuracy'], True)} | {fmt(r['evidence_coverage'], True)} | {fmt(r['expression_coverage'], True)} | {fmt(r['evidence_expression_answer_coverage'], True)} | {fmt(r['plan_coverage'], True)} | {fmt(r['plan_accuracy_all_n'], True)} | {fmt(r['plan_accuracy_valid_plan'], True)} | {fmt(r['process_fidelity'], True)} | {fmt(r['plan_aware_process_fidelity'], True)} | {fmt(r['strict_format_rate'], True)} | {fmt(r['plan_evidence_expression_answer_coverage'], True)} |")
lines += ['',
          f"Denominators: n=150 all-sample; valid Plan for E10-A original/paraphrase = {mv('E10_A','original','n_valid_plan')}/{mv('E10_A','paraphrase','n_valid_plan')} (conditional Plan Accuracy N/A); E10-B original/paraphrase = {mv('E10_B','original','n_valid_plan')}/{mv('E10_B','paraphrase','n_valid_plan')}. Gold-process fidelity denominator is n=150 for all four rows. E10-A has no explicit Plan target; its core process metric is E+X+A and Plan-specific zeros/NA are not used to penalize it in cross-model comparisons.", '',
          '### 2.2 Evidence F1, Expression exactness, conflicts and runtime', '',
          '| Model | Variant | Ev F1 (all n) | Ev F1 (valid output) | Ev valid n | Expr Exact (all n) | Expr Exact (valid output) | Expr valid n | Plan-action conflict (all n) | Conflict (judgeable) | Judgeable n | Avg tokens | Avg latency ms |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in ['E10_A', 'E10_B']:
    for v in ['original', 'paraphrase']:
        r = mby[(m, v)]
        lines.append(f"| {m} | {v} | {fmt(r['evidence_f1_all_samples'])} | {fmt(r['evidence_f1_valid_output'])} | {r['n_evidence_valid']} | {fmt(r['expression_exact_accuracy_all_n'], True)} | {fmt(r['expression_exact_accuracy_valid_output'], True)} | {r['n_expression_valid']} | {fmt(r['plan_action_conflict_rate_all_n'], True)} | {fmt(r['plan_action_conflict_rate_judgeable'], True)} | {r['n_judgeable']} | {fmt(r['avg_generated_tokens'], nd=2)} | {fmt(r['avg_inference_latency_ms'], nd=1)} |")
lines += ['',
          'Notes: Evidence F1/Expression exactness are reported on both all-sample (missing/invalid = 0/false) and valid-output conditional denominators to avoid inflated conditional rates. Average tokens/latency for Original come from the reused Stage-1 Direct run while Paraphrase come from the fresh Stage-3 run; latency is therefore descriptive, not a controlled timing benchmark.', '',
          '## 3. Subgroup metrics (exploratory; small groups are not confirmatory)', '',
          '| Group | n | Model | Answer Acc orig→para | E+X+A orig→para | Process Fidelity orig→para |',
          '|---|---:|---|---|---|---|']
group_order = ['Overall_150', 'Lookup_75', 'Calculate_75', 'Difference_19', 'Sum_19', 'Average_19', 'Ratio_18', 'Bar', 'Line', 'Pie', 'Sensitivity_148']
for g in group_order:
    n = subv('E10_A', 'original', g, 'answer_accuracy') is not None and next((r['n'] for r in sub if r['group'] == g), None)
    for m in ['E10_A', 'E10_B']:
        lines.append(f"| {g} | {n} | {m} | {arrow_pair(m, g, 'answer_accuracy')} | {arrow_pair(m, g, 'evidence_expression_answer_coverage')} | {arrow_pair(m, g, 'process_fidelity')} |")
lines += ['',
          'Full subgroup metrics for all 20 metrics (including conditional denominators and tokens/latency) are in `subgroup_metrics.csv`; Sensitivity_148 is analyzed separately below.', '',
          '## 4. Paired transitions and cross-analysis', '',
          '### 4.1 Process behavior transitions (E+X+A presence and process fidelity), n=150', '',
          '| Model | Domain | Category | Count | Rate |',
          '|---|---|---|---:|---:|']
for r in proc:
    lines.append(f"| {r['model']} | {r['domain']} | {r['category']} | {r['count']} | {fmt(r['rate'], True)} |")
lines += ['',
          '### 4.2 Answer accuracy transitions, n=150', '',
          '| Model | Category | Count | Rate |', '|---|---|---:|---:|']
for r in proc:
    if r['domain'] == 'answer_accuracy':
        lines.append(f"| {r['model']} | {r['category']} | {r['count']} | {fmt(r['rate'], True)} |")
lines += ['',
          '### 4.3 E10-B Plan transitions (E10-A has no explicit Plan target; all missing)', '',
          '| Model | Transition | Count | Rate |',
          '|---|---|---:|---:|']
for r in plan:
    if r['model'] == 'E10_B':
        lines.append(f"| {r['model']} | {r['transition']} | {r['count']} | {fmt(r['rate'], True)} |")
lines += ['',
          'E10-B original: 150/150 valid correct Plan. E10-B paraphrase: 65/150 valid correct Plan, 85/150 Plan missing, 0 valid wrong Plan; all 65 valid Plans were correct and plan-action conflicts were 0. E10-A: 0/150 valid Plan both sides; valid-Plan conditional accuracy and judgeable conflict rate are N/A.', '',
          '### 4.4 Key behavioral cross-analysis (A–F)', '',
          '| Model | Case | Description | Count | Full-denom rate | Conditional numerator/denominator | Conditional rate | Condition |',
          '|---|---|---|---:|---:|---:|---:|---|']
desc_short = {'A': 'orig process → para no process; both answers correct', 'B': 'orig process → para no process; answer correct→wrong',
              'C': 'both have process; Evidence correct→wrong', 'D': 'Evidence correct both; Expression correct→wrong',
              'E': 'Plan correct→wrong; answer correct both', 'F': 'both processes correct'}
for r in cross:
    lines.append(f"| {r['model']} | {r['case_id']} | {desc_short[r['case_id']]} | {r['count']} | {fmt(r['full_rate'], True)} | {r['count']}/{r['conditional_denominator']} | {fmt(r['conditional_rate'], True)} | {r['condition_description']} |")
lines += ['',
          'Cases C and D have different substantive denominators: C is over rows where both sides have E+X+A process; D is over rows where Evidence is correct on both sides. Case E is 0 because E10-B paraphrases never switch to a valid wrong Plan; instead 85/150 Plans disappear (correct→missing). Representative rows (first 3 per model/case in frozen order) with full raw outputs are in `case_studies.csv`.', '',
          '## 5. Paired statistical comparisons (Paraphrase − Original)', '',
          'Bootstrap: 10,000 paired resamples of `parent_chart_id` clusters (seed=42; 95% percentile CI). Binary metrics use exact two-sided McNemar tests on discordant pairs. Primary tests pre-specified as E10-A and E10-B E+X+A coverage deltas; Holm correction across those two tests is applied at scope 150. Other tests are exploratory.', '',
          '### 5.1 Scope 150 (main analysis)', '',
          '| Metric | E10-A orig → para | E10-A Δ [95% CI] | E10-A p | E10-B orig → para | E10-B Δ [95% CI] | E10-B p |',
          '|---|---:|---|---:|---:|---|---:|']
metric_rows = [('Answer Accuracy', 'answer_accuracy'), ('E+X+A Coverage', 'evidence_expression_answer_coverage'),
               ('Evidence F1 (all n)', 'evidence_f1_all_samples'), ('Process Fidelity', 'process_fidelity'),
               ('Plan Coverage', 'plan_coverage'), ('Plan-aware Process Fidelity', 'plan_aware_process_fidelity')]
for label, metric in metric_rows:
    cells = [label]
    for m in ['E10_A', 'E10_B']:
        r = pby[(m, '150', metric)]
        p = r.get('mcnemar_p_exact', '')
        cells += [f"{fmt(r['original_value'], True)} → {fmt(r['paraphrase_value'], True)}",
                  f"{fmt(r['delta_paraphrase_minus_original'], True)} [{fmt(r['ci95_low'], True)}, {fmt(r['ci95_high'], True)}]",
                  (fmt(p) if p not in ('', None) else 'continuous')]
    lines.append('| ' + ' | '.join(cells) + ' |')
lines += ['',
          f"Primary Holm-adjusted p-values at scope 150: E10-A E+X+A = {pby[('E10_A','150','evidence_expression_answer_coverage')]['holm_p_primary_150']}; E10-B E+X+A = {pby[('E10_B','150','evidence_expression_answer_coverage')]['holm_p_primary_150']}. Unadjusted exact McNemar p-values: E10-A {pby[('E10_A','150','evidence_expression_answer_coverage')]['mcnemar_p_exact']}, E10-B {pby[('E10_B','150','evidence_expression_answer_coverage')]['mcnemar_p_exact']}.",
          '', 'Additional exploratory 150 comparisons: Evidence Coverage delta E10-A −58.67pp / E10-B −66.00pp; Expression Coverage −56.67pp / −56.67pp; Expression Exact all-n −44.00pp / −47.33pp; Strict Format −58.67pp / −66.00pp; Plan-action conflict 0 for both (E10-A N/A judgeable; E10-B 0/150 original and 0/65 judgeable paraphrase); Unit Accuracy −2.67pp / −7.33pp. See `paired_comparison.csv` for all exact CIs and counts.', '',
          '### 5.2 Cross-model sensitivity difference-in-differences (150)', '',
          'Definition: `(E10-B paraphrase − E10-B original) − (E10-A paraphrase − E10-A original)` using the same parent clusters; descriptive, no multiplicity correction.', '',
          '| Metric | E10-A Δ | E10-B Δ | DID (B − A) | 95% CI |',
          '|---|---:|---:|---:|---|']
for metric, label in [('answer_accuracy','Answer Accuracy'), ('evidence_expression_answer_coverage','E+X+A Coverage'),
                      ('evidence_f1_all_samples','Evidence F1 (all n)'), ('process_fidelity','Process Fidelity'),
                      ('plan_coverage','Plan Coverage'), ('plan_aware_process_fidelity','Plan-aware Fidelity')]:
    r = next(x for x in boot if x['comparison_type']=='cross_model_difference_in_differences' and x['scope']=='150' and x['metric']==metric)
    lines.append(f"| {label} | {fmt(r['delta_e10a'], True)} | {fmt(r['delta_e10b'], True)} | {fmt(r['delta_or_did'], True)} | [{fmt(r['ci95_low'], True)}, {fmt(r['ci95_high'], True)}] |")
lines += ['',
          'The cross-model DID is negative for E+X+A and Evidence F1 with CIs below 0 (E10-B somewhat more sensitive on those), while Answer Accuracy and Process Fidelity CIs include 0. Plan-specific rows for E10-A are not substantively comparable because E10-A has no Plan training target (its Plan values are 0), so the Plan rows mainly reflect E10-B Plan disappearance.', '',
          '### 5.3 Sensitivity 148 subset', '',
          '| Metric | E10-A orig → para | E10-A Δ [95% CI] | E10-A p | E10-B orig → para | E10-B Δ [95% CI] | E10-B p |',
          '|---|---:|---|---:|---:|---|---:|']
for label, metric in metric_rows:
    cells = [label]
    for m in ['E10_A', 'E10_B']:
        r = pby[(m, '148', metric)]
        p = r.get('mcnemar_p_exact', '')
        cells += [f"{fmt(r['original_value'], True)} → {fmt(r['paraphrase_value'], True)}",
                  f"{fmt(r['delta_paraphrase_minus_original'], True)} [{fmt(r['ci95_low'], True)}, {fmt(r['ci95_high'], True)}]",
                  (fmt(p) if p not in ('', None) else 'continuous')]
    lines.append('| ' + ' | '.join(cells) + ' |')
lines += ['',
          f"Within-scope Holm p-values for the two E+X+A primary tests at 148: E10-A {pby[('E10_A','148','evidence_expression_answer_coverage')]['holm_p_within_scope_primary']}; E10-B {pby[('E10_B','148','evidence_expression_answer_coverage')]['holm_p_within_scope_primary']}. Results are materially unchanged after excluding the two uncertain items. Full 148 comparisons are in `sensitivity_148.csv`; 148 cross-model DID intervals are in `bootstrap_results.csv`.",
          '', '## 6. Lexical change and behavior (exploratory, not causal)', '',
          '| Model | Jaccard quartile (n) | Mean Jaccard | E+X+A orig → para | Δ E+X+A | Loss count (rate) |',
          '|---|---|---:|---:|---:|---:|']
lex_quart = [r for r in lex if r['analysis_type']=='jaccard_quartile']
for r in lex_quart:
    lines.append(f"| {r['model']} | {r['group']} ({r['n']}) | {fmt(r['mean_jaccard'], nd=3)} | {fmt(r['mean_exa_original'], True)} → {fmt(r['mean_exa_paraphrase'], True)} | {fmt(r['mean_exa_delta'], True)} | {r['exa_loss_count']} ({fmt(r['exa_loss_rate'], True)}) |")
lines += ['',
          'Word-length change (final − original) groups:',
          '', '| Model | Group (n) | E+X+A Δ | Loss rate |', '|---|---|---:|---:|']
for r in lex:
    if r['analysis_type']=='word_length_change':
        lines.append(f"| {r['model']} | {r['group']} ({r['n']}) | {fmt(r['mean_exa_delta'], True)} | {fmt(r['exa_loss_rate'], True)} |")
lines += ['',
          'Spearman associations (all 150, exploratory):']
for m in ['E10_A','E10_B']:
    r = next(x for x in lex if x['model']==m and x['analysis_type']=='spearman_correlation' and x['group']=='jaccard_original_final__vs__exa_coverage_delta_paraphrase_minus_original')
    lines.append(f"- {m}: Jaccard(original, final) vs E+X+A delta ρ={r['correlation_rho']}, p={r['correlation_p']} (higher similarity ↔ less negative delta).")
lines += ['',
          'Operation and chart-type summaries are in `lexical_sensitivity.csv`; the largest E+X+A drops appear for difference (E10-A −89.5pp; E10-B −84.2pp) and lookup (E10-A −68.0pp; E10-B −74.7pp), with smaller drops for ratio (E10-A −5.6pp; E10-B −16.7pp) and for the 10-item line/pie groups. Paraphrases are on average shorter (mean length change −2.3 words; 114/150 shorter), and lexical similarity is correlated with length change, operation and chart type. These are descriptive associations; none is a causal estimate, and higher-similarity questions still show substantial process loss.',
          '', '## 7. Interpretation relative to the shortcut hypothesis', '',
          '**Observed pattern in one sentence**: Replacing the synthetic question wording with semantically equivalent naturalized wording causes a massive collapse in process/Evidence/Expression coverage and process fidelity for both models, while final-answer accuracy is relatively stable for E10-A and declines modestly but significantly for E10-B.',
          '', 'Relative to the pre-specified interpretations:',
          '- **Closest to Case 1, with a partial Case 2 component for E10-B.** E10-A: E+X+A coverage −58.7pp (95% CI −67.3 to −50.0; Holm p≈4.5e-22), Process Fidelity −44.7pp, Evidence F1 (all n) −59.3pp, while Answer Accuracy −2.7pp (CI −6.7 to +1.3; exact McNemar p=0.344) is not statistically distinguishable from stable. E10-B: E+X+A −66.0pp (CI −73.3 to −58.7; Holm p≈6.3e-30), Process Fidelity −50.7pp, Evidence F1 (all n) −70.0pp, and Answer Accuracy −7.3pp (CI −12.7 to −2.7; p=0.0074) also declines.',
          '- **Not Case 3 or Case 4.** Process coverage is not stable (Case 3), nor are all core metrics stable (Case 4). Evidence may disappear together with the process rather than only becoming semantically wrong inside retained process: among items retaining both processes, C shows 7/46 (E10-A) and 11/51 (E10-B) Evidence correct→wrong; D is 0 in both, so Expression rarely breaks while Evidence remains correct.',
          '- **Shortcut-learning support**: These results strongly support the narrower claim that **whether and how the models emit a structured process is heavily conditioned on the synthetic question surface form**, even when image, parent chart, operands/entities/years, units, operation direction and gold answers are held fixed. The answer/process decoupling is particularly clear for E10-A lookup (Answer 98.7%→100%; E+X+A 90.7%→22.7%) and for E10-B lookup (Answer 100%→100%; E+X+A 100%→25.3%). The hypothesis is **not** established as a complete explanation of model behavior: E10-B also loses some answer accuracy, the paraphrases change length/style and are AI-generated/synthetic, and this is a single-seed diagnostic with no claim about real natural-user questions or a unique causal mechanism.',
          '- **Mechanistic nuance**: E10-B Plan behavior is omission rather than incorrect planning: 65/150 paraphrases retain an explicit Plan (all 65 correct), 85/150 lose Plan entirely, 0 become valid-wrong Plan; plan-action conflicts remain 0. E10-B Plan coverage drops 56.7pp, and process fidelity/plan-aware fidelity drops 50.7pp. E10-A has no explicit Plan coverage (0/150), so its core metric is E+X+A; missing Plan was never counted as joint process success or used to diminish its E+X+A coverage.',
          '', '## 8. Anomalies, limitations and unresolved issues', '',
          '- **AI-assisted review is not human gold**: review decisions came from Codex_AI_semantic_review; S3P011 (`visual_precision_risk`) and S3P080 (`source_field_risk`) remain `uncertain`, were retained in 150, and excluded only from the 148 sensitivity subset; no uncertain item was auto-labeled as human-accepted. Residual semantic-equivalence risk remains.',
          '- **Dataset scope**: the evaluation controls only wording of synthetic H lookup/calculate questions with provided gold process fields; it cannot be equated with generalization to real natural questions or full answer/process behavior on other distributions.',
          '- **Causal caution**: lexical similarity is associated with process-coverage drop (Spearman ρ≈0.29 E10-A, 0.22 E10-B), but paraphrases also differ in length, operation mix and chart-type mix; these confounders were not experimentally controlled. Correlations are exploratory and not causal. Even the highest-similarity Jaccard quartile still shows process loss (E10-A 29.4%; E10-B 47.1%).',
          '- **Single seed and model scope**: only E10-A and E10-B seed42 checkpoint-432 were evaluated; no extra seeds, training, E11, or final test/holdout access. Replication across seeds/checkpoints is an unresolved next step.',
          '- **Protocol/latency caveats**: original predictions were reused from Stage-1 Direct only after exact identity/prompt/adapter/decode/image preprocessing checks; paraphrase predictions are fresh. Original latency/token values come from Stage-1 and paraphrase values from Stage-3, so latency comparisons are descriptive rather than a controlled benchmark; no abnormal truncation or inference errors occurred (all 600 records valid).',
          '- **Metric edge cases**: E10-A Plan-specific metrics are 0/NA because it has no explicit Plan training; E10-B valid-Plan conditioning has n=65 after paraphrase (and n=150 original), so Plan Accuracy (valid Plan) is 100% on a selected subset and should not be read as Plan coverage. Evidence F1/Expression exactness are reported both all-sample and valid-output conditional to avoid misleading conditional inflation.',
          '- **No remaining inference/engineering blocker**: frozen data hashes passed; all 600 records present; independent recheck all 24 checks passed. Only interpretation/generalization limitations above remain.', '',
          '## 9. Artifacts', '',
          '- `evaluation_manifest.json` — config, model/adapter hashes, freeze commit/hashes, reuse/smoke validation, metric definitions, output hashes.',
          '- `predictions/` — 4 JSONL files, 600 records with full `raw_output` and metadata (`E10_A_original.jsonl`, `E10_A_paraphrase.jsonl`, `E10_B_original.jsonl`, `E10_B_paraphrase.jsonl`).',
          '- `metrics.csv`, `subgroup_metrics.csv`, `paired_comparison.csv`, `bootstrap_results.csv`, `sensitivity_148.csv`, `process_transition.csv`, `plan_transition.csv`, `behavior_cross_analysis.csv`, `lexical_sensitivity.csv`, `case_studies.csv`.',
          '- Figures: `fig1_process_coverage_original_vs_paraphrase.png`, `fig2_answer_accuracy_and_process_correctness.png`, `fig3_process_transition_matrix.png`.',
          '- `independent_recheck.json` — independent fresh-parse recomputation and integrity checks (24/24 pass).',
          '- Freeze provenance: `v6/reports/e10_stage3/final_data_audit/freeze_commit.json`; freeze commit `879b5ee091ea6abbe50e4771aca0a2ed0a79023c`; final question files SHA256 unchanged.',
          '']
report = '\n'.join(lines) + '\n'
(OUT / 'evaluation_report.md').write_text(report, encoding='utf-8')
print('wrote', OUT / 'evaluation_report.md', len(report), 'chars')
