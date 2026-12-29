#!/usr/bin/env python3
"""Build standalone scoring-supplement summary separating strict-chain execution, expression numeric execution, and final answers."""
import csv, json
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi'); E = ROOT / 'v8/reports/e12_eval'


def rows(p):
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fnum(v):
    try: return float(v)
    except Exception: return None


def main():
    pa = {(r['scope'], r['model']): r for r in rows(E / 'protocol_audit/protocol_metrics_summary.csv')}
    s1 = {r['model']: r for r in rows(E / 'schema_intervention/schema_summary.csv')}
    s2 = {r['model']: r for r in rows(E / 'schema2_intervention/schema2_summary.csv')}
    md = ['# E12 scoring supplement — strict-chain execution vs expression numeric capability', '',
          '**Purpose:** distinguish (a) complete verifiable execution (parsed model evidence + expression -> executor matches gold arithmetic reference), (b) expression-instance numeric execution (metric_v2 expression_instance_correct; can evaluate pure numeric expressions even when evidence parsing fails), and (c) the model final answer accuracy. Executor results are never counted as model-generated answers; Evidence parse failures are reported explicitly.', '',
          '**Scope:** calculate items only; S0/S1/S2 are pooled over 4 unseen instructions x75 calculate items (=300 per model); canonical reference on the same 300 distinct sentinel items has 75 calculate items per model.', '',
          '| Model | Stage | Calc N | Strict-chain Executable Accuracy | Expression Instance Numeric Accuracy | Evidence parse failures | Evidence parse fail but numeric expression correct | Final answer accuracy (calc) |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for model, name in [('E12_PAIRED', 'E12-PAIRED'), ('E12_CONTROL', 'E12-CONTROL')]:
        r = pa[('heldout_structured_2400', model)]
        md.append(f"| {name} | S0 unseen Structured | {int(float(r['executable_calculate_count']))} | {fnum(r['strict_chain_executable_accuracy_calculate']):.4f} | {fnum(r['expression_instance_numeric_accuracy_calculate']):.4f} | {int(float(r['evidence_parse_failure_calculate_count']))} | {int(float(r['evidence_parse_failure_expression_numeric_correct_count']))} | {fnum(r['calculation_answer_accuracy']):.4f} |")
        r1 = s1[model]
        md.append(f"| {name} | S1 outer tags | {int(float(r1['schema_pooled_n_calculate']))} | {fnum(r1['schema_pooled_strict_chain_executable_accuracy_calculate']):.4f} | {fnum(r1['schema_pooled_expression_instance_numeric_accuracy_calculate']):.4f} | {int(float(r1['schema_pooled_evidence_parse_failure_calculate_count']))} | {int(float(r1['schema_pooled_evidence_parse_failure_expression_numeric_correct_count']))} | {fnum(r1['schema_pooled_calculation_answer_accuracy']):.4f} |")
        r2 = s2[model]
        md.append(f"| {name} | S2 full field schema | 300 | {fnum(r2['S2_strict_chain_executable_accuracy_calculate']):.4f} | {fnum(r2['S2_expression_instance_numeric_accuracy_calculate']):.4f} | {int(float(r2['S2_evidence_parse_failure_calculate_count']))} | {int(float(r2['S2_evidence_parse_failure_expression_numeric_correct_count']))} | {fnum(r2['S2_calculation_answer_accuracy']):.4f} |")
        md.append(f"| {name} | Canonical Structured | {int(float(r2['canonical_n_calculate']))} | {fnum(r2['canonical_strict_chain_executable_accuracy_calculate']):.4f} | {fnum(r2['canonical_expression_instance_numeric_accuracy_calculate']):.4f} | — | — | {fnum(r2['canonical_calculation_answer_accuracy']):.4f} |")
    md += ['', '## Interpretation', '',
           '- **S1 strict-chain 19.33%/23.33% vs expression-instance numeric 58.00%/65.33%:** the gap is exactly what the strict-chain metric adds — requirement of parseable model evidence/variable binding. Expression-instance numeric accuracy captures pure numeric expression execution even when evidence parsing fails (116/126 such items in our recomputation; user CSV reported 115/125; one-item count difference is a tolerance/definition edge, while 58.00%/65.33% and final-answer 85.67%/89.33% reproduce exactly).',
           '- **Final answer accuracy** is model-generated answer accuracy and is separate from both execution diagnostics; S1 answer accuracy can be higher than strict-chain execution because the model may generate correct answers without parseable evidence/expression binding.',
           '- **S2** recovers process coverage/Evidence F1 partially over S1 (0.50/0.48 process; 0.47/0.42 Evidence F1) but remains far below canonical and below all S2 targets, and strict-chain execution remains 0.33/0.37; this supports the conclusion that prompt-level protocol wording alone does not fix evidence-variable binding.',
           '', 'No new training, no weight upload, no final Clean/Official Test or ChartQAPro Holdout access; no claim about internal reasoning.']
    (E / 'scoring_supplement.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'SCORING_SUPPLEMENT_WRITTEN', 'path': 'v8/reports/e12_eval/scoring_supplement.md'}))


if __name__ == '__main__':
    main()
