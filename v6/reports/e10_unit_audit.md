# E10 unit audit report

Generated from final cleaning execution; no mechanical unit addition was applied where units are non-standard or already represented. Full data: `v6/reports/e10_unit_audit.csv` / `.json`.

## Unit review sample decisions

| audit | lookup | category | action | before → after unit | basis |
|---|---|---|---|---|---|
| LA009 | `e10_lookup_0100` | 合法的单位省略 | keep_unchanged | `` → `` | Chart labels directly show 3.76 kg and subtitle says kilograms per animal; series is 'Eggs per bird, 1991'. Existing standardized unit vocabulary encodes %/pp/scale words/dollars only; kg is a non-standard physical ratio unit. Per 'do not mechanically add units', keep unitless; numeric label/table value 3.76 agrees. |
| LA025 | `e10_lookup_0299` | 明确单位缺失 | fix_unit | `` → `million` | Chart y-axis explicitly says Revenue in million GBP and labels 7.2; series 'Other'/table has no unit. 'million' is a supported scale unit; add unit million, value unchanged (7.2 million). |
| LA028 | `e10_lookup_0333` | 明确单位缺失 | fix_unit | `` → `billion` | Chart axis explicitly says Content spend in billion U.S. dollars and labels 1; series '2013'/table lacks unit. Add supported scale unit billion, value unchanged (1 billion). |
| LA033 | `e10_lookup_0384` | 明确单位缺失 | fix_unit | `` → `%` | Chart title explicitly says '% following each story very closely'; series 'Values' and table omit %. % is a supported unit; add %, value unchanged (16%). |
| LA043 | `e10_lookup_0441` | 合法的单位省略 | keep_unchanged | `` → `` | Chart labels directly show 0.18 hectares and subtitle defines hectares per person; series 'Arable land use per person, 1975'. hectares is a non-standard physical ratio unit not in canonical unit vocabulary; keep unitless rather than mechanically adding. |
| LA047 | `e10_lookup_0478` | 明确单位缺失 | fix_unit | `` → `%` | Pie slice labels directly show President Obama 40%; table 'Value'=40.0 lacks %. % is supported; add %, value unchanged (40%). |
| LA058 | `e10_lookup_0577` | 明确单位缺失 | fix_unit | `` → `million` | Chart y-axis says Sales in millions and labels 18.5; series/table lacks unit. Add supported scale unit million, value unchanged (18.5 million). |
| LA066 | `e10_lookup_0644` | 明确单位缺失 | fix_unit | `` → `billion` | Chart y-axis says Profit in billion U.S. dollars and labels 1.75; series/table lacks unit. Add supported scale unit billion, value unchanged (1.75 billion). |
| LA095 | `e10_lookup_0900` | 明确单位缺失 | fix_unit_and_period | `` → `%` | Chart subtitle says '% of U.S. teens...' and labels 20; table 'Less often'=20.0 lacks %. Add supported %, value unchanged (20%). Also normalize table period '2014 2015' to chart label '2014-2015' in question/evidence; paired calc remains frozen E9 target. |
| FULL-UNIT-01 | `e10_lookup_0797` | 明确单位缺失 | fix_unit | `` → `%` | Full 974 look-up audit: chart data label directly reads 68.69% and axis ticks are %; table header lacks %. Add supported %, value unchanged (68.69%). |
| FULL-UNIT-02 | `e10_lookup_0533` | 明确单位缺失 | fix_unit | `` → `%` | Full 974 look-up audit: chart data label directly reads 4.85% and axis ticks are %; table header lacks %. Add supported %, value unchanged (4.85%). |
| FULL-UNIT-03 | `e10_lookup_0907` | 明确单位缺失 | fix_unit | `` → `%` | Full 974 look-up audit: chart data label directly reads 14.22% and axis ticks are %; table header lacks %. Add supported %, value unchanged (14.22%). |
| FULL-UNIT-04 | `e10_lookup_0066` | 明确单位缺失 | fix_unit | `` → `%` | Full 974 look-up audit: chart data label directly reads 1.26% and axis ticks are %; table header lacks %. Add supported %, value unchanged (1.26%). |

## Full-974 lookup audit adjudication

- Deterministic flags after remediation: **0**.
- Zero-valued targets reviewed: `e10_lookup_0425` is a genuine displayed 0 ('Orderbook' label 0 on chart) and `e10_lookup_0510` is a genuine 0% label; both retained. Wrong table-zero targets `e10_lookup_0502` (chart DK=1) and `e10_lookup_0183` (chart Israel Favorable=7) caused whole-parent replacements.
- OCR-uncertain cases (288) are listed separately in `e10_lookup_full_audit.csv`; no automatic pass is claimed. Examples: OCR-split/merged numbers, rounded-only OCR labels, parent tables containing other zero/nan cells, or context labels not captured by OCR.
- `e10_lookup_0974` (OCR `12.201` vs 12 201 formatting), `e10_lookup_0457` (OCR split `2`/`925`), `e10_lookup_0703` (OCR reversed `%8-`) are recorded as OCR-readability uncertainty, not auto-confirmed; no target change was made.
- `e10_lookup_0575`, `e10_lookup_0750`, `e10_lookup_0521`: OCR only confirmed rounded/split values; retained and recorded as uncertain (not auto pass).
