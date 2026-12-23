# D6.5 Targeted Diagnostics Report

Scope: existing predictions, historical E0 predictions, and training manifests only. No model inference, no training, no modification of frozen D6.4 scores, no Holdout tuning.

## A. E0 answer-extraction and prompt-confound audit (Clean Test n=2471)

Current frozen scorer: `1482/2471 = 59.98%`.

| item | count / value |
|---|---:|
| current extractor unparseable | 725/2471 (29.34%) |
| unparseable Human | 509/1234 (41.25%) |
| unparseable Augmented | 216/1237 (17.46%) |
| gold value mentioned in raw (unparseable subset) | 615/725 |
| gold value present in final sentence (unparseable subset) | 531/725 |
| alt extractor last_non_year_last_sentence | 1788/2471 (72.36%) |
| alt extractor last_non_year_any | 1768/2471 (71.55%) |
| alt extractor last_num_any | 1798/2471 (72.76%) |
| historical E0 official relaxed accuracy | 78.67% |
| historical E0 under current content scorer | 78.63% |
| historical E0 mean output tokens | 4.4 |
| current E0 direct mean output tokens | 60.2 |

Interpretation: current E0 native-prompt replies are verbose; 725/2471 cannot be parsed by the frozen extractor. Alternative final-sentence/number heuristics recover 71.6–72.8%, still below historical E0's 78.67% under the earlier short-answer prompt. This is both an extraction failure and a prompt-confounded baseline; the D6.4 E0−E9 gap cannot be attributed solely to visual understanding. Cases: `e0_extraction_cases.csv`.

## B. Direct lookup vs calculation (Clean Test; keyword classifier)

Classifier created 1797 lookup-like and 674 calc-like questions; cue counts: `{"change": 76, "average": 160, "sum": 182, "difference": 235, "ratio": 64, "addition": 21}`. Human lookup/calc: 716/518; Augmented: 1081/156. This is a heuristic cue classifier, not gold task-type annotation.

| model | Direct lookup-like | Direct calc-like | Execution lookup-like | Execution calc-like |
|---|---:|---:|---:|---:|
| E0 | 68.22% (1226/1797) | 37.98% (256/674) | 55.59% (999/1797) | 49.55% (334/674) |
| E7-150 | 70.56% (1268/1797) | 46.14% (311/674) | 36.56% (657/1797) | 38.58% (260/674) |
| Mix-432 | 87.15% (1566/1797) | 62.46% (421/674) | 10.18% (183/1797) | 31.60% (213/674) |
| E8-432 | 87.42% (1571/1797) | 61.72% (416/674) | 3.95% (71/1797) | 30.86% (208/674) |
| E9-432 | 87.31% (1569/1797) | 62.31% (420/674) | 13.58% (244/1797) | 34.27% (231/674) |

Use `lookup_vs_calc.csv` for Official and Human/Augmented splits and `lookup_vs_calc_bootstrap.csv` for paired CIs (E9 vs baselines, Direct).

## C. Expression generation / unnecessary computation (Clean Test)

Lookup-like task with an arithmetic operator in the model-generated expression is treated as unnecessary computation (heuristic).

| model | All operator expr | Lookup-like operator expr | Lookup two+ evidence | Calc-like operator expr |
|---|---:|---:|---:|---:|
| E0 | 919/2471 (37.19%) | 435/1797 (24.21%) | 177/1797 | 484/674 (71.81%) |
| E7-150 | 1300/2471 (52.61%) | 731/1797 (40.68%) | 1742/1797 | 569/674 (84.42%) |
| Mix-432 | 2236/2471 (90.49%) | 1585/1797 (88.20%) | 1510/1797 | 651/674 (96.59%) |
| E8-432 | 2328/2471 (94.21%) | 1688/1797 (93.93%) | 1352/1797 | 640/674 (94.96%) |
| E9-432 | 2064/2471 (83.53%) | 1463/1797 (81.41%) | 1727/1797 | 601/674 (89.17%) |

E9 Clean operator-expression rate: overall 2064/2471 (83.53%), Human 993/1234, Augmented 1071/1237. Operation counts on calc-like questions: `{"difference": 299, "sum": 161, "ratio": 53, "none": 27, "average": 72, "invalid_expr": 62}`; on lookup-like questions: `{"difference": 1160, "sum": 252, "invalid_expr": 121, "none": 227, "ratio": 33, "average": 4}`. Cases: `unnecessary_computation_cases.csv`; confusion: `operation_confusion.csv`.

## D. Error decomposition (Clean Test; existing D6.4 predictions)

| model | Direct correct / SA wrong | of which lookup unnecessary op | lookup gold absent in evidence | Execution fixes SA | Execution degrades SA | Execution unavailable |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 420/2471 | 150 | 322 | 0 | 0 | 2471 |
| E7-150 | 791/2471 | 436 | 254 | 7 | 9 | 1278 |
| Mix-432 | 1655/2471 | 1346 | 560 | 3 | 12 | 548 |
| E8-432 | 1779/2471 | 1461 | 664 | 5 | 6 | 705 |
| E9-432 | 1596/2471 | 1246 | 437 | 4 | 11 | 294 |

Interpretation: the dominant natural-test failure of structured protocols is task planning/over-computation, not arithmetic execution: structured answer is often wrong while the deterministic executor is valid; execution fixes only a small number and can also degrade answers. For lookup-like questions, evidence often already contains the gold value while the model still emits an arithmetic expression. Diagnostic cases: `error_decomposition_cases.csv`. Controlled synthetic/counterfactual evidence from D6.2/D6.3 remains the stronger evidence for arithmetic-execution gains; natural-test error attribution is heuristic and does not modify frozen scores.

## E. Training-data association

| dataset | group | n | P2 instruction in user prompt | native prompt | process assistant | expression with operator | calc-like question | lookup-like question |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v5_mix | S | 1948 | 0 | 1948 | 1948 | 1948 | 1948 | 0 |
| v5_mix | N | 1500 | 0 | 1500 | 0 | 0 | 379 | 1121 |
| v4_E7_ordinary_lora | S | 1948 | 0 | 1948 | 1948 | 1948 | 1948 | 0 |

Finding: P2 instruction text is absent from both v5 mix and v4 E7 user prompts (0/n). The actual training confound is **process labels ↔ synthetic arithmetic S samples**: S has structured evidence/expression/answer, while natural N has answer-only supervision; P2 is an inference-time prompt that activates learned arithmetic/structured behavior on natural questions. This refines the initial P2-prompt hypothesis.

## Conclusions and recommended next experiment

- Do not write the D6.4 20.51pp E0→E9 gap as an unqualified visual-understanding gain; E0 is affected by answer extraction and prompt difference.
- Structured process supervision does not transfer reliably to natural questions: over-computation/task-planning failure dominates, while deterministic execution repairs relatively few errors.
- D6.5 supports the proposed **Adaptive Visual Reasoning** direction (predict whether calculation is needed before generating expression/executing), but this report is diagnostic only; no E10/training or Holdout tuning was performed.
- Recommended subsequent work (not executed here): explicit task-type/necessity-of-calculation labels and a planning gate, evaluated first on dev/Clean, not Holdout.
