# clean_final QC protocol

- clean_final is derived from clean_v2 by excluding 52 pre-flagged samples (26 parents); no new samples are generated.
- Final size: 1,948 questions / 985 parents. All parents remain in the S pool; H/N and H table overlaps are zero.
- Original blind audit v2 is preserved unchanged. It remains 0/100 and is **not** a 95% human-audit pass.
- Formal training is not started. Smoke training is allowed only for engineering checks.
- Full training remains gated by the preserved audit_v2 gate.
