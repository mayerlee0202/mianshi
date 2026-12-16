# D6.4 Preflight Verification

All checks pass: `True`

## Hash checks

- `protocol_hash_matches_freeze`: True
- `protocol_md_hash_matches_freeze`: True
- `template_hash_matches_freeze`: True
- `prompt_builder_hash_matches_freeze`: True
- `policy_hash_matches_freeze`: True
- `policy_manifest_hash_matches_freeze`: True
- `p2_hash_matches_freeze`: True
- `model_E0`: True
- `model_E7`: True
- `model_Mix`: True
- `model_E8`: True
- `model_E9`: True
- `dataset_official`: True
- `dataset_clean`: True
- `dataset_chartqapro_holdout`: True
- `all_script_hashes_match`: True
- `holdout_all_300_unique`: True
- `holdout_stored_image_sha256_matches`: True
- `holdout_no_train_overlap`: True
- `holdout_no_historical_chartqapro_eval_overlap`: True
- `holdout_answers_not_read_for_isolation`: True

## Holdout image isolation

- `holdout_records`: 300
- `holdout_unique_image_paths`: 300
- `holdout_unique_image_sha256`: 300
- `holdout_all_300_unique`: True
- `holdout_stored_image_sha256_matches_actual`: True
- `training_records_used_for_mix`: 3448
- `training_unique_images`: 1941
- `historical_chartqapro_eval_records`: 300
- `historical_unique_images`: 300
- `holdout_train_path_overlap`: 0
- `holdout_train_sha256_overlap`: 0
- `holdout_historical_eval_path_overlap`: 0
- `holdout_historical_eval_sha256_overlap`: 0
- `holds_out_answer_values_read`: False

No Holdout answer values were read during this preflight audit; only id/image/image_sha256 fields were used.
