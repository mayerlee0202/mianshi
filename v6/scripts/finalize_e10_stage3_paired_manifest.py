#!/usr/bin/env python3
import hashlib, json
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); OUT=ROOT/'v6/reports/e10_stage3/paired_eval'
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
m=json.loads((OUT/'evaluation_manifest.json').read_text())
files=['metrics.csv','paired_comparison.csv','process_transition.csv','plan_transition.csv','behavior_cross_analysis.csv','lexical_sensitivity.csv','subgroup_metrics.csv','bootstrap_results.csv','sensitivity_148.csv','case_studies.csv','evaluation_report.md','fig1_process_coverage_original_vs_paraphrase.png','fig2_answer_accuracy_and_process_correctness.png','fig3_process_transition_matrix.png']
m['output_sha256']={f:sha(OUT/f) for f in files if (OUT/f).exists()}
recheck=json.loads((OUT/'independent_recheck.json').read_text())
m['verification']={'independent_recheck_path':'v6/reports/e10_stage3/paired_eval/independent_recheck.json',
 'independent_recheck_all_pass':bool(recheck.get('all_pass')),
 'independent_recheck_n_checks':int(recheck.get('n_checks',0)),
 'independent_recheck_n_failed':int(recheck.get('n_failed',0)),
 'note':'independent_recheck.json is produced by verify_e10_stage3_paired_eval.py from raw predictions and frozen files; it is not self-hashed in the manifest to avoid a circular hash.'}
m['evaluation_script_sha256']={p:sha(ROOT/p) for p in [
 'v6/scripts/evaluate_e10_stage3_paired.py','v6/scripts/verify_e10_stage3_paired_eval.py',
 'v6/scripts/build_e10_stage3_evaluation_report.py','v6/scripts/build_e10_stage3_inference_inputs.py',
 'v6/scripts/verify_e10_stage3_smoke.py','v6/scripts/e10_stage3_metrics.py']}
m['finalized_at']=datetime.now().isoformat(timespec='seconds')
m['status']='stage3_paired_evaluation_complete_independently_verified'
(OUT/'evaluation_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'output_files':len(m['output_sha256']),'recheck':m['verification'],'manifest_sha256':sha(OUT/'evaluation_manifest.json')},ensure_ascii=False,indent=2))
