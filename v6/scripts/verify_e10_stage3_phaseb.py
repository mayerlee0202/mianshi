#!/usr/bin/env python3
"""Independent Phase-B verification: sampling distribution, validators, checksums, review state."""
import csv, hashlib, json, re
from collections import Counter
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); D=ROOT/'v6/data/e10_stage3'; A=ROOT/'v6/reports/e10_stage3/paraphrase_audit'
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def norm(s): return re.sub(r'\s+',' ',str(s or '').strip().lower())
def main():
    checks={}; errs=[]
    def chk(k,c):
        checks[k]=bool(c)
        if not c: errs.append(k)
    frozen=load(D/'frozen_original_150.jsonl'); pairs=load(D/'paraphrase_pairs_150.jsonl'); idx=list(csv.DictReader(open(D/'paraphrase_index.csv'))); rev=list(csv.DictReader(open(A/'paraphrase_review_150.csv')))
    chk('frozen_150',len(frozen)==150); chk('pairs_150',len(pairs)==150); chk('index_150',len(idx)==150); chk('review_150',len(rev)==150)
    chk('unique_pairs',len({r['pair_id'] for r in pairs})==150); chk('unique_parents',len({r['parent_chart_id'] for r in pairs})==150); chk('unique_original_ids',len({r['original_id'] for r in pairs})==150)
    chk('lookup_75',sum(r['task_type']=='lookup' for r in pairs)==75); chk('calculate_75',sum(r['task_type']=='calculate' for r in pairs)==75)
    chk('ops_19_19_19_18',dict(Counter(r['operation'] for r in pairs if r['task_type']=='calculate'))=={'difference':19,'sum':19,'average':19,'ratio':18})
    chk('one_per_parent',len({r['parent_chart_id'] for r in frozen})==150)
    fm={r['pair_id']:r for r in frozen}
    chk('pair_frozen_alignment',all(r['original_question']==fm[r['pair_id']]['original_question'] and r['parent_chart_id']==fm[r['pair_id']]['parent_chart_id'] and r['image']==fm[r['pair_id']]['image'] for r in pairs))
    chk('gold_preserved',all(r['gold_answer']==fm[r['pair_id']]['gold_answer'] and r['gold_evidence']==fm[r['pair_id']]['gold_evidence'] and r['gold_expression']==fm[r['pair_id']]['gold_expression'] for r in pairs))
    chk('rewrites_unique',len({norm(r['paraphrase_question']) for r in pairs})==150)
    chk('rewrites_differ',all(norm(r['paraphrase_question'])!=norm(r['original_question']) for r in pairs))
    # entity coverage independently (each evidence category/series exact normalized substring in rewrite)
    def missing(r):
        out=[]
        for e in r['gold_evidence']:
            for k in ('category','series'):
                ent=str(e.get(k,'')); 
                if ent and norm(ent) not in norm(r['paraphrase_question']): out.append((k,ent))
        return out
    miss=[(r['pair_id'],missing(r)) for r in pairs if missing(r)]
    chk('all_gold_entities_present',not miss)
    # new numbers independently
    newnum=[]
    for r in pairs:
        n=lambda s:set(re.findall(r'(?<![a-z])\d+(?:[.,]\d+)?%?',norm(s)))
        allowed=n(r['original_question'])
        for e in r['gold_evidence']:
            allowed |= n(str(e.get('category',''))) | n(str(e.get('series','')))
        extra=n(r['paraphrase_question'])-allowed
        if extra: newnum.append((r['pair_id'],sorted(extra)))
    chk('no_new_numbers',not newnum)
    chk('initial_review_pending',all(r['review_status']=='pending' for r in rev))
    chk('review_human_fields_blank',all(not r['edited_question'] and not r['review_notes'] and not r['reviewer'] and not r['reviewed_at'] for r in rev))
    # checksums verify
    cs=(D/'checksums.sha256').read_text().strip().splitlines(); csm={}
    for line in cs:
        h,rel=line.split(None,1); p=ROOT/rel.strip(); actual=hashlib.sha256(p.read_bytes()).hexdigest(); csm[rel.strip()]=actual==h
    chk('checksums_all_ok',all(csm.values()))
    # HTML basic checks
    html=(A/'paraphrase_review_offline.html').read_text()
    chk('html_has_150_cards',html.count("class='card'")==150)
    chk('html_images_embedded',html.count("data:image/png;base64,")==150)
    chk('html_has_review_options',all(x in html for x in ["value='accept'","value='revise'","value='reject'","value='uncertain'"]))
    chk('html_has_save_export', 'saveProgress' in html and 'exportCSV' in html)
    chk('html_no_model_prediction_terms',not any(x in html.lower() for x in ['e10_a','e10_b','answer_accuracy','prediction.jsonl','generated output']))
    val=json.loads((A/'validation_report.json').read_text())
    chk('validator_all_structural_pass',val['all_structural_checks_pass'])
    chk('risk_rows_match',val['risk_count']==sum(1 for r in pairs if r['risk_flags'])==sum(1 for r in rev if r['auto_risk_flags']))
    samples=json.loads((D/'sampling_config.json').read_text())
    chk('sampling_distribution_matches',samples['actual_counts']['total']==150 and samples['actual_counts']['unique_parents']==150 and samples['actual_counts']['operations_calculate']=={'difference':19,'sum':19,'average':19,'ratio':18})
    out={'schema':'v6_e10_stage3_phaseb_verification_v1','all_pass':len(errs)==0,'n_checks':len(checks),'failed_checks':[k for k,v in checks.items() if not v],'errors':errs,
         'counts':{'pairs':len(pairs),'lookup':sum(r['task_type']=='lookup' for r in pairs),'calculate':sum(r['task_type']=='calculate' for r in pairs),'unique_parents':len({r['parent_chart_id'] for r in pairs}),
                   'risk_count':sum(1 for r in pairs if r['risk_flags']),'risk_pair_ids':[r['pair_id'] for r in pairs if r['risk_flags']],'checksums_ok':csm},
         'checks':checks}
    (ROOT/'v6/reports/e10_stage3/phase_b_verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['all_pass','n_checks','failed_checks','errors','counts']},ensure_ascii=False,indent=2))
    if not out['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()
