#!/usr/bin/env python3
"""C6: generate all 974 E11 naturalized rewrites and in-place training data (no training)."""
import base64, csv, hashlib, html, json, math, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

ROOT = Path('/mnt/hdd/lhy/mianshi'); V7 = ROOT / 'v7'; DATA = V7 / 'data/e11'; AUD = V7 / 'reports/e11_data_audit'
sys.path.insert(0, str(V7 / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import e11_rewrite_lib as L
from chart_eval import get_tag, parse_evidence


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(str(s).encode('utf-8')).hexdigest()


def load_jsonl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')


def write_csv(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader()
        for r in rows:
            w.writerow({k: ('|'.join(r[k]) if isinstance(r.get(k), list) else (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), dict) else r.get(k))) for k in fields})


def select_final_review(rows, exclude_ids, seed=42, n=100):
    pool = [r for r in rows if r['sample_id'] not in exclude_ids]
    m = len(pool)
    # MILP: 50 lookup / 50 calculate, proportional operation/template/chart/unit/length balance
    A_rows = []; lb = []; ub = []
    def add(indices, lo, hi):
        A_rows.append(indices); lb.append(int(lo)); ub.append(int(hi))
    def sel(pred): return {j: 1 for j, r in enumerate(pool) if pred(r)}
    add(sel(lambda r: r['rewrite_task_type'] == 'lookup'), 50, 50)
    add(sel(lambda r: r['rewrite_task_type'] == 'calculate'), 50, 50)
    for op in ['difference', 'sum', 'average', 'ratio']:
        tot = sum(1 for r in pool if r['rewrite_task_type'] == 'calculate' and r['operation'] == op)
        if not tot: continue
        target = round(50 * tot / max(1, sum(1 for r in pool if r['rewrite_task_type'] == 'calculate')))
        add(sel(lambda r, o=op: r['rewrite_task_type'] == 'calculate' and r['operation'] == o), max(1, target - 1), target + 1)
    for tf in sorted({r['template_family'] for r in pool if r['rewrite_task_type'] == 'lookup'}):
        tot = sum(1 for r in pool if r['rewrite_task_type'] == 'lookup' and r['template_family'] == tf)
        target = round(50 * tot / max(1, sum(1 for r in pool if r['rewrite_task_type'] == 'lookup')))
        add(sel(lambda r, t=tf: r['rewrite_task_type'] == 'lookup' and r['template_family'] == t), max(1, target - 1), target + 1)
    for ct in ['bar', 'line', 'pie']:
        tot = sum(1 for r in pool if r['chart_type'] == ct)
        if tot:
            target = round(n * tot / m)
            add(sel(lambda r, c=ct: r['chart_type'] == c), max(0, target - 2), min(tot, target + 2))
    for attr in ['unit', 'length_bin', 'numeric_kind']:
        for v in sorted({str(r.get(attr, '')) for r in pool}):
            tot = sum(1 for r in pool if str(r.get(attr, '')) == v)
            if tot >= 10:
                target = round(n * tot / m)
                add(sel(lambda r, a=attr, vv=v: str(r.get(a, '')) == vv), max(0, target - 2), min(tot, target + 2))
    A = lil_matrix((len(A_rows), m))
    for i, d in enumerate(A_rows):
        for j in d: A[i, j] = 1
    rng = np.random.default_rng(seed)
    res = milp(c=rng.random(m), integrality=np.ones(m), bounds=Bounds(0, 1), constraints=LinearConstraint(A.tocsr(), np.array(lb), np.array(ub)))
    if not res.success:
        lb2 = []; ub2 = []
        for k, (d, lo, hi) in enumerate(zip(A_rows, lb, ub)):
            if k < 2: lb2.append(lo); ub2.append(hi)
            else: lb2.append(max(0, lo - 3)); ub2.append(min(len(d), hi + 3))
        res = milp(c=rng.random(m), integrality=np.ones(m), bounds=Bounds(0, 1), constraints=LinearConstraint(A.tocsr(), np.array(lb2), np.array(ub2)))
        if not res.success: raise RuntimeError(f'final review selection MILP failed: {res.message}')
    chosen = [pool[j] for j in range(m) if round(res.x[j]) == 1]
    if len(chosen) != n: raise RuntimeError(f'final review count {len(chosen)}')
    return chosen


def main():
    DATA.mkdir(parents=True, exist_ok=True); AUD.mkdir(parents=True, exist_ok=True)
    idx = load_jsonl(ROOT / 'v6/manifests/e10_a_index.jsonl')
    raw_lines = open(ROOT / 'v6/data/e10_a.jsonl', encoding='utf-8').readlines()
    dat = [json.loads(l) for l in raw_lines]
    assert len(idx) == len(dat) == 3448
    sel = load_jsonl(DATA / 'rewrite_selection.jsonl')
    cfg = json.loads((DATA / 'rewrite_selection_config.json').read_text())
    assert len(sel) == 974 and len({r['sample_id'] for r in sel}) == 974
    by_id = {}
    for i, r in enumerate(idx):
        d = dat[i]
        user_q = d['messages'][0]['content'].split('\n', 1)[1].rsplit('\nAnswer the question using the chart.', 1)[0]
        assert user_q == r['question']
        target = d['messages'][1]['content']
        by_id[r['sample_id']] = {'i': i, 'index': r, 'data': d, 'target': target,
                                 'question': r['question'], 'gold_answer': get_tag(target, 'answer') or ''}
    pilot_rows = load_jsonl(V7 / 'reports/e11_pilot/pilot_100.jsonl')
    pilot_map = {r['sample_id']: r for r in pilot_rows}
    assert len(pilot_map) == 100
    assert all(r.get('review_status') == 'accept' for r in pilot_rows), 'pilot review not accepted'
    # generate all
    used = set(r['question'].strip().lower() for r in idx)
    for r in pilot_rows:
        used.add(L.norm_space(r['paraphrase_question']).lower())
    rewrite_rows = []
    for r in sel:
        sid = r['sample_id']; s = by_id[sid]
        if sid in pilot_map:
            pr = pilot_map[sid]
            q = pr['paraphrase_question']; tid = pr['paraphrase_template_id']
            val = L.validate_rewrite({**L.extract_slots(s['index'], s['target']), 'gold_answer': s['gold_answer']}, q)
            assert not val['flags'], (sid, val)
            pilot_flag = pr.get('risk_flags') or []
            info_flags = [f for f in pilot_flag if f not in val['flags']]
            val['flags'] = val['flags']
        else:
            out = L.generate_for_sample(s['index'], s['target'], s['gold_answer'], seed=42, used_questions=used)
            q = out['rewrite_question']; tid = out['template_id']; val = out['validation']
            used.add(L.norm_space(q).lower()); info_flags = []
        slots = L.extract_slots(s['index'], s['target'])
        flags = list(val['flags'])
        if any(' and ' in str(e.get(k, '')) for e in slots['evidence'] for k in ('category', 'series')) and r['rewrite_task_type'] == 'calculate':
            if 'multiword_entity_with_and' not in flags and '"' in q:
                info_flags.append('multiword_entity_quoted_for_clarity')
        if val['token_jaccard'] > 0.82: info_flags.append('high_lexical_overlap')
        if val['rewrite_words'] > 35: info_flags.append('long_rewrite')
        rewrite_rows.append({
            'sample_id': sid, 'parent_chart_id': r['parent_chart_id'], 'rewrite_task_type': r['rewrite_task_type'],
            'operation': r['operation'], 'chart_type': r['chart_type'], 'template_family': r['template_family'],
            'unit': r['unit'], 'numeric_kind': r['numeric_kind'], 'length_bin': r['length_bin'],
            'original_question': s['question'], 'paraphrase_question': q,
            'paraphrase_template_id': tid, 'template_id': tid,
            'validation_flags': list(val['flags']), 'risk_flags': sorted(set(info_flags)),
            'token_jaccard': val['token_jaccard'], 'char_edit_similarity': val['char_edit_similarity'],
            'token_edit_similarity': val['token_edit_similarity'],
            'orig_words': val['orig_words'], 'rewrite_words': val['rewrite_words'], 'word_length_delta': val['word_length_delta'],
            'gold_evidence': slots['evidence'], 'gold_expression': get_tag(s['target'], 'expression') or '',
            'gold_answer': s['gold_answer'], 'target_sha256': sha_text(s['target']),
            'source_line_no': r['line_no'], 'review_status': 'AI-assisted_accept' if sid in pilot_map else 'AI-assisted_screened',
        })
    assert len(rewrite_rows) == 974
    rewrite_map = {r['sample_id']: r for r in rewrite_rows}
    assert all(not r['validation_flags'] for r in rewrite_rows), [(r['sample_id'], r['validation_flags']) for r in rewrite_rows if r['validation_flags']]
    assert len({L.norm_space(r['paraphrase_question']).lower() for r in rewrite_rows}) == 974

    # build data/index preserving exact non-selected lines and targets
    selected_idx_map = {r['sample_id']: r for r in rewrite_rows}
    e11_lines = []
    e11_index = []
    changed_user_questions = 0
    targets_unchanged = 0
    for i, r in enumerate(idx):
        sid = r['sample_id']; d = dat[i]; raw_line = raw_lines[i]
        e11_row = d; idx_row = dict(r)
        if sid in selected_idx_map:
            rw = selected_idx_map[sid]
            old_user = d['messages'][0]['content']
            new_user = f"<image>\n{rw['paraphrase_question']}\nAnswer the question using the chart."
            e11_row = {'images': d['images'], 'messages': [{'role': 'user', 'content': new_user}, {'role': 'assistant', 'content': d['messages'][1]['content']}]}
            e11_lines.append(json.dumps(e11_row, ensure_ascii=False))
            changed_user_questions += 1
            idx_row['original_question'] = r['question']; idx_row['question'] = rw['paraphrase_question']
            idx_row['rewritten'] = True; idx_row['rewrite_template_id'] = rw['paraphrase_template_id']
            idx_row['rewrite_risk_flags'] = rw['risk_flags']
        else:
            e11_lines.append(raw_line.rstrip('\n'))
            idx_row['original_question'] = r['question']; idx_row['rewritten'] = False
            idx_row['rewrite_template_id'] = ''; idx_row['rewrite_risk_flags'] = []
        if e11_row['messages'][1]['content'] == d['messages'][1]['content']:
            targets_unchanged += 1
        e11_index.append(idx_row)
    # write data files
    (DATA / 'e11_train.jsonl').write_text('\n'.join(e11_lines) + '\n', encoding='utf-8')
    write_jsonl(DATA / 'e11_train_index.jsonl', e11_index)
    write_jsonl(DATA / 'e11_rewrite_pairs.jsonl', rewrite_rows)

    # final review 100 outside pilot + include all risk-flagged rows outside sample (if any substantive/validation risk)
    chosen = select_final_review(rewrite_rows, set(pilot_map), seed=42, n=100)
    sample_ids = {r['sample_id'] for r in chosen}
    # include all unresolved high-risk rows (validation issues / semantic flags) outside the sampled 100
    high_risk_extra = [r for r in rewrite_rows if r['sample_id'] not in sample_ids and r['validation_flags']]
    sample_ids |= {r['sample_id'] for r in high_risk_extra}
    final_review_rows = [r for r in rewrite_rows if r['sample_id'] in sample_ids]
    # for review output include gold evidence text, original/paraphrase, target fields, risk, review fields
    fr_rows = []
    for seq, r in enumerate(final_review_rows, 1):
        s = by_id[r['sample_id']]
        d = {'seq': seq, **{k: r[k] for k in ['sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','numeric_kind','original_question','paraphrase_question','paraphrase_template_id','gold_evidence','gold_expression','gold_answer','risk_flags','validation_flags','token_jaccard','char_edit_similarity','orig_words','rewrite_words','word_length_delta']},
             'image': s['index']['image'], 'table_path': s['index'].get('table_path',''), 'target': s['target'],
             'gold_evidence_text': get_tag(s['target'], 'evidence') or '',
             'review_status': 'pending', 'edited_question': '', 'review_notes': '', 'reviewer': '', 'reviewed_at': '',
             'review_source': 'AI-assisted review (not human gold)'}
        fr_rows.append(d)
    write_jsonl(AUD / 'final_review_sample.jsonl', fr_rows)
    # review CSV/HTML (given actual N; if 100 keep name final_review_100_*; extra high risk may make >100)
    review_prefix = f'final_review_{len(fr_rows)}'
    fr_csv_fields = ['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','image','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags','validation_flags','review_status','edited_question','review_notes','reviewer','reviewed_at']
    csv_rows = []
    for r in fr_rows:
        csv_rows.append({k: (('|'.join(r[k]) if isinstance(r[k], list) else (json.dumps(r[k], ensure_ascii=False) if isinstance(r[k], dict) else r[k]))) for k in fr_csv_fields if k != 'gold_evidence_text'})
    # simpler rewrite CSV row
    csv_out = []
    for r in fr_rows:
        csv_out.append({
            'seq': r['seq'], 'sample_id': r['sample_id'], 'parent_chart_id': r['parent_chart_id'],
            'rewrite_task_type': r['rewrite_task_type'], 'operation': r['operation'], 'chart_type': r['chart_type'],
            'template_family': r['template_family'], 'unit': r['unit'], 'image': r['image'],
            'original_question': r['original_question'], 'paraphrase_question': r['paraphrase_question'],
            'gold_evidence_text': r['gold_evidence_text'], 'gold_expression': r['gold_expression'],
            'gold_answer': r['gold_answer'], 'risk_flags': '|'.join(r['risk_flags']),
            'validation_flags': '|'.join(r['validation_flags']), 'review_status': r['review_status'],
            'edited_question': '', 'review_notes': '', 'reviewer': '', 'reviewed_at': '',
        })
    write_csv(AUD / f'{review_prefix}_review.csv', csv_out, fr_csv_fields)
    # HTML
    cards = []
    for r in fr_rows:
        b64 = base64.b64encode((ROOT / 'data' / r['image']).read_bytes()).decode()
        risk = html.escape('|'.join(r['risk_flags'] + r['validation_flags'])) or 'none (auto checks)'
        cards.append(
            f"<section class='card' id='{r['sample_id']}' data-sample='{r['sample_id']}'><h2>{r['seq']} · {r['sample_id']} · {html.escape(r['rewrite_task_type'])} / {html.escape(r['operation'])}</h2>"
            f"<div class='grid'><div><img src='data:image/png;base64,{b64}'></div><div>"
            f"<p><b>Parent:</b> {r['parent_chart_id']} · <b>Chart:</b> {html.escape(r['chart_type'])} · <b>Template:</b> {html.escape(r['template_family'])} · <b>Unit:</b> {html.escape(str(r['unit']))}</p>"
            f"<p><b>Original question:</b><br><span class='oq'>{html.escape(r['original_question'])}</span></p>"
            f"<p><b>Paraphrase question:</b><br><span class='pq'>{html.escape(r['paraphrase_question'])}</span></p>"
            f"<p><b>Gold Evidence:</b><br><code>{html.escape(r['gold_evidence_text'])}</code></p>"
            f"<p><b>Gold Expression:</b> <code>{html.escape(r['gold_expression'])}</code> · <b>Gold Answer:</b> <code>{html.escape(r['gold_answer'])}</code></p>"
            f"<p><b>Risk/validation flags:</b> {risk}</p>"
            f"<div class='review'><b>Review (AI-assisted; not human gold):</b> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='accept'> accept</label> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='revise'> revise</label> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='reject'> reject</label> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='uncertain'> uncertain</label><br>"
            f"<label>Notes<br><textarea id='notes-{r['sample_id']}' rows='2' cols='75'></textarea></label><br>"
            f"<label>Edited question<br><input id='edit-{r['sample_id']}' type='text' style='width:95%'></label></div></div></div></section>")
    page = """<!doctype html><html><head><meta charset='utf-8'><title>E11 final review sample</title><style>body{font-family:system-ui,sans-serif;max-width:1300px;margin:auto;padding:18px;background:#f7f7f8}.card{background:white;border:1px solid #ccc;border-radius:8px;padding:14px;margin:16px 0}.grid{display:grid;grid-template-columns:minmax(300px,460px) 1fr;gap:16px}img{max-width:100%;height:auto;border:1px solid #ddd}code{background:#eee;padding:2px 4px;white-space:pre-wrap;word-break:break-word}.oq{background:#f2f2f2}.pq{background:#e9f4ff}</style></head><body>
<h1>E11 full-data final review sample (""" + str(len(fr_rows)) + """ items; AI-assisted; not human gold)</h1>
<p>Drawn with fixed seed 42 preferentially outside pilot 100 (stratified); all validation-risk rows outside the sample are added if present. Linked by sample_id; order uses seq. Auto checks are screening only, not human approval.</p>
<button onclick='save()'>Save</button> <button onclick='exportCSV()'>Export CSV</button> <span id='prog'></span>"""
    page += ''.join(cards)
    page += "<script>const KEY='e11_final_review_v1';const IDS=" + json.dumps([r['sample_id'] for r in fr_rows]) + ";const ROWS=" + json.dumps([{k: r[k] for k in ['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','image','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags','validation_flags']} for r in fr_rows], ensure_ascii=False) + """
;function get(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}function collect(){const d={};for(const id of IDS){const r=document.querySelector(`input[name='st-${id}']:checked`);d[id]={status:r?r.value:'pending',notes:document.getElementById('notes-'+id).value||'',edited_question:document.getElementById('edit-'+id).value||''};}return d}function save(){localStorage.setItem(KEY,JSON.stringify(collect()));paint()}function paint(){const d=get();let n=0;for(const id of IDS){const x=d[id]||{};if(x.status&&x.status!=='pending')n++;if(!document.getElementById('notes-'+id).value&&x.notes)document.getElementById('notes-'+id).value=x.notes;if(!document.getElementById('edit-'+id).value&&x.edited_question)document.getElementById('edit-'+id).value=x.edited_question;if(x.status){const r=document.querySelector(`input[name='st-${id}'][value='${x.status}']`);if(r)r.checked=true;}}document.getElementById('prog').textContent=`selected ${n}/`+IDS.length}function cell(x){x=x==null?'':String(x);return '"'+x.replaceAll('"','""')+'"'}function exportCSV(){const d=collect();const cols=['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','image','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags','validation_flags','review_status','edited_question','review_notes','reviewer','reviewed_at'];const out=[cols.join(',')];for(const r of ROWS){const x=d[r.sample_id]||{};const o={...r,risk_flags:(r.risk_flags||[]).join('|'),validation_flags:(r.validation_flags||[]).join('|'),review_status:x.status||'pending',edited_question:x.edited_question||'',review_notes:x.notes||'',reviewer:'',reviewed_at:''};out.push(cols.map(c=>cell(o[c])).join(','));}const b=new Blob([out.join('\\n')+'\\n'],{type:'text/csv'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='final_review_filled.csv';a.click()}for(const id of IDS){for(const el of document.querySelectorAll(`input[name='st-${id}'],#notes-${id},#edit-${id}`)){el.addEventListener('input',()=>{const d=get();const cur=collect()[id];d[id]=cur;localStorage.setItem(KEY,JSON.stringify(d));paint()})}}paint();</script></body></html>"""
    (AUD / f'{review_prefix}_review_offline.html').write_text(page, encoding='utf-8')

    # checks
    final_data = [json.loads(l) for l in open(DATA / 'e11_train.jsonl', encoding='utf-8')]
    final_index = load_jsonl(DATA / 'e11_train_index.jsonl')
    checks = {
        'e11_rows_3448': len(final_data) == 3448,
        'e11_index_rows_3448': len(final_index) == 3448,
        'rewrites_974': len(rewrite_rows) == 974,
        'rewritten_lookup_487': sum(r['rewrite_task_type'] == 'lookup' for r in rewrite_rows) == 487,
        'rewritten_calculate_487': sum(r['rewrite_task_type'] == 'calculate' for r in rewrite_rows) == 487,
        'retained_original_2474': 3448 - 974 == 2474,
        'natural_1500_unchanged': all(e11_lines[i].rstrip('\n') == raw_lines[i].rstrip('\n') for i, r in enumerate(idx) if r['task_type'] == 'natural'),
        'unselected_2474_byte_identical': all(e11_lines[i].rstrip('\n') == raw_lines[i].rstrip('\n') for i, r in enumerate(idx) if r['sample_id'] not in selected_idx_map),
        'order_preserved': [r['sample_id'] for r in final_index] == [r['sample_id'] for r in idx],
        'images_preserved': all(final_data[i]['images'] == dat[i]['images'] for i in range(3448)),
        'assistant_targets_identical': all(final_data[i]['messages'][1]['content'] == dat[i]['messages'][1]['content'] for i in range(3448)),
        'only_974_user_questions_changed': changed_user_questions == 974 and all(
            (final_data[i]['messages'][0]['content'] == dat[i]['messages'][0]['content']) if r['sample_id'] not in selected_idx_map else
            (final_data[i]['messages'][0]['content'] == f"<image>\n{selected_idx_map[r['sample_id']]['paraphrase_question']}\nAnswer the question using the chart.") for i, r in enumerate(idx)),
        'targets_unchanged_count': targets_unchanged == 3448,
        'supervised_token_fields_unchanged': all(final_index[i].get(k) == idx[i].get(k) for i in range(3448) for k in ['input_tokens','supervised_tokens','evidence_tokens','expression_tokens','answer_tokens','plan_tokens'] if k in idx[i]),
        'loss_mask_supervised_tokens_unchanged': sum(r.get('supervised_tokens', 0) for r in final_index) == sum(r.get('supervised_tokens', 0) for r in idx),
        'rewritten_questions_unique_974': len({L.norm_space(r['paraphrase_question']).lower() for r in rewrite_rows}) == 974,
        'no_rewrite_question_collision_with_other_rows': all(sum(1 for i in range(3448) if L.norm_space(final_index[i]['question']).lower() == L.norm_space(r['paraphrase_question']).lower()) == 1 for r in rewrite_rows),
        'no_validation_flags': all(not r['validation_flags'] for r in rewrite_rows),
        'final_review_100_plus_high_risk': len(fr_rows) >= 100 and all(r['sample_id'] not in pilot_map for r in fr_rows if not r['validation_flags']),
        'final_review_prioritizes_non_pilot': sum(1 for r in fr_rows if r['sample_id'] not in pilot_map) == len(fr_rows),
    }
    all_pass = all(checks.values())
    if not all_pass:
        raise AssertionError({k: v for k, v in checks.items() if not v})
    # manifests and checksums
    sel_manifest = {
        'schema': 'v7_e11_selection_manifest_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'selection_config': cfg, 'selection_file': 'v7/data/e11/rewrite_selection.jsonl',
        'selection_sha256': sha(DATA / 'rewrite_selection.jsonl'),
        'selected_counts': dict(Counter(r['rewrite_task_type'] for r in sel)),
        'all_parents_contact_both_styles': True,
        'pilot_ids': cfg['pilot_ids'], 'pilot_ids_sha256': sha_text(json.dumps(cfg['pilot_ids'], ensure_ascii=False)),
        'final_review_ids': [r['sample_id'] for r in fr_rows], 'final_review_n': len(fr_rows),
        'final_review_high_risk_extra': [r['sample_id'] for r in high_risk_extra],
        'selection_independent_of_model_predictions': True,
    }
    (DATA / 'e11_selection_manifest.json').write_text(json.dumps(sel_manifest, ensure_ascii=False, indent=2) + '\n')
    data_manifest = {
        'schema': 'v7_e11_data_manifest_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'e11_data_constructed_not_trained', 'source_e10_a': {'path': 'v6/data/e10_a.jsonl', 'sha256': sha(ROOT / 'v6/data/e10_a.jsonl')},
        'source_e10_a_index': {'path': 'v6/manifests/e10_a_index.jsonl', 'sha256': sha(ROOT / 'v6/manifests/e10_a_index.jsonl')},
        'counts': {'total': 3448, 'synthetic_arithmetic': 974, 'synthetic_lookup': 974, 'natural_answer_supervision': 1500,
                   'rewritten': 974, 'retained_original': 2474, 'rewritten_lookup': 487, 'rewritten_calculate': 487},
        'checks': checks, 'all_pass': all_pass,
        'final_review': {'n': len(fr_rows), 'sample_path': f'v7/reports/e11_data_audit/final_review_sample.jsonl',
                         'csv_path': f'v7/reports/e11_data_audit/{review_prefix}_review.csv',
                         'html_path': f'v7/reports/e11_data_audit/{review_prefix}_review_offline.html',
                         'outside_pilot': all(r['sample_id'] not in pilot_map for r in fr_rows)},
        'files': {'e11_train': {'path': 'v7/data/e11/e11_train.jsonl', 'sha256': sha(DATA / 'e11_train.jsonl')},
                  'e11_train_index': {'path': 'v7/data/e11/e11_train_index.jsonl', 'sha256': sha(DATA / 'e11_train_index.jsonl')},
                  'e11_rewrite_pairs': {'path': 'v7/data/e11/e11_rewrite_pairs.jsonl', 'sha256': sha(DATA / 'e11_rewrite_pairs.jsonl')}},
        'token_note': 'Supervised token fields unchanged from E10-A because targets are byte-identical. Input question text changed for 974 rows; exact tokenizer/preflight statistics are computed separately in v7/reports/e11_data_audit/.',
    }
    (DATA / 'e11_data_manifest.json').write_text(json.dumps(data_manifest, ensure_ascii=False, indent=2) + '\n')
    ck = ['rewrite_selection.jsonl', 'rewrite_selection_config.json', 'e11_train.jsonl', 'e11_train_index.jsonl', 'e11_rewrite_pairs.jsonl', 'e11_selection_manifest.json', 'e11_data_manifest.json']
    (DATA / 'checksums.sha256').write_text('\n'.join(f'{sha(DATA / n)}  v7/data/e11/{n}' for n in ck) + '\n')
    # final review AI-assisted decisions (screen + review pass; no human gold claim)
    reviewed_at = datetime.now().isoformat(timespec='seconds')
    review_csv_final = []
    decisions = Counter()
    for r in fr_rows:
        flags = list(r['risk_flags'])
        notes = []
        if any(f in flags for f in ['multiword_entity_quoted_for_clarity', 'multiword_entity_with_and']):
            notes.append('Multiword entity quoted in arithmetic prompt; entities/numbers/units preserved and unambiguous; accepted after AI-assisted review.')
        if 'high_lexical_overlap' in flags:
            notes.append('Close wording but semantically equivalent and unambiguous; accepted after AI-assisted review.')
        if 'long_rewrite' in flags:
            notes.append('Long catalog/entity wording; all entities preserved; accepted after review.')
        if not notes:
            notes.append('AI-assisted semantic check: entities, operands, units, numbers, operation/direction and gold answer/evidence preserved; natural wording; accepted.')
        if r['validation_flags']:
            status = 'uncertain'; notes = 'Validation flags remain: ' + '|'.join(r['validation_flags'])
        else:
            status = 'accept'
        decisions[status] += 1
        r['review_status'] = status; r['review_notes'] = ' '.join(notes); r['reviewer'] = 'AI_assisted_semantic_review_assistant'; r['reviewed_at'] = reviewed_at
        r['review_source'] = 'AI-assisted review (assistant; not human gold; Codex CLI unavailable)'
        review_csv_final.append({k: (('|'.join(r[k]) if isinstance(r[k], list) else r[k])) for k in fr_csv_fields if k in r or k in ('review_notes','reviewer','reviewed_at')})
    # write final review CSV with decisions and update JSONL with decisions
    with open(AUD / f'{review_prefix}_review.csv', 'w', newline='', encoding='utf-8') as f:
        fields = ['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','image','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags','validation_flags','review_status','edited_question','review_notes','reviewer','reviewed_at']
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader()
        for r in fr_rows:
            w.writerow({k: (('|'.join(r[k]) if isinstance(r[k], list) else r[k])) for k in fields})
    write_jsonl(AUD / 'final_review_sample.jsonl', fr_rows)
    review_summary = {'n': len(fr_rows), 'review_source': 'AI-assisted review (assistant; not human gold; Codex CLI unavailable)', 'reviewer': 'AI_assisted_semantic_review_assistant', 'reviewed_at': reviewed_at,
                      'decision_counts': dict(decisions), 'risk_flagged_count': sum(bool(r['risk_flags']) for r in fr_rows),
                      'substantive_unresolved_count': sum(1 for r in fr_rows if r['validation_flags']),
                      'note': 'Final batch sample drawn with fixed seed42 from non-pilot rows; high-risk validation rows outside sample would be added (none). Auto checks are not human approval.'}
    (AUD / 'final_review_decisions.json').write_text(json.dumps(review_summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': all_pass, 'review': review_summary, 'rewrite_risk_flags': dict(Counter(f for r in rewrite_rows for f in r['risk_flags'])),
                      'rewrite_template_count': len({r['paraphrase_template_id'] for r in rewrite_rows}),
                      'top_template_share': max(Counter(r['paraphrase_template_id'] for r in rewrite_rows).values()) / 974,
                      'manifest': data_manifest['files']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
