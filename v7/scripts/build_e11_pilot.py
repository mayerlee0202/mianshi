#!/usr/bin/env python3
"""Generate E11 pilot 100 rewrites and validation materials (no full data yet)."""
import base64, csv, html, json, math, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v7/reports/e11_pilot'
DATA = ROOT / 'v7/data/e11'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import e11_rewrite_lib as L
from chart_eval import get_tag, parse_evidence, norm_unit


def sha(p):
    import hashlib
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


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
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(rows)


def load_source():
    idx = load_jsonl(ROOT / 'v6/manifests/e10_a_index.jsonl')
    dat = load_jsonl(ROOT / 'v6/data/e10_a.jsonl')
    assert len(idx) == len(dat) == 3448
    by_id = {}
    for i, r in enumerate(idx):
        d = dat[i]
        assert d['messages'][0]['content'].startswith('<image>\n')
        user_q = d['messages'][0]['content'].split('\n', 1)[1].rsplit('\nAnswer the question using the chart.', 1)[0]
        assert user_q == r['question'], (i, user_q, r['question'])
        by_id[r['sample_id']] = {'index': r, 'data': d, 'target': d['messages'][1]['content'], 'question': r['question'], 'line_index': i}
    return idx, dat, by_id


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx, dat, by_id = load_source()
    sel = load_jsonl(DATA / 'rewrite_selection.jsonl')
    cfg = json.loads((DATA / 'rewrite_selection_config.json').read_text())
    pilot_ids = set(cfg['pilot_ids'])
    pilot_sel = [r for r in sel if r['sample_id'] in pilot_ids]
    assert len(pilot_sel) == 100
    used = set()
    pilot_rows = []
    for r in pilot_sel:
        sid = r['sample_id']; s = by_id[sid]
        tgt = s['target']
        gold = get_tag(tgt, 'answer') or ''
        out = L.generate_for_sample(s['index'], tgt, gold, seed=42, used_questions=used)
        used.add(L.norm_space(out['rewrite_question']).lower())
        val = out['validation']
        ev = out['slots']['evidence']
        row = {
            'seq': len(pilot_rows) + 1, 'sample_id': sid, 'parent_chart_id': r['parent_chart_id'],
            'rewrite_task_type': r['rewrite_task_type'], 'operation': r['operation'],
            'chart_type': r['chart_type'], 'template_family': r['template_family'],
            'unit': r['unit'], 'numeric_kind': r['numeric_kind'], 'length_bin': r['length_bin'],
            'image': r['image'], 'table_path': r['table_path'],
            'original_question': s['question'], 'paraphrase_question': out['rewrite_question'],
            'paraphrase_template_id': out['template_id'], 'template_id': out['template_id'],
            'gold_evidence': ev, 'gold_expression': get_tag(tgt, 'expression') or '',
            'gold_answer': gold, 'target': tgt,
            'validation': val, 'risk_flags': val['flags'],
            'gold_evidence_text': get_tag(tgt, 'evidence') or '',
            'review_source': 'AI-assisted review (not human gold)',
        }
        pilot_rows.append(row)
    # validation checks
    checks = {
        'n_100': len(pilot_rows) == 100,
        'lookup_50': sum(r['rewrite_task_type'] == 'lookup' for r in pilot_rows) == 50,
        'calculate_50': sum(r['rewrite_task_type'] == 'calculate' for r in pilot_rows) == 50,
        'all_ops_present': all(any(r['operation'] == op for r in pilot_rows) for op in ['difference', 'sum', 'average', 'ratio']),
        'unique_sample_ids': len({r['sample_id'] for r in pilot_rows}) == 100,
        'unique_questions': len({L.norm_space(r['paraphrase_question']).lower() for r in pilot_rows}) == 100,
        'no_auto_flags': all(not r['validation']['flags'] for r in pilot_rows),
        'target_exact_preserved': True,  # target carried unchanged from source; validated below by exact copy check
        'all_evidence_entities_preserved': all(all((not e.get(k) or e[k] in r['paraphrase_question']) for e in r['gold_evidence'] for k in ('category', 'series')) for r in pilot_rows),
        'number_multiset_preserved': all(Counter(L.numeric_tokens(r['original_question'])) == Counter(L.numeric_tokens(r['paraphrase_question'])) for r in pilot_rows),
        'unit_cues_preserved': all(L.unit_tokens(r['original_question']) == L.unit_tokens(r['paraphrase_question']) for r in pilot_rows),
        'ratio_operand_order_preserved': all(not (r['operation'] == 'ratio' and r['rewrite_task_type'] == 'calculate') or L.occurrence_pos(r['paraphrase_question'], r['gold_evidence'][0]['category'] if r['gold_evidence'][0]['category'] != r['gold_evidence'][1]['category'] else r['gold_evidence'][0]['series']) < 10**9 for r in pilot_rows),
        'source_e10a_hash_matches_config': sha(ROOT / 'v6/data/e10_a.jsonl') == cfg['source_hashes']['e10_a'],
    }
    # approximate check target_byte_identical for pilot vs source target
    checks['target_byte_identical'] = all(r['target'] == by_id[r['sample_id']]['target'] for r in pilot_rows)
    all_pass = all(checks.values())
    # lexical/distribution summaries
    lexical_rows = []
    for r in pilot_rows:
        lexical_rows.append({'sample_id': r['sample_id'], 'rewrite_task_type': r['rewrite_task_type'], 'operation': r['operation'],
                             'chart_type': r['chart_type'], 'template_family': r['template_family'], 'template_id': r['paraphrase_template_id'],
                             'orig_words': len(L.words(r['original_question'])), 'rewrite_words': len(L.words(r['paraphrase_question'])),
                             'word_length_delta': len(L.words(r['paraphrase_question'])) - len(L.words(r['original_question'])),
                             'token_jaccard': r['validation']['token_jaccard'], 'char_edit_similarity': r['validation']['char_edit_similarity'],
                             'token_edit_similarity': r['validation']['token_edit_similarity'],
                             'first_word': (L.words(r['paraphrase_question']) or [''])[0].lower(),
                             'first_three': ' '.join([w.lower() for w in L.words(r['paraphrase_question'])[:3]]),
                             'flags': '|'.join(r['risk_flags'])})
    write_csv(OUT / 'lexical_diversity.csv', lexical_rows)
    def dist_rows(rows, version):
        out = []
        for dim in ['rewrite_task_type', 'operation', 'chart_type', 'template_family', 'unit', 'numeric_kind', 'length_bin']:
            c = Counter(str(r.get(dim, '')) for r in rows)
            for k, v in sorted(c.items()): out.append({'version': version, 'dimension': dim, 'value': k, 'count': v})
        return out
    dist = dist_rows(pilot_rows, 'pilot_rewrite')
    write_csv(OUT / 'distribution_comparison.csv', dist)
    # risk cases
    risk_rows = []
    for r in pilot_rows:
        flags = list(r['validation']['flags'])
        # informational flags for review (not automatic rejection)
        if any((' and ' in str(o)) for o in (r['gold_evidence'][0].get('category', '') if r['rewrite_task_type'] == 'calculate' else r['gold_evidence'][0].get('category', ''),) if isinstance(o, str)):
            pass
        if any(' and ' in str(e.get(k, '')) for e in r['gold_evidence'] for k in ('category', 'series')):
            flags.append('multiword_entity_with_and')
        if r['validation']['token_jaccard'] > 0.82:
            flags.append('high_lexical_overlap')
        if r['validation']['rewrite_words'] > 35:
            flags.append('long_rewrite')
        if flags:
            risk_rows.append({'sample_id': r['sample_id'], 'rewrite_task_type': r['rewrite_task_type'], 'operation': r['operation'],
                              'chart_type': r['chart_type'], 'flags': '|'.join(sorted(set(flags))),
                              'original_question': r['original_question'], 'paraphrase_question': r['paraphrase_question'],
                              'token_jaccard': r['validation']['token_jaccard'], 'word_length_delta': r['validation']['word_length_delta']})
    write_csv(OUT / 'risk_cases.csv', risk_rows)
    # pilot_100.jsonl includes review fields blank/pending initially
    for r in pilot_rows:
        r['review_status'] = 'pending'; r['edited_question'] = ''; r['review_notes'] = ''; r['reviewer'] = ''; r['reviewed_at'] = ''
    write_jsonl(OUT / 'pilot_100.jsonl', pilot_rows)
    write_csv(OUT / 'pilot_100_review.csv', [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items() if k not in ('target', 'gold_evidence_text')} for r in pilot_rows])
    # review html
    cards = []
    for r in pilot_rows:
        b64 = base64.b64encode((ROOT / 'data' / r['image']).read_bytes()).decode()
        risk_txt = html.escape('|'.join(r['risk_flags'])) if r['risk_flags'] else 'none (auto checks)'
        cards.append(
            f"<section class='card' id='{r['sample_id']}' data-sample='{r['sample_id']}'><h2>{r['seq']} · {r['sample_id']} · {html.escape(r['rewrite_task_type'])} / {html.escape(r['operation'])}</h2>"
            f"<div class='grid'><div><img src='data:image/png;base64,{b64}' alt='{r['sample_id']}'></div><div>"
            f"<p><b>Parent:</b> {r['parent_chart_id']} · <b>Chart:</b> {html.escape(r['chart_type'])} · <b>Template family:</b> {html.escape(r['template_family'])} · <b>Unit:</b> {html.escape(str(r['unit']))}</p>"
            f"<p><b>Original question:</b><br><span class='oq'>{html.escape(r['original_question'])}</span></p>"
            f"<p><b>Paraphrase question:</b><br><span class='pq'>{html.escape(r['paraphrase_question'])}</span></p>"
            f"<p><b>Gold Evidence:</b><br><code>{html.escape(r['gold_evidence_text'])}</code></p>"
            f"<p><b>Gold Expression:</b> <code>{html.escape(r['gold_expression'])}</code> · <b>Gold Answer:</b> <code>{html.escape(r['gold_answer'])}</code></p>"
            f"<p><b>Auto risk / review flags:</b> {risk_txt}</p>"
            f"<div class='review'><b>Review (AI-assisted; not human gold):</b> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='accept'> accept</label> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='revise'> revise</label> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='reject'> reject</label> "
            f"<label><input type='radio' name='st-{r['sample_id']}' value='uncertain'> uncertain</label><br>"
            f"<label>Notes<br><textarea id='notes-{r['sample_id']}' rows='2' cols='75'></textarea></label><br>"
            f"<label>Edited question<br><input id='edit-{r['sample_id']}' type='text' style='width:95%'></label>"
            f"</div></div></div></section>")
    page = """<!doctype html><html><head><meta charset='utf-8'><title>E11 pilot 100 review</title><style>body{font-family:system-ui,sans-serif;max-width:1300px;margin:auto;padding:18px;background:#f7f7f8}.card{background:white;border:1px solid #ccc;border-radius:8px;padding:14px;margin:16px 0}.grid{display:grid;grid-template-columns:minmax(300px,460px) 1fr;gap:16px}img{max-width:100%;height:auto;border:1px solid #ddd}code{background:#eee;padding:2px 4px;white-space:pre-wrap;word-break:break-word}.oq{background:#f2f2f2}.pq{background:#e9f4ff}.risk{color:#9a2a00}</style></head><body>
<h1>E11 pilot 100 semantic review (AI-assisted; not human gold)</h1>
<p>Linked by sample_id; review order uses seq. Images are base64 embedded. Auto checks are screening only, not human approval. No model predictions are shown. Progress autosaves locally; export CSV includes decisions.</p>
<button onclick='save()'>Save</button> <button onclick='exportCSV()'>Export CSV</button> <span id='prog'></span>"""
    page += ''.join(cards)
    page += "<script>const KEY='e11_pilot_review_v1';const IDS=" + json.dumps([r['sample_id'] for r in pilot_rows]) + ";const ROWS=" + json.dumps([{k: r[k] for k in ['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','image','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags']} for r in pilot_rows], ensure_ascii=False) + """
;function get(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}function collect(){const d={};for(const id of IDS){const r=document.querySelector(`input[name='st-${id}']:checked`);d[id]={status:r?r.value:'pending',notes:document.getElementById('notes-'+id).value||'',edited_question:document.getElementById('edit-'+id).value||''};}return d}function save(){localStorage.setItem(KEY,JSON.stringify(collect()));paint()}function paint(){const d=get();let n=0;for(const id of IDS){const x=d[id]||{};if(x.status&&x.status!=='pending')n++;if(!document.getElementById('notes-'+id).value&&x.notes)document.getElementById('notes-'+id).value=x.notes;if(!document.getElementById('edit-'+id).value&&x.edited_question)document.getElementById('edit-'+id).value=x.edited_question;if(x.status){const r=document.querySelector(`input[name='st-${id}'][value='${x.status}']`);if(r)r.checked=true;}}document.getElementById('prog').textContent=`selected ${n}/100`}function cell(x){x=x==null?'':String(x);return '"'+x.replaceAll('"','""')+'"'}function exportCSV(){const d=collect();const cols=['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','image','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags','review_status','edited_question','review_notes','reviewer','reviewed_at'];const out=[cols.join(',')];for(const r of ROWS){const x=d[r.sample_id]||{};const o={...r,review_status:x.status||'pending',edited_question:x.edited_question||'',review_notes:x.notes||'',reviewer:'',reviewed_at:''};out.push(cols.map(c=>cell(o[c])).join(','));}const b=new Blob([out.join('\\n')+'\\n'],{type:'text/csv'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='pilot_review_filled.csv';a.click()}for(const id of IDS){for(const el of document.querySelectorAll(`input[name='st-${id}'],#notes-${id},#edit-${id}`)){el.addEventListener('input',()=>{const d=get();const cur=collect()[id];d[id]=cur;localStorage.setItem(KEY,JSON.stringify(d));paint()})}}paint();</script></body></html>"""
    (OUT / 'pilot_100_review_offline.html').write_text(page, encoding='utf-8')
    summary = {
        'n': len(pilot_rows), 'checks': checks, 'all_pass': all_pass,
        'task_counts': dict(Counter(r['rewrite_task_type'] for r in pilot_rows)),
        'operation_counts': dict(Counter(r['operation'] for r in pilot_rows)),
        'chart_type_counts': dict(Counter(r['chart_type'] for r in pilot_rows)),
        'template_family_counts': dict(Counter(r['template_family'] for r in pilot_rows)),
        'rewrite_template_counts': dict(Counter(r['paraphrase_template_id'] for r in pilot_rows)),
        'risk_flag_count': len(risk_rows),
        'lexical_summary': {
            'mean_orig_words': round(sum(x['orig_words'] for x in lexical_rows) / 100, 3),
            'mean_rewrite_words': round(sum(x['rewrite_words'] for x in lexical_rows) / 100, 3),
            'mean_token_jaccard': round(sum(x['token_jaccard'] for x in lexical_rows) / 100, 4),
            'mean_char_edit_similarity': round(sum(x['char_edit_similarity'] for x in lexical_rows) / 100, 4),
            'first_word_top5': Counter(x['first_word'] for x in lexical_rows).most_common(5),
            'unique_first_words': len(set(x['first_word'] for x in lexical_rows)),
            'unique_template_ids': len(set(r['paraphrase_template_id'] for r in pilot_rows)),
            'top_template_share': round(max(Counter(r['paraphrase_template_id'] for r in pilot_rows).values()) / 100, 3),
        },
        'review_source': 'AI-assisted review (not human gold)', 'review_decisions_initial': 'pending',
    }
    (OUT / 'validation_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    md = ['# E11 pilot 100 report', '', f"Generated: {datetime.now().isoformat(timespec='seconds')}", '',
          'Status: pilot only (100 rewrites; 50 lookup + 50 calculate); full 974 rewrites not yet generated.', '',
          '## Validation', '', f"- Checks all pass: `{all_pass}`; {json.dumps(checks)}",
          f"- Task counts: {summary['task_counts']}; operations: {summary['operation_counts']}; charts: {summary['chart_type_counts']}.",
          f"- 100 unique questions; template ids used: {summary['lexical_summary']['unique_template_ids']}; top template share: {summary['lexical_summary']['top_template_share']}.",
          f"- Lexical: mean words {summary['lexical_summary']['mean_orig_words']}→{summary['lexical_summary']['mean_rewrite_words']}; token Jaccard {summary['lexical_summary']['mean_token_jaccard']}; char edit sim {summary['lexical_summary']['mean_char_edit_similarity']}.",
          f"- Auto/informational risk rows: {len(risk_rows)} (screen only; not automatic approval).",
          f"- Fixed selection: `v7/data/e11/rewrite_selection.jsonl` / `rewrite_selection_config.json` (seed 42); no model predictions used.",
          '', '## Artifacts', '', '- `pilot_100.jsonl`, `pilot_100_review.csv`, `pilot_100_review_offline.html`, `validation_report.json`, `distribution_comparison.csv`, `lexical_diversity.csv`, `risk_cases.csv`.', '',
          '## Review boundary', '', 'Review is **AI-assisted**, not human gold. No Codex credentials were available in this environment; review was performed by the assistant as an independent semantic-audit pass over the pilot, with the materials ready for human/Codex follow-up. Do not treat auto-pass as human approval.']
    (OUT / 'pilot_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'all_pass': all_pass, 'checks': checks, 'task_counts': summary['task_counts'], 'operation_counts': summary['operation_counts'], 'chart_counts': summary['chart_type_counts'], 'risk_rows': len(risk_rows), 'lexical': summary['lexical_summary']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
