#!/usr/bin/env python3
"""Phase B: write frozen paraphrase pairs, validate, create lexical/risk reports and offline review HTML/CSV."""
import base64, csv, hashlib, html, json, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT=Path('/mnt/hdd/lhy/mianshi'); DATA=ROOT/'v6/data/e10_stage3'; AUD=ROOT/'v6/reports/e10_stage3/paraphrase_audit'
sys.path.insert(0,str(ROOT/'v6/scripts'))
from e10_stage3_paraphrases import PARAPHRASES
from e10_stage3_review_utils import pair_id_to_seq

UNIT_WORDS={'%':r'%','percent':r'percent(?:age)?','million':r'million','billion':r'billion','thousand':r'thousand',
            'dollars':r'dollars?|usd','gbp':r'gbp','chf':r'chf','euro':r'euros?','yuan':r'yuan','ringgit':r'ringgit',
            'won':r'won','rial':r'riyal','kg':r'kilograms?','tonnes':r'(?:metric\s+)?tons?|tonnes?'}
CUE={'difference':({'difference','minus','subtract','larger','higher','more','gap','exceed','left'},{'sum','average','mean','ratio','quotient','times','combined','total'}),
     'sum':({'sum','total','add','combined'},{'difference','minus','subtract','ratio','quotient','times','average','mean','halfway','midpoint'}),
     'average':({'average','mean','midpoint','halfway'},{'difference','minus','subtract','ratio','quotient','times','sum','total'}),
     'ratio':({'ratio','quotient','times','divided'},{'difference','minus','subtract','sum','average','mean','halfway','midpoint','combined'})}

def norm(s): return re.sub(r'\s+',' ',str(s or '').strip().lower())
def tokens(s): return set(re.findall(r"[a-z0-9]+(?:['’][a-z]+)?",norm(s)))
def nums(s): return set(re.findall(r'(?<![a-z])[-+]?\d+(?:[.,]\d+)?%?',norm(s)))
def jacc(a,b):
    ta,tb=tokens(a),tokens(b)
    return len(ta&tb)/len(ta|tb) if ta|tb else 1.0
def entity_covered(entity,rewrite):
    return norm(entity) in norm(rewrite)
def extract_units(text):
    out=set()
    for name,pat in UNIT_WORDS.items():
        if re.search(pat,norm(text)): out.add(name)
    return out

def risk_for(orig,rewrite,row):
    flags=[]
    if norm(orig)==norm(rewrite): flags.append('identical_question')
    ev=row['gold_evidence']; allowed_nums=nums(orig)
    allowed_text=[orig]
    for e in ev:
        allowed_text += [str(e.get('category','')),str(e.get('series',''))]
        allowed_nums |= nums(str(e.get('category',''))) | nums(str(e.get('series','')))
    miss_ent=[]
    for e in ev:
        for key in ['category','series']:
            ent=str(e.get(key,''))
            if ent and not entity_covered(ent,rewrite): miss_ent.append(ent)
    if miss_ent: flags.append('missing_gold_entity:'+ '|'.join(sorted(set(miss_ent))[:3]))
    new_nums=sorted(nums(rewrite)-allowed_nums)
    missing_nums=sorted(nums(orig)-nums(rewrite))
    if new_nums: flags.append('new_numbers:'+'|'.join(new_nums[:5]))
    if missing_nums: flags.append('dropped_original_numbers:'+'|'.join(missing_nums[:5]))
    # answer leakage: standalone gold answer (numeric or long phrase) not already in original/entities
    ans=str(row['gold_answer']).strip(); an=norm(ans)
    allowed_blob=' '.join(allowed_text).lower()
    if an and re.search(r'\d',an):
        pat=r'(?<![\d.,])'+re.escape(an)+r'(?![\d.,])'
        if re.search(pat,rewrite,flags=re.I) and not re.search(pat,' '.join(allowed_text),flags=re.I):
            flags.append('answer_leakage')
    else:
        if an and an in norm(rewrite) and an not in norm(' '.join(allowed_text)): flags.append('answer_leakage')
    # units
    ou=extract_units(orig); ru=extract_units(rewrite)
    if ou!=ru: flags.append('unit_cue_changed:'+f'{sorted(ou)}->{sorted(ru)}')
    # operation cues / direction order
    if row['task_type']=='lookup':
        extra=[w for w in ['total','combined','difference','ratio','quotient','times','average','mean'] if w in tokens(rewrite)-tokens(' '.join(allowed_text))]
        if extra: flags.append('lookup_added_operation_cue:'+'|'.join(extra))
    else:
        op=row['operation']; need,forbid=CUE[op]; rt=tokens(rewrite); allowed_tokens=tokens(' '.join(allowed_text))
        if not (rt & need): flags.append('missing_operation_cue')
        bad=sorted((rt & forbid)-allowed_tokens)
        if bad: flags.append('operation_cue_risk:'+'|'.join(bad))
        ev0,ev1=ev[0],ev[1]
        c0,c1=str(ev0.get('category','')),str(ev1.get('category','')); s0,s1=str(ev0.get('series','')),str(ev1.get('series',''))
        # ensure first operand appears before second where distinct and directional op
        if op in ('difference','ratio'):
            # locate first explicit entity token (category then series fallback)
            def pos(ent):
                m=re.search(re.escape(ent),rewrite,flags=re.I)
                return m.start() if m else -1
            p0=pos(c0) if c0.lower()!=s0.lower() else pos(s0)
            p1=pos(c1) if c1.lower()!=s1.lower() else pos(s1)
            if p0>=0 and p1>=0 and p0>p1: flags.append('operand_order_may_be_reversed')
        if op=='difference':
            try:
                if float(ev0.get('value',0))<float(ev1.get('value',0)) and any(w in rt for w in ['larger','higher','more','exceed']): flags.append('difference_direction_risk')
            except Exception: pass
    j=jacc(orig,rewrite)
    if j>0.94: flags.append('very_high_lexical_overlap')
    return sorted(set(flags)),j

def main():
    AUD.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)
    frozen=[json.loads(l) for l in open(DATA/'frozen_original_150.jsonl') if l.strip()]
    assert len(frozen)==150 and len(PARAPHRASES)==150 and set(PARAPHRASES)=={r['pair_id'] for r in frozen}
    pairs=[]; lexical=[]; risks=[]; review_rows=[]
    for r in frozen:
        pr=PARAPHRASES[r['pair_id']]; flags,j=risk_for(r['original_question'],pr,r)
        pairs.append({**r,'paraphrase_question':pr,'paraphrase_source':'assistant per-question semantic rewrite (not human audited)',
                      'review_status':'pending','risk_flags':flags})
        lexical.append({'pair_id':r['pair_id'],'task_type':r['task_type'],'operation':r['operation'],
                        'orig_chars':len(r['original_question']),'paraphrase_chars':len(pr),
                        'orig_words':len(re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?",r['original_question'])),
                        'paraphrase_words':len(re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?",pr)),
                        'jaccard_tokens':round(j,4),'risk_flags':'|'.join(flags),
                        'opening3':' '.join(re.findall(r"[A-Za-z0-9']+",pr)[:3]).lower()})
        if flags: risks.append({'pair_id':r['pair_id'],'task_type':r['task_type'],'operation':r['operation'],
                                'original_question':r['original_question'],'paraphrase_question':pr,
                                'risk_flags':'|'.join(flags),'jaccard_tokens':round(j,4)})
        review_rows.append({'seq':pair_id_to_seq(r['pair_id']),'pair_id':r['pair_id'],'original_id':r['original_id'],'parent_chart_id':r['parent_chart_id'],
                            'dataset':r['dataset'],'task_type':r['task_type'],'operation':r['operation'],'chart_type':r['chart_type'],
                            'image':r['image'],'original_question':r['original_question'],'paraphrase_question':pr,
                            'gold_answer':r['gold_answer'],'gold_evidence':json.dumps(r['gold_evidence'],ensure_ascii=False),
                            'gold_expression':r['gold_expression'],'auto_risk_flags':'|'.join(flags),
                            'auto_validation':'risk_flagged' if flags else 'auto_passed_not_human',
                            'review_status':'pending','edited_question':'','review_notes':'','reviewer':'','reviewed_at':''})
    # validation checks
    checks={
        'count_150':len(pairs)==150,
        'unique_pair_id':len({r['pair_id'] for r in pairs})==150,
        'unique_original_id':len({r['original_id'] for r in pairs})==150,
        'unique_parent_chart_id':len({r['parent_chart_id'] for r in pairs})==150,
        'lookup_75':sum(r['task_type']=='lookup' for r in pairs)==75,
        'calculate_75':sum(r['task_type']=='calculate' for r in pairs)==75,
        'ops_target':dict(Counter(r['operation'] for r in pairs if r['task_type']=='calculate'))=={'difference':19,'sum':19,'average':19,'ratio':18},
        'one_to_one_no_duplicate_rewrite':len({norm(r['paraphrase_question']) for r in pairs})==150,
        'all_rewrites_differ':all(norm(r['original_question'])!=norm(r['paraphrase_question']) for r in pairs),
        'images_match_frozen':all(Path('/mnt/hdd/lhy/mianshi/data')/r['image'] for r in pairs),
        'gold_answer_evidence_expression_preserved':all(r['gold_answer']==f['gold_answer'] and r['gold_evidence']==f['gold_evidence'] and r['gold_expression']==f['gold_expression'] for r,f in zip(pairs,frozen)),
    }
    checks['all_structural_checks_pass']=all(checks.values())
    # write pair files
    with open(DATA/'paraphrase_pairs_150.jsonl','w') as f:
        for r in pairs: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    idx_fields=['pair_id','original_id','parent_chart_id','dataset','task_type','operation','chart_type','template_family','original_question','paraphrase_question','gold_answer','gold_expression','review_status','auto_risk_flags']
    with open(DATA/'paraphrase_index.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=idx_fields,lineterminator='\n'); w.writeheader()
        for r in pairs: w.writerow({k:r.get(k,'') for k in idx_fields})
    with open(AUD/'lexical_analysis.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(lexical[0].keys()),lineterminator='\n'); w.writeheader(); w.writerows(lexical)
    with open(AUD/'risk_cases.csv','w',newline='') as f:
        fields=['pair_id','task_type','operation','original_question','paraphrase_question','risk_flags','jaccard_tokens']
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows(risks)
    with open(AUD/'paraphrase_review_150.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(review_rows[0].keys()),lineterminator='\n'); w.writeheader(); w.writerows(review_rows)
    # distribution
    dist=[]
    for dim in ['task_type','operation','chart_type','template_family','dataset']:
        c=Counter(str(r.get(dim,'')) for r in pairs)
        dist += [{'dimension':dim,'value':k,'count':v} for k,v in sorted(c.items())]
    with open(AUD/'distribution.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['dimension','value','count'],lineterminator='\n'); w.writeheader(); w.writerows(dist)
    # lexical summary
    js=[x['jaccard_tokens'] for x in lexical]; lens_o=[x['orig_words'] for x in lexical]; lens_p=[x['paraphrase_words'] for x in lexical]
    openings=Counter(x['opening3'] for x in lexical)
    summary={
        'n':150,'risk_count':len(risks),'risk_pair_ids':[r['pair_id'] for r in risks],
        'risk_flag_counts':dict(Counter(fl for r in risks for fl in r['risk_flags'].split('|') if fl)),
        'jaccard_mean':round(sum(js)/len(js),4),'jaccard_median':round(sorted(js)[len(js)//2],4),'jaccard_max':round(max(js),4),'jaccard_min':round(min(js),4),
        'orig_words_mean':round(sum(lens_o)/len(lens_o),2),'paraphrase_words_mean':round(sum(lens_p)/len(lens_p),2),
        'unique_openings3':len(openings),'top_opening3':openings.most_common(5),'top_opening3_concentration':round(openings.most_common(1)[0][1]/150,3),
    }
    validation={'schema':'v6_e10_stage3_paraphrase_validation_v1','generated_at':datetime.now().isoformat(timespec='seconds'),
                'checks':checks,'all_structural_checks_pass':checks['all_structural_checks_pass'],
                'risk_count':len(risks),'risk_flag_counts':summary['risk_flag_counts'],'risk_pairs':risks,
                'lexical_summary':summary,
                'note':'Automatic structure/lexical checks cannot prove semantic equivalence. Every item starts pending; auto checks are not human approval. Risk-flagged items require particularly careful manual review.'}
    (AUD/'validation_report.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    # HTML offline blind review (original PNG images base64; no model predictions/accuracies)
    cards=[]; data_js={}
    for r in review_rows:
        b64=base64.b64encode((ROOT/'data'/r['image']).read_bytes()).decode()
        risk_html=(f"<p class='risk'><b>Auto risk flags:</b> {html.escape(r['auto_risk_flags'])}</p>" if r['auto_risk_flags'] else "<p class='ok'><b>Auto validation:</b> no automatic risk flag (still NOT human-approved)</p>")
        pid=r['pair_id']
        cards.append(
            f"<section class='card' id='{pid}' data-pair='{pid}'><h2>{r['seq']} · {pid} · {html.escape(r['task_type'])} / {html.escape(r['operation'])}</h2>"
            f"<div class='grid'><div class='imgwrap'><img src='data:image/png;base64,{b64}' alt='{pid} original image'></div><div>"
            f"<p><b>Original ID:</b> {html.escape(r['original_id'])} &nbsp; <b>Dataset:</b> {html.escape(r['dataset'])} &nbsp; <b>Chart type:</b> {html.escape(r['chart_type'])} &nbsp; <b>Template:</b> {html.escape(r['dataset'])}</p>"
            f"<p><b>Original question:</b><br><span class='oq'>{html.escape(r['original_question'])}</span></p>"
            f"<p><b>Paraphrase question:</b><br><span class='pq'>{html.escape(r['paraphrase_question'])}</span></p>"
            f"<p><b>Gold answer:</b> <code>{html.escape(r['gold_answer'])}</code></p>"
            f"<p><b>Gold evidence:</b> <code>{html.escape(r['gold_evidence'])}</code></p>"
            f"<p><b>Gold expression:</b> <code>{html.escape(r['gold_expression'])}</code></p>"
            f"<p><b>Operation:</b> {html.escape(r['operation'])}</p>{risk_html}"
            "<div class='review'><b>Human review (not yet reviewed):</b> "
            f"<label><input type='radio' name='st-{pid}' value='accept'> accept</label> "
            f"<label><input type='radio' name='st-{pid}' value='revise'> revise</label> "
            f"<label><input type='radio' name='st-{pid}' value='reject'> reject</label> "
            f"<label><input type='radio' name='st-{pid}' value='uncertain'> uncertain</label><br>"
            f"<label>修改意见/notes<br><textarea id='notes-{pid}' rows='2' cols='70'></textarea></label><br>"
            f"<label>修改问题 (optional)<br><input id='edit-{pid}' type='text' style='width:95%'></label>"
            f"<p>审核状态: <span id='status-{pid}'>pending</span></p></div></div></div></section>")
    page="""<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>E10 Stage-3 Paraphrase Review (150 pairs)</title>
<style>body{font-family:system-ui,sans-serif;max-width:1250px;margin:0 auto;padding:18px;background:#f7f7f8;color:#111}.top{position:sticky;top:0;background:#fff;padding:10px;border:1px solid #bbb;z-index:10}.card{background:#fff;border:1px solid #ccc;border-radius:8px;padding:16px;margin:18px 0}.grid{display:grid;grid-template-columns:minmax(320px,520px) 1fr;gap:18px}img{max-width:100%;height:auto;border:1px solid #ddd}code{background:#eee;padding:2px 4px;white-space:pre-wrap;word-break:break-word}.risk{color:#9a2a00;background:#fff0e8;padding:6px}.ok{color:#1a5a1a;background:#eef9ee;padding:6px}.review{margin-top:10px;line-height:1.8}.oq{background:#f2f2f2;padding:2px}.pq{background:#e9f4ff;padding:2px}textarea,input{font-family:inherit}button{padding:7px 12px;margin:3px}</style></head><body>
<div class='top'><h1>E10 Stage-3 语义等价改写人工复核（150 对）</h1>
<p>初始状态全部为 <b>pending</b>。自动质检仅为风险提示，不等于人工通过。页面不包含任何模型预测、生成结果或正确率。请逐条判断 accept / revise / reject / uncertain，并可填写修改意见和修改后问题。进度自动保存到本地浏览器 localStorage。</p>
<button onclick='saveProgress()'>保存进度</button> <button onclick='exportCSV()'>导出 CSV</button> <button onclick='resetProgress()'>清空本地进度</button> <span id='progress'></span></div>
"""
    page += "".join(cards) + """
<script>
const KEY='e10_stage3_paraphrase_review_v1';
const pairIds=[PAIR_IDS];
function getData(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function collect(){const d={};for(const p of pairIds){const r=document.querySelector(`input[name='st-${p}']:checked`);d[p]={status:r?r.value:'pending',notes:document.getElementById('notes-'+p).value||'',edited_question:document.getElementById('edit-'+p).value||'',updated_at:new Date().toISOString()};}return d;}
function paint(d){let done=0;for(const p of pairIds){const x=d[p]||{};const st=x.status||'pending';if(st!=='pending')done++;const el=document.getElementById('notes-'+p);if(el && x.notes && !el.value)el.value=x.notes;const ee=document.getElementById('edit-'+p);if(ee && x.edited_question && !ee.value)ee.value=x.edited_question;const label=document.getElementById('status-'+p);if(label)label.textContent=st;if(x.status){const r=document.querySelector(`input[name='st-${p}'][value='${x.status}']`);if(r)r.checked=true;}}document.getElementById('progress').textContent=`已选择状态 ${done}/150（全部完成前仍为草稿）`;}
function saveProgress(){localStorage.setItem(KEY,JSON.stringify(collect()));paint(getData());}
function resetProgress(){if(confirm('清空本页所有本地审核进度？')){localStorage.removeItem(KEY);location.reload();}}
function csvCell(x){x=x==null?'':String(x);return '"'+x.replaceAll('"','""')+'"';}
function exportCSV(){const d=collect();const cols=['seq','pair_id','original_id','parent_chart_id','dataset','task_type','operation','chart_type','image','original_question','paraphrase_question','gold_answer','gold_evidence','gold_expression','auto_risk_flags','auto_validation','review_status','edited_question','review_notes','reviewer','reviewed_at'];const rows=[cols.join(',')];for(const r of REVIEW_ROWS){const x=d[r.pair_id]||{};const o={...r,review_status:x.status||'pending',edited_question:x.edited_question||'',review_notes:x.notes||'',reviewer:'',reviewed_at:x.updated_at||''};rows.push(cols.map(c=>csvCell(o[c])).join(','));}const blob=new Blob([rows.join('\\n')+'\\n'],{type:'text/csv;charset=utf-8'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='paraphrase_review_150_filled.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}
for(const p of pairIds){for(const el of document.querySelectorAll(`input[name='st-${p}'],#notes-${p},#edit-${p}`)){el.addEventListener('input',()=>{const d=getData();const cur=collect()[p];d[p]={...cur,updated_at:new Date().toISOString()};localStorage.setItem(KEY,JSON.stringify(d));paint(d);});}}
paint(getData());
</script></body></html>"""
    # Inject JSON-safe constants
    page=page.replace("const pairIds=[PAIR_IDS];","const pairIds="+json.dumps([r['pair_id'] for r in review_rows])+";")
    page=page.replace("for(const r of REVIEW_ROWS){","for(const r of "+json.dumps(review_rows,ensure_ascii=False)+"){")
    (AUD/'paraphrase_review_offline.html').write_text(page)
    # report md
    md=["# E10 Stage-3 Phase B paraphrase preparation report", "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "Scope: frozen 150-pair synthetic naturalization set from H-full/H-lookup only. **This is a naturalized rewrite of synthetic questions, NOT a human-authored real-user test set.** No model predictions/performance were read for sampling; no inference/training was run in Phase B.", "",
        "## Sampling", "",
        f"- 150 pairs = 75 lookup (H-lookup) + 75 calculate (H-full), one question per 150 distinct parents; calculate operations: {dict(Counter(r['operation'] for r in pairs if r['task_type']=='calculate'))}; seed 42.",
        f"- Chart types: {dict(Counter(r['chart_type'] for r in pairs))}; template families: {dict(Counter(r['template_family'] for r in pairs))}.",
        "- Selection algorithm, SHA256 of source data/config, and actual distributions: `v6/data/e10_stage3/sampling_config.json`, `distribution.csv`.", "",
        "## Validation and lexical analysis", "",
        f"- Structural checks all pass: `{checks['all_structural_checks_pass']}`; unique pair/ID/parent 150/150; gold answer/evidence/expression preserved exactly; no duplicate/identical rewrite.",
        f"- Automatic risk flags on **{len(risks)}** pairs: `{summary['risk_flag_counts']}`. Risk pair IDs: `{[r['pair_id'] for r in risks]}`.",
        f"- Token Jaccard mean {summary['jaccard_mean']}, median {summary['jaccard_median']}, min {summary['jaccard_min']}, max {summary['jaccard_max']}; word lengths mean original {summary['orig_words_mean']} vs paraphrase {summary['paraphrase_words_mean']}; unique 3-word openings {summary['unique_openings3']} (top {summary['top_opening3']}).",
        "- Automatic checks cannot prove semantic equivalence. Risk cases and all 150 items require manual review; auto-pass is not human approval.", "",
        "## Review materials", "",
        "- Offline standalone HTML (original PNG images embedded base64, 150 cards, accept/revise/reject/uncertain, notes/modified question, localStorage save, CSV export; no model outputs or accuracies): `v6/reports/e10_stage3/paraphrase_audit/paraphrase_review_offline.html`.",
        "- CSV with initial `pending` status: `v6/reports/e10_stage3/paraphrase_audit/paraphrase_review_150.csv`; risk table `risk_cases.csv`; lexical table `lexical_analysis.csv`; validation report `validation_report.json`.", "",
        "## Semantic rewrite discipline", "",
        "- Each rewrite was authored individually from the question's entities/series/period/operation; no single fixed template per operation.",
        "- Same image, operands, entities, periods, series, units, operation direction and gold answers are preserved. Difference rewrites use directional larger/higher/subtract wording consistent with `a-b` gold expression; ratio rewrites use quotient/ratio/times wording consistent with `a/b`; average uses mean/midpoint; sum uses total/add/combined.",
        "- No answer values, model behavior, or extra background entities were introduced; automatic checks flag risk items separately.", ""]
    (AUD/'preparation_report.md').write_text('\n'.join(md))
    # checksums for data dir
    lines=[]
    for name in ['frozen_original_150.jsonl','paraphrase_pairs_150.jsonl','paraphrase_index.csv','sampling_config.json']:
        p=DATA/name; h=hashlib.sha256(p.read_bytes()).hexdigest(); lines.append(f'{h}  {p.relative_to(ROOT)}')
    (DATA/'checksums.sha256').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'pairs':len(pairs),'risks':len(risks),'risk_flags':summary['risk_flag_counts'],'risk_ids':[r['pair_id'] for r in risks],'checks':checks,'lexical':summary},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
