"""Run from the ChartFocus root. Generates a standalone, offline review page."""
from pathlib import Path
import base64, csv, io, json, hashlib, sys

root = Path.cwd()
audit = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "v4/audit"
with (audit / "blind_review.csv").open(encoding="utf-8-sig", newline="") as f:
    items = list(csv.DictReader(f))
assert len(items) == len({x["id"] for x in items}) == 100
refs = {r["id"]: r for r in map(json.loads, (audit / "reference_answers.jsonl").read_text(encoding="utf-8-sig").splitlines())}
images = []
for row in items:
    ref = refs[row["id"]]
    assert ref["question"] == row["question"] and ref["image"] == row["image"], row["id"]
    p = (root / "data" / row["image"]).resolve()
    assert p.is_relative_to((root / "data").resolve()) and p.suffix.lower() == ".png"
    images.append("data:image/png;base64," + base64.b64encode(p.read_bytes()).decode())
def pack(obj):
    return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")
key = hashlib.sha256(pack(items).encode()).hexdigest()
page = r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ChartFocus 盲审</title>
<style>body{font:16px/1.5 system-ui;margin:auto;max-width:1300px;padding:20px;background:#f3f6f7;color:#183340}
header,nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button,select,input{font:inherit;padding:7px;border:1px solid #a7bac3;border-radius:6px;max-width:100%;box-sizing:border-box}button{background:#10675d;color:white;cursor:pointer}button:disabled{opacity:.45;cursor:default}main{display:grid;grid-template-columns:3fr 2fr;gap:16px}article,aside{background:white;border-radius:12px;padding:18px}img{width:100%;cursor:zoom-in}img.big{position:fixed;inset:0;height:100%;object-fit:contain;background:white;cursor:zoom-out}label{display:block;margin:8px 0}input{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf5f4;padding:10px}#msg{color:#934109} @media(max-width:850px){main{display:block}}</style>
<header><b>ChartFocus · 人工盲审</b><span id="stats"></span><button id="backup">备份进度</button><button id="restore">恢复备份</button><input hidden type="file" id="file" accept=".json"></header>
<p id="msg"></p><nav><button id="prev">上一题</button><select id="jump"></select><button id="next">下一题</button><button id="missing">首个未完成</button><button id="lock">锁定作答并开始核对</button><button id="download">导出 CSV</button></nav>
<main><article><h3 id="question"></h3><img id="pic" alt="点击放大原图"><p>点击图片可放大或还原。若无法读数，填“无法判断”并写明原因，核对时将相应项目标为否。</p><pre hidden id="ref"></pre></article><aside id="fields"></aside></main>
<script>
const original=__ROWS__, pictures=__IMAGES__, refs=__REFS__, key="chartfocus-__KEY__";
const $=id=>document.getElementById(id), names=["my_entity","my_values","my_unit","my_operation","my_answer"], flags=["readable","entity_ok","unit_ok","operation_ok","answer_ok"];
const labels=["实体（系列、年份或类别）","从图上读到的数值","单位（无单位填 1）","运算（写出算式）","独立答案","图片及问题可读、可解","目标实体与对应数值正确","单位与尺度正确","运算及方向正确","参考答案正确","失败原因（有否项时必填）","备注（可选）"];
let s={key,rows:original.map(r=>({...r})),i:0,locked:false};
const answered=r=>names.every(k=>r[k].trim()), checked=r=>flags.every(k=>["1","0"].includes(r[k]))&&(!flags.some(k=>r[k]==="0")||r.reason.trim().length>0);
function restore(t){let x=JSON.parse(t);if(x.key!==key||x.rows.length!==100||!x.rows.every((r,i)=>["id","image","question","chart_type"].every(k=>r[k]===original[i][k]))||x.locked&&!x.rows.every(answered))throw Error("备份不匹配");s=x}
try{let prev=localStorage.getItem(key);if(prev)restore(prev)}catch{}
function update(){
 let a=s.rows.filter(answered).length,b=s.rows.filter(checked).length,p=s.rows.filter(r=>checked(r)&&flags.every(k=>r[k]==="1")).length;
 $("stats").textContent="作答 "+a+"/100 · 核对 "+b+"/100 · 五项全通过 "+p;
 $("lock").disabled=s.locked||a!==100;$("download").disabled=!s.locked||b!==100;
 $("prev").disabled=s.i===0;$("next").disabled=s.i===99;
 $("msg").textContent=s.locked?"第二阶段 · 独立答案已锁定。对照原图与参考标注逐项核对，不能只按答案是否一致判定。":"第一阶段 · 只看图和问题。浏览器尝试自动保存，请定期备份进度。";
 try{localStorage.setItem(key,JSON.stringify(s))}catch{$("msg").textContent+=" 自动保存不可用，请手动备份！"}
 for(let i=0;i<100;i++)$("jump").options[i].text=(i+1)+" "+(s.locked?checked:answered)(s.rows[i])+" "+s.rows[i].id;
}
function draw(){let r=s.rows[s.i];$("jump").value=s.i;$("question").textContent=r.question;$("pic").src=pictures[s.i];$("fields").replaceChildren();
 $("ref").hidden=!s.locked;if(s.locked){let {evidence,operation,expression,answer}=refs[r.id];$("ref").textContent=JSON.stringify({evidence,operation,expression,answer},null,2)}
 ;[...names,...flags,"reason","notes"].forEach((k,j)=>{let flag=flags.includes(k);if(flag&&!s.locked)return;let l=document.createElement("label"),e=document.createElement(flag?"select":"input");l.textContent=labels[j]+" ";if(flag){for(let [v,t] of [["","待核对"],["1","是"],["0","否"]])e.add(new Option(t,v))}e.value=r[k];e.disabled=s.locked&&names.includes(k);e.oninput=()=>{r[k]=e.value;update()};l.append(e);$("fields").append(l)});update()}
function save(name,body){let a=document.createElement("a");a.download=name;a.href=URL.createObjectURL(new Blob([body],{type:"application/octet-stream"}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}
s.rows.forEach((r,i)=>$("jump").add(new Option(r.id,i)));
$("jump").onchange=e=>{s.i=+e.target.value;draw()};$("prev").onclick=()=>{s.i--;draw()};$("next").onclick=()=>{s.i++;draw()};
$("missing").onclick=()=>{let i=s.rows.findIndex(r=>!(s.locked?checked:answered)(r));if(i>=0){s.i=i;draw()}};
$("pic").onclick=()=> $("pic").classList.toggle("big");
$("backup").onclick=()=>save("blind_progress.json",JSON.stringify(s));
$("restore").onclick=()=>$("file").click();$("file").onchange=async e=>{try{restore(await e.target.files[0].text());draw()}catch{alert("无法恢复，请检查备份与题目版本")}e.target.value=""};
$("lock").onclick=()=>{if(!confirm("锁定 100 条独立作答后将显示参考答案。确认进入核对阶段？"))return;s.locked=true;s.i=0;draw()};
$("download").onclick=()=>{let cols=Object.keys(original[0]),q=v=>'"'+String(v).replaceAll('"','""')+'"';let out=[cols.join(",")];for(let r of s.rows){r.pass=flags.every(k=>r[k]==="1")?"1":"0";out.push(cols.map(k=>q(r[k])).join(","))}save("blind_review.csv",out.join("\r\n")+"\r\n")};draw();
</script></html>'''
out = audit / "blind_review_offline.html"
out.write_text(page.replace("__KEY__", key).replace("__REFS__", pack(refs)).replace("__IMAGES__", pack(images)).replace("__ROWS__", pack(items)), encoding="utf-8")
print(out)
