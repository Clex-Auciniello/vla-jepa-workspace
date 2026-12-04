#!/usr/bin/env python3
"""Galleria web offline per annotare la REGIONE INIZIALE del target nella mixture WM.

Legge soltanto metadata/manifest.jsonl dello stage-1 WM e i suoi PKL fidati.
Esclude exploration e robotic_wm_exploration. Esporta il primo frame FRONT per
ogni episodio selezionato. Nessuna modifica ai dataset originali.

Esempio:
  python mixture_region_web_audit.py --root /mnt/beegfs/a.cuciniello9/datasets/mixture_training --sources merged --task-id 01
  cd /mnt/beegfs/a.cuciniello9/datasets/mixture_region_review
  python -m http.server 8765 --bind 127.0.0.1

Se il server e' sul cluster, usare SSH port forwarding per aprire http://localhost:8765.
La UI salva automaticamente le etichette nel localStorage del browser, MA
bisogna esportare il CSV periodicamente e importarlo per riprendere altrove.

Non aprire file pickle non fidati: pickle.load puo' eseguire codice arbitrario.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SOURCES = ('merged', 'cod', 'osvi', 'vla_jepa', 'plays', 'robotic_wm_plays', 'human')
FIELDS = (
    'id', 'source', 'merged_kind', 'split', 'task_id', 'episode_id', 'relative_path',
    'num_frames', 'num_windows', 'target_color', 'prompt', 'play_type',
    'target_region', 'annotation_notes', 'annotated_at'
)


def load_manifest(root: Path):
    path = root / 'metadata' / 'manifest.jsonl'
    if not path.is_file():
        raise FileNotFoundError(f'Manifest non trovato: {path}')
    records = []
    seen = set()
    with path.open(encoding='utf-8') as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            rel = Path(str(item['relative_path']))
            if rel.is_absolute() or '..' in rel.parts or rel.suffix.lower() != '.pkl':
                raise ValueError(f'Path non valido nel manifest, riga {lineno}: {rel}')
            if rel.as_posix() in seen:
                raise ValueError(f'Path duplicato nel manifest: {rel}')
            seen.add(rel.as_posix())
            item['relative_path'] = rel.as_posix()
            records.append(item)
    return records


def kind(rec):
    if rec['source'] != 'merged':
        return ''
    original = Path(rec.get('source_path') or rec['relative_path']).name.lower()
    return 'scripted' if original.startswith('scripted_') else 'tfrecord'


def color_from_task(tid):
    if tid is None or tid == '':
        return ''
    val = int(tid)
    return ('green', 'yellow', 'blue', 'red')[val // 4] if 0 <= val <= 15 else ''


def read_first_frame(path: Path):
    with path.open('rb') as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, dict) or 'traj' not in payload:
        raise ValueError('PKL non contiene un dizionario con chiave traj')
    traj = payload['traj']
    # Il get(0) fallisce se l'episodio e' vuoto; evita ipotesi su __len__
    # in alcune implementazioni legacy di savers.Trajectory.
    try:
        obs = traj.get(0, decompress=False)['obs']
    except TypeError:
        obs = traj.get(0)['obs']
    im = np.asarray(obs['camera_front_image'])
    if im.dtype != np.uint8 or im.shape != (224, 224, 3):
        raise ValueError(f'Immagine attesa RGB uint8 (224,224,3), trovata {im.shape} {im.dtype}')
    if isinstance(payload.get('episode_prompt'), str):
        prompt = payload['episode_prompt']
    elif isinstance(payload.get('language_instruction'), str):
        prompt = payload['language_instruction']
    else:
        prompt = ''
    play_type = payload.get('play_type')
    if not isinstance(play_type, (str, int, float)):
        play_type = ''
    return np.ascontiguousarray(im), str(prompt), str(play_type)


# HTML standalone: its only external resources are the locally exported images.
HTML = r'''<!doctype html>
<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mixture WM | Annotazione regioni iniziali</title>
<style>
:root { font-family: system-ui,-apple-system,Segoe UI,sans-serif; color-scheme:light; }
* { box-sizing:border-box; }
body { margin:0; color:#152335; background:#f3f5f8; }
header { position:sticky; top:0; z-index:4; background:white; border-bottom:1px solid #dfe4ec; padding:14px max(16px,calc((100vw - 1500px)/2)); box-shadow:0 2px 6px #152b4010; }
h1 { margin:0; font-size:22px; }
.sub { font-size:12px; color:#54677a; margin-top:5px; }
.controls { display:flex; flex-wrap:wrap; gap:9px; margin-top:12px; align-items:end; }
.controls label { display:grid; gap:3px; font-size:11px; font-weight:650; color:#56697d; }
select,input[type="search"],button,textarea { font:inherit; border:1px solid #ccd5e2; color:#152335; background:white; border-radius:7px; padding:8px; }
button { cursor:pointer; }
button:focus-visible,select:focus-visible,textarea:focus-visible { outline:3px solid #90b8eb; }
button.primary { background:#173f6e; border-color:#173f6e; color:white; }
button.secondary { background:#edf2f8; }
button.active { background:#173f6e; color:#fff; border-color:#173f6e; }
.hidden { display:none !important; }
main { max-width:1500px; margin:auto; padding:18px; }
.notice { font-size:13px; background:#fff; border-left:3px solid #c17a27; padding:12px; border-radius:6px; margin-bottom:13px; }
.summary { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; font-size:13px; color:#465a6e; margin-bottom:12px; }
.progress { height:9px; background:#dce4ef; border-radius:10px; overflow:hidden; min-width:200px; flex:1; max-width:470px; }
.progress > div { height:100%; width:0; background:#279267; transition:width .1s; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(265px,1fr)); gap:13px; }
.card { background:white; border:1px solid #dce2eb; border-radius:10px; overflow:hidden; box-shadow:0 2px 7px #1225410c; }
.card .top { padding:11px; display:flex; justify-content:space-between; align-items:start; gap:7px; }
.card strong { font-size:14px; } .muted { font-size:11px; color:#526678; overflow-wrap:anywhere; }
.tag { padding:4px 7px; border-radius:5px; background:#edf2f8; color:#46607a; font-size:11px; white-space:nowrap; }
.preview { display:block; margin:0 11px 8px; border-radius:6px; overflow:hidden; background:#edf1f5; }
.preview img { display:block; width:100%; max-height:285px; aspect-ratio:1/1; object-fit:contain; }
.prompt { font-size:11px; min-height:33px; color:#516478; margin:4px 11px 8px; overflow-wrap:anywhere; }
.choice-row { display:grid; grid-template-columns:repeat(3,1fr); gap:5px; }
.card .actions { padding:9px 11px 11px; border-top:1px solid #e8edf2; }
.choice-row button { padding:9px 3px; font-size:12px; font-weight:700; }
.choice-row button[data-region="back"].selected { background:#6b54ac; color:white; border-color:#6b54ac; }
.choice-row button[data-region="center"].selected { background:#186d9a; color:white; border-color:#186d9a; }
.choice-row button[data-region="front"].selected { background:#1b8064; color:white; border-color:#1b8064; }
.more { display:flex; gap:6px; margin-top:6px; }
.more button { font-size:11px; flex:1; padding:6px; }
.more button.selected { background:#46566b; color:white; }
.note { width:100%; margin-top:7px; min-height:44px; resize:vertical; font-size:12px; }
.bar { display:flex; align-items:center; justify-content:center; gap:12px; padding:16px; }
.bar button { min-width:100px; }
.quick { background:white; border:1px solid #dce2eb; border-radius:10px; padding:20px; max-width:980px; margin:0 auto; }
.quick .display { display:grid; grid-template-columns:minmax(200px,1fr) minmax(200px,260px); gap:20px; align-items:start; }
.quick .display img { max-height:68vh; width:100%; object-fit:contain; background:#eff2f5; border-radius:7px; }
.quick h2 { font-size:17px; margin:0 0 6px; }
.quick .choice-row { margin:16px 0 6px; }
.quick .choice-row button { font-size:14px; padding:14px 5px; }
.quick .note { min-height:82px; }
kbd { display:inline-block; padding:2px 5px; border:1px solid #d3dae4; background:#f4f6f9; border-radius:4px; font-size:11px; }
.stat-row { display:flex; flex-wrap:wrap; gap:10px; }
.stat { background:white; border:1px solid #dce3eb; padding:8px 11px; border-radius:8px; font-size:12px; }
.stat b { font-size:15px; }
#message { font-size:12px; color:#347052; padding-left:6px; }
@media (max-width:750px) { header {position:static;} .quick .display {grid-template-columns:1fr;} .quick .display img {max-height:55vh;} }
</style></head>
<body>
<header>
<h1>Regione iniziale del cubetto — Mixture WM</h1>
<div class="sub">Un episodio = un frame iniziale (t=0). Solo TRAIN per default. Nessun PKL viene modificato.</div>
<div class="controls">
<label>Dataset<select id="dataset"><option value="">Tutti</option></select></label>
<label>Split<select id="split"><option value="">Tutti quelli esportati</option></select></label>
<label>Task<select id="task"><option value="">Tutti</option></select></label>
<label>Tipo merged<select id="kind"><option value="">Entrambi</option></select></label>
<label>Regione annotata<select id="region"><option value="">Tutte</option><option value="unreviewed">Non annotate</option><option value="back">Dietro (verso robot)</option><option value="center">Centro</option><option value="front">Avanti (verso contenitori)</option><option value="uncertain">Incerto</option><option value="na">Nessun target</option></select></label>
<label>Cerca<input id="search" type="search" placeholder="pkl, prompt, ID, task..." /></label>
<button id="gallery" class="active">Galleria</button><button id="quick">Revisione rapida</button>
<button class="primary" id="export">Esporta CSV completo</button>
<button id="import">Importa CSV</button><input id="importFile" type="file" accept=".csv,text/csv" hidden />
</div>
<div id="message" aria-live="polite"></div>
</header>
<main>
<div class="notice"><b>Definizioni:</b> <b>DIETRO</b> = vicino al robot, lontano dai contenitori; <b>CENTRO</b> = fascia intermedia; <b>AVANTI</b> = vicino ai contenitori, lontano dal robot. Per Plays seleziona il target della primitiva indicata nel prompt; se assente/ambiguo usa <b>Incerto</b> o <b>Nessun target</b>. <b>Salvataggio automatico nel browser, non sul cluster:</b> esporta regolarmente il CSV; importalo per riprendere su un browser diverso.</div>
<div class="summary"><div id="stats"></div><div class="progress"><div id="progress"></div></div><div class="stat-row" id="totals"></div></div>
<div id="grid" class="grid"></div><div id="quickPane" class="quick hidden"></div><div id="empty" class="hidden">Nessuna traiettoria per i filtri selezionati.</div>
<div class="bar" id="pagination"><button id="prev">← Precedente</button><span id="pageLabel"></span><button id="next">Successiva →</button></div>
</main>
<script>
'use strict';
const records = __DATA_JSON__;
const namespace = __STORAGE_KEY__;
const columns = __COLUMNS__;
const perPage = 24;
const $ = id => document.getElementById(id);
let annotations = {};
try { annotations = JSON.parse(localStorage.getItem(namespace) || '{}') || {}; } catch(e) { annotations = {}; }
let mode = 'gallery', page = 0, quickIndex = 0;
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const get = r => annotations[r.id] || {};
const status = r => get(r).target_region || 'unreviewed';
const countLabel = s => ({back:'Dietro',center:'Centro',front:'Avanti',uncertain:'Incerto',na:'Nessun target',unreviewed:'Non annotato'})[s] || s;
function persist(){
  try { localStorage.setItem(namespace, JSON.stringify(annotations)); $('message').textContent='Annotazioni salvate in questo browser. Esporta il CSV per backup.'; }
  catch(err) { $('message').textContent='ATTENZIONE: memoria browser non disponibile! Esporta subito il CSV.'; }
}
function annotate(id, region){
  annotations[id] = {...(annotations[id]||{}),target_region:region,annotated_at:new Date().toISOString()};
  persist();
}
function note(id, text){
  annotations[id] = {...(annotations[id]||{}),annotation_notes:text};
  persist();
}
function fill(id, list){
  const select=$(id); for(const v of [...new Set(list.filter(v=>v!==null&&v!==undefined&&v!==''))].sort((a,b)=>String(a).localeCompare(String(b),'it',{numeric:true}))){
    const o=document.createElement('option');o.value=String(v);o.textContent=String(v);select.append(o);
  }
}
fill('dataset',records.map(r=>r.source));fill('split',records.map(r=>r.split));fill('task',records.map(r=>r.task_id));fill('kind',records.map(r=>r.merged_kind));
function filtered(){
  const needle=$('search').value.trim().toLowerCase();
  return records.filter(r=>
    (!$('dataset').value||r.source===$('dataset').value)&&(!$('split').value||r.split===$('split').value)&&
    (!$('task').value||String(r.task_id)===$('task').value)&&(!$('kind').value||r.merged_kind===$('kind').value)&&
    (!$('region').value||status(r)===$('region').value)&&
    (!needle||[r.id,r.episode_id,r.relative_path,r.prompt,r.source,r.task_id,r.play_type].join(' ').toLowerCase().includes(needle))
  );
}
function choiceButtons(r){
  let out='<div class="choice-row">';
  for(const [key,text] of [['back','1 · Dietro (robot)'],['center','2 · Centro'],['front','3 · Avanti (contenitori)']])
    out+=`<button data-id="${esc(r.id)}" data-region="${key}" class="choice ${status(r)===key?'selected':''}">${text}</button>`;
  out+='</div><div class="more">';
  for(const [key,text] of [['uncertain','4 · Incerto'],['na','5 · Nessun target'],['','Cancella scelta']])
    out+=`<button data-id="${esc(r.id)}" data-region="${key}" class="choice ${status(r)===key?'selected':''}">${text}</button>`;
  out+='</div>';
  return out;
}
function card(r){
  return `<article class="card"><div class="top"><div><strong>${esc(r.source)} · ${esc(r.task_id||'senza task')}</strong><div class="muted">${esc(r.relative_path)}</div></div><span class="tag">${esc(r.merged_kind||'t=0')}</span></div>`+
  `<a class="preview" href="${esc(r.image)}" target="_blank" rel="noopener" title="Apri immagine PNG originale"><img loading="lazy" src="${esc(r.image)}" alt="Primo frame ${esc(r.id)}"></a>`+
  `<div class="prompt"><b>${esc(r.target_color||'target da prompt')}</b> · ${esc(r.prompt||'Prompt non disponibile')}<br/>${esc(r.num_windows)} finestre · ${esc(r.num_frames)} frame</div>`+
  `<div class="actions">${choiceButtons(r)}<textarea class="note" data-id="${esc(r.id)}" placeholder="Note: quale cubetto, ambiguità, ecc.">${esc(get(r).annotation_notes||'')}</textarea></div></article>`;
}
function quickCard(r, position, total){
  return `<div class="display"><div><a href="${esc(r.image)}" target="_blank" rel="noopener"><img src="${esc(r.image)}" alt="frame iniziale"></a></div>`+
  `<div><h2>${esc(r.source)} · ${esc(r.task_id||'senza task')}</h2><p class="muted">Scheda ${position+1} di ${total}<br/>${esc(r.relative_path)}</p>`+
  `<p><b>Target:</b> ${esc(r.target_color||'ricava dal prompt')}<br/><b>Prompt:</b> ${esc(r.prompt||'non presente')}<br/><b>Tipologia:</b> ${esc(r.merged_kind||r.play_type||'–')}</p>`+
  `<p class="muted">Tasto <kbd>1</kbd> dietro (robot) · <kbd>2</kbd> centro · <kbd>3</kbd> avanti (contenitori) · <kbd>4</kbd> incerto · <kbd>5</kbd> nessun target. <kbd>←</kbd>/<kbd>→</kbd> per navigare. Dopo la scelta passa automaticamente alla successiva.</p>`+
  `<div>${choiceButtons(r)}</div><textarea class="note" data-id="${esc(r.id)}" placeholder="Note facoltative">${esc(get(r).annotation_notes||'')}</textarea>`+
  `<p class="muted">${esc(r.num_windows)} finestre di training · ${esc(r.num_frames)} frame nell'episodio.</p></div></div>`;
}
function render(){
  const arr = filtered();
  const context = records.filter(r=>(!$('dataset').value||r.source===$('dataset').value)&&(!$('split').value||r.split===$('split').value));
  const counts={back:0,center:0,front:0,uncertain:0,na:0,unreviewed:0};
  for(const r of context)counts[status(r)] = (counts[status(r)]||0)+1;
  const completed=context.length-counts.unreviewed;
  $('stats').textContent=`Mostrate ${arr.length} / ${records.length} · Dataset/split selezionati: ${completed}/${context.length} annotati`;
  $('progress').style.width=context.length?(100*completed/context.length).toFixed(1)+'%':'0%';
  $('totals').innerHTML=['back','center','front','uncertain','na','unreviewed'].map(s=>`<div class="stat">${countLabel(s)} <b>${counts[s]}</b></div>`).join('');
  $('gallery').classList.toggle('active',mode==='gallery'); $('quick').classList.toggle('active',mode==='quick');
  $('empty').classList.toggle('hidden',arr.length>0);
  $('grid').classList.toggle('hidden',mode!=='gallery');$('quickPane').classList.toggle('hidden',mode!=='quick');
  if(mode==='gallery'){
    const pages=Math.max(1,Math.ceil(arr.length/perPage)); page=Math.max(0,Math.min(page,pages-1));
    $('grid').innerHTML=arr.slice(page*perPage,(page+1)*perPage).map(card).join('');
    $('pageLabel').textContent=`Pagina ${page+1} / ${pages}`;
    $('prev').disabled=page===0; $('next').disabled=page>=pages-1;
  } else {
    quickIndex=Math.max(0,Math.min(quickIndex,arr.length-1));
    $('quickPane').innerHTML=arr.length?quickCard(arr[quickIndex],quickIndex,arr.length):'';
    $('pageLabel').textContent=arr.length?`Traiettoria ${quickIndex+1} / ${arr.length}`:'';
    $('prev').disabled=quickIndex===0; $('next').disabled=quickIndex>=arr.length-1;
  }
}
function next(step){if(mode==='gallery')page+=step;else quickIndex+=step;render();}
function resetView(){page=0;quickIndex=0;render();}
for(const id of ['dataset','split','task','kind','region'])$(id).addEventListener('change',resetView);
$('search').addEventListener('input',resetView);
$('gallery').addEventListener('click',e=>{mode='gallery';e.currentTarget.blur();render();});
$('quick').addEventListener('click',e=>{mode='quick';e.currentTarget.blur();render();});
$('prev').addEventListener('click',e=>{e.currentTarget.blur();next(-1);});$('next').addEventListener('click',e=>{e.currentTarget.blur();next(1);});
document.addEventListener('click',e=>{
  const btn=e.target.closest('button.choice'); if(!btn)return;
  const arr=filtered(); const current=mode==='quick'?arr[quickIndex]:null;
  annotate(btn.dataset.id,btn.dataset.region);
  if(mode==='quick'&&current&&current.id===btn.dataset.id){
    // Se il filtro e' "non annotate", l'elemento viene rimosso; tenere l'indice.
    if(!$('region').value||$('region').value==='')quickIndex++;
  }
  render();
});
document.addEventListener('input',e=>{if(e.target.matches('textarea.note'))note(e.target.dataset.id,e.target.value);});
document.addEventListener('keydown',e=>{
  if(mode!=='quick'||e.altKey||e.ctrlKey||e.metaKey||/^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(document.activeElement.tagName))return;
  const r=filtered()[quickIndex]; if(!r)return;
  const map={'1':'back','2':'center','3':'front','4':'uncertain','5':'na'};
  if(map[e.key]){e.preventDefault();annotate(r.id,map[e.key]);if(!$('region').value)quickIndex++;render();}
  else if(e.key==='ArrowRight'){e.preventDefault();next(1);}
  else if(e.key==='ArrowLeft'){e.preventDefault();next(-1);}
});
function csvQuote(v){return '"'+String(v??'').replace(/"/g,'""')+'"';}
function makeCSV(){
  const lines=[columns.map(csvQuote).join(',')];
  for(const r of records){const a=get(r);const row={...r,...a,target_region:status(r)==='unreviewed'?'':status(r)};
    lines.push(columns.map(k=>csvQuote(row[k])).join(','));
  }
  return '\ufeff'+lines.join('\r\n')+'\r\n';
}
$('export').addEventListener('click',()=>{
  const data=makeCSV(); const blob=new Blob([data],{type:'text/csv;charset=utf-8'});
  const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;
  a.download='mixture_region_annotations.csv'; document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);
  $('message').textContent=`CSV esportato: ${records.length} episodi (anche quelli non annotati).`;
});
// Importazione di CSV conforme all'esportazione; parser con gestione campi virgolettati.
function parseCSV(text){
  const out=[];let row=[],cell='',quotes=false;
  text=text.replace(/^\ufeff/,'');
  for(let i=0;i<text.length;i++){
    const c=text[i];
    if(quotes){if(c==='"'&&text[i+1]==='"'){cell+='"';i++;}else if(c==='"')quotes=false;else cell+=c;}
    else if(c==='"')quotes=true;
    else if(c===','){row.push(cell);cell='';}
    else if(c==='\n'){row.push(cell.replace(/\r$/,''));out.push(row);row=[];cell='';}
    else cell+=c;
  }
  if(cell.length||row.length){row.push(cell.replace(/\r$/,''));out.push(row);}
  if(quotes)throw new Error('CSV non valido: virgolette non chiuse');
  return out;
}
$('import').addEventListener('click',()=>$('importFile').click());
$('importFile').addEventListener('change',async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
    const arr=parseCSV(await file.text()); const cols=arr.shift();
    if(!cols||!cols.includes('id')||!cols.includes('target_region'))throw new Error('CSV senza colonne id e target_region');
    const idx=Object.fromEntries(cols.map((c,i)=>[c,i]));
    const known=new Set(records.map(r=>r.id));let imported=0,skipped=0;
    for(const row of arr){const id=row[idx.id];if(!known.has(id)){skipped++;continue;}
      const val=(row[idx.target_region]||'').trim();
      if(!['','back','center','front','uncertain','na'].includes(val)){skipped++;continue;}
      annotations[id]={...get({id}),target_region:val,annotation_notes:idx.annotation_notes===undefined?'':row[idx.annotation_notes]||'',annotated_at:idx.annotated_at===undefined?'':row[idx.annotated_at]||''};
      imported++;
    }
    persist();resetView();$('message').textContent=`Importazione completata: ${imported} righe recuperate; ${skipped} non corrispondenti.`;
  }catch(err){alert('Importazione fallita: '+err.message);}finally{e.target.value='';}
});
render();
</script></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='Root mixture_training (con metadata/manifest.jsonl)')
    parser.add_argument('--output', type=Path, default=None, help='Directory galleria (default: sorella di root)')
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    parser.add_argument('--split', choices=['train', 'validation', 'ood_test', 'all'], default='train')
    parser.add_argument('--task-id', type=str, default=None, help='Un solo task, es. 01')
    parser.add_argument('--merged-kind', choices=['tfrecord', 'scripted'], default=None)
    parser.add_argument('--limit', type=int, default=0, help='Massimo N episodi per sorgente, 0=tutti')
    parser.add_argument('--savers-dir', type=Path, default=None, help='Cartella contenente savers.py, se non importabile')
    parser.add_argument('--overwrite', action='store_true', help='Rigenera la galleria senza toccare il CSV esportato')
    parser.add_argument('--inventory-only', action='store_true', help='Elenca episodi per split/sorgente; non apre PKL')
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = (args.output or root.parent / 'mixture_region_review').expanduser().resolve()
    if output == root or output in root.parents or root in output.parents:
        parser.error('Output deve essere esterno alla cartella mixture_training (nessun genitore/figlio)')
    if args.limit < 0:
        parser.error('--limit deve essere >=0')
    if args.task_id is not None:
        try:
            task_filter = int(args.task_id)
        except ValueError:
            parser.error('--task-id deve essere numerico')
    else:
        task_filter = None

    records = load_manifest(root)
    inventory = Counter((r.get('source','?'),r.get('split','?')) for r in records)
    print('=== Manifest mixture WM ===')
    for (source, split), n in sorted(inventory.items()):
        print(f'{source:24s} {split:12s} {n:5d} episodi')
    if args.inventory_only:
        return

    selected = []
    by_source = Counter()
    for r in sorted(records, key=lambda x:(x.get('source',''), str(x.get('task_id')), x['relative_path'])):
        if r.get('source') not in args.sources:
            continue
        if args.split != 'all' and r.get('split') != args.split:
            continue
        if task_filter is not None and r.get('task_id') != task_filter:
            continue
        if args.merged_kind and r['source']=='merged' and kind(r)!=args.merged_kind:
            continue
        if args.limit and by_source[r['source']] >= args.limit:
            continue
        selected.append(r)
        by_source[r['source']] += 1
    if not selected:
        raise SystemExit('Nessun episodio selezionato: controlla --sources, --split o --task-id')

    if (output / 'index.html').exists() and not args.overwrite:
        raise SystemExit(f'Galleria gia esistente: {output / "index.html"}. Usa --overwrite per rigenerare.')
    if args.savers_dir:
        savers_dir = args.savers_dir.expanduser().resolve()
        if not (savers_dir / 'savers.py').is_file():
            raise FileNotFoundError(f'savers.py non trovato in {savers_dir}')
        sys.path.insert(0, str(savers_dir))
    for name in ('savers', 'multi_task_il.datasets.savers'):
        try:
            importlib.import_module(name)
        except ImportError as exc:
            raise RuntimeError(f'Modulo {name} non importabile: attiva env/PYTHONPATH usato nel preprocessing o passa --savers-dir. Dettagli: {exc}') from exc

    output.mkdir(parents=True, exist_ok=True)
    prepared=[]; errors=[]
    for i,rec in enumerate(selected,1):
        rel=Path(rec['relative_path'])
        src=root/rel
        try:
            if not src.is_file():
                raise FileNotFoundError(src)
            rgb,prompt,play_type=read_first_frame(src)
            image_rel=Path('images')/rel.with_suffix('.png')
            path=output/image_rel
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb,mode='RGB').save(path,format='PNG')
            task_id=rec.get('task_id')
            stable_id=rec['relative_path']
            prepared.append({
                'id': stable_id,
                'source': rec['source'],
                'merged_kind': kind(rec),
                'split': rec.get('split',''),
                'task_id': f'{int(task_id):02d}' if task_id is not None else '',
                'episode_id': str(rec.get('episode_id') or ''),
                'relative_path': rec['relative_path'],
                'num_frames': rec.get('num_frames',''),
                'num_windows': rec.get('num_windows',''),
                'target_color': color_from_task(task_id),
                'prompt': prompt,
                'play_type': play_type,
                'image': image_rel.as_posix(),
            })
        except Exception as exc:
            errors.append({'source':rec['source'],'relative_path':rec['relative_path'],'error':f'{type(exc).__name__}: {exc}'})
            print(f'[{i}/{len(selected)}] ERROR {rec["relative_path"]}: {type(exc).__name__}: {exc}',flush=True)
        if i%50==0 or i==len(selected):
            print(f'[{i}/{len(selected)}] preparati={len(prepared)} errori={len(errors)}',flush=True)

    if not prepared:
        raise RuntimeError('Impossibile estrarre immagini da tutte le traiettorie; controllare gli errori stampati')
    # Namespace associato al dataset, stabile fra rigenerazioni e sottoinsiemi.
    ns='mixture-region-v2-'+hashlib.sha256(str(root).encode()).hexdigest()[:14]
    json_records=json.dumps(prepared,ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    result=HTML.replace('__DATA_JSON__',json_records).replace('__STORAGE_KEY__',json.dumps(ns)).replace('__COLUMNS__',json.dumps(FIELDS))
    (output/'index.html').write_text(result,encoding='utf-8')
    with (output/'index.csv').open('w',encoding='utf-8',newline='') as f:
        columns=list(FIELDS)+['image']
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(prepared)
    with (output/'errors.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['source','relative_path','error']);writer.writeheader();writer.writerows(errors)
    print('\n=== AUDIT REGIONI ===')
    print('Per sorgente:',dict(Counter(r['source'] for r in prepared)))
    print('Galleria:',output/'index.html')
    print('Inventario:',output/'index.csv')
    print('Errori:',len(errors),'(dettagli in errors.csv)')
    print('Avvio server: cd',output,'&& python -m http.server 8765 --bind 127.0.0.1')
    print('CSV delle annotazioni: esportato dal browser con pulsante Esporta CSV completo')
    print('I PKL originali non vengono mai modificati.')
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
