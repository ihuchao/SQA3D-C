import {createIcons, GitBranch, Layers, Boxes, SlidersHorizontal, Grid2x2, Menu, CodeXml, Scan, Box, ChartNoAxesCombined, Plus, Minus, RotateCcw, ExternalLink, Copy, Repeat2} from 'lucide';
import {CloudView, Rig, type CameraSpec, type Encoded} from './cloud-view';
createIcons({icons:{GitBranch,Layers,Boxes,SlidersHorizontal,Grid2x2,Menu,CodeXml,Scan,Box,ChartNoAxesCombined,Plus,Minus,RotateCcw,ExternalLink, Copy, Repeat2}});
import {compound,combo,combinations,names,severity,title,type Entry,type Member,type Track} from './preview-catalog';
const by=(id:string)=>document.getElementById(id)!;
const menu=document.querySelector<HTMLButtonElement>('.mobile')!;
const nav=by('nav');
function toggle(on:boolean){menu.setAttribute('aria-expanded',String(on));nav.classList.toggle('open',on)}
menu.onclick=()=>toggle(!nav.classList.contains('open'));
function active(){nav.querySelectorAll('a').forEach(a=>a.hash===(location.hash||'#overview')?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'))}
active();window.addEventListener('hashchange',active);nav.onclick=()=>toggle(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&nav.classList.contains('open')){toggle(false);menu.focus()}});

type Descriptor={
  id:string;label:string;url:string;count:number;ghost_count:number;members:Member[];
  execution_order:string[];protocol_id:string;seed:number|string|null;replicate:number|null;
  source_clean_digest:string;config_sha256:string|null;output_array_digest:string;
  geometry_metrics:Record<string,number|null>;provenance:string;sha256:string;
};
type OrderPair={canonical:string;reverse:string;n_shared_original:number;n_union_original:number;
  original_id_jaccard:number|null;order_xyz_mean_m:number|null;order_xyz_max_m:number|null;ghost_count_AB:number;ghost_count_BA:number};
type Scene={scene_id:string;label:string;camera:CameraSpec;frames_by_id:Record<string,Descriptor>;
  preview_ids_by_track:Record<Track,string[]>;order_pairs:OrderPair[]};
type Index={schema:string;palette:string[];scenes:Scene[];catalog:Record<'V2'|'V3'|'V4',string[]>};
const indexURL=new URL('/SQA3D-C/demo/index.json',location.origin);
const select=(id:string)=>by(id) as HTMLSelectElement;
const choose=(el:HTMLSelectElement,values:[string,string][],preferred:string)=>{
  el.replaceChildren(...values.map(([id,title])=>new Option(title,id)));
  if(values.some(([id])=>id===preferred))el.value=preferred;
};
async function loadFrame(frame:Descriptor,signal:AbortSignal){
  const url=new URL(frame.url,indexURL);
  if(!url.href.startsWith(new URL('.',indexURL).href))throw Error('Unexpected asset location');
  const res=await fetch(url,{signal});if(!res.ok)throw Error('Frame unavailable');
  const bytes=await res.arrayBuffer();
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
  if(sha!==frame.sha256)throw Error('Frame digest mismatch');
  const data=JSON.parse(new TextDecoder().decode(bytes)) as Encoded & {id:string,origin:string};
  if(data.id!==frame.id||data.count!==frame.count)throw Error('Frame identity mismatch');
  return data;
}
const num=(v:number|null,factor:number,digits:number)=>v==null?'N/A':(v*factor).toLocaleString('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
async function init(){
  const res=await fetch(indexURL);if(!res.ok)throw Error('Scene index unavailable');
  const data:Index=await res.json();
  if(data.schema!=='sqa3dc.explorer.v3'||!data.scenes.length)throw Error('Unknown scene catalog');
  const sc=select('scene'),tr=select('track'),fam=select('family'),pair=select('pair-select'),
    arity=select('arity'),comb=select('combination'),la=select('level-a'),lb=select('level-b'),
    catalog=select('catalog-id'),search=by('catalog-search') as HTMLInputElement,
    g=by('highlight') as HTMLInputElement,rev=by('reverse'),status=by('readout');
  const rig=new Rig(),heroRig=new Rig();
  const view=(id:string,r:Rig,interactive=true)=>new CloudView(by(id) as HTMLCanvasElement,r,interactive);
  const cleanView=view('canvas-clean',rig),out=view('canvas-output',rig),hero=view('hero',heroRig,false);
  by('renderer-note').hidden=by('canvas-output').dataset.renderer!=='2d';
  choose(sc,data.scenes.map(s=>[s.scene_id,s.label]),'synthetic_atelier');
  const levels=severity.map((v,i):[string,string]=>[String(i+1),v]);
  choose(la,levels,'2');choose(lb,levels,'2');
  choose(tr,['V1','V2','V3','V4'].map(t=>[t,t]),'V2');
  choose(fam,Object.entries(names),'den');choose(arity,['2','3','4','5'].map(k=>[k,k+' families']),'2');
  const track=()=>tr.value as Track;
  const compoundRows={V2:data.catalog.V2.map(compound),V3:data.catalog.V3.map(compound),V4:data.catalog.V4.map(compound)};
  let room:Scene,rows:Entry[]=[],selected:Entry,clean:Encoded|undefined,renderedClean='',heroReady=false,abort:AbortController|undefined;
  let previous:{hash:string;frame:Encoded}|undefined;
  const previews=()=>room.preview_ids_by_track[track()];
  function mode(key:string){
    for(const id of ['compare','original','degraded'])by(id).setAttribute('aria-pressed',String(id===key));
    by('panel-clean').hidden=key==='degraded';by('panel-output').hidden=key==='original';by('panes').classList.toggle('single',key!=='compare');
    cleanView.draw();out.draw();
  }
  for(const id of ['compare','original','degraded'])by(id).onclick=()=>mode(id);
  by('in').onclick=()=>rig.zoom(1.25);by('out').onclick=()=>rig.zoom(.8);by('reset').onclick=()=>rig.reset();
  g.onchange=()=>out.colorize(g.checked);
  const metricKeys=[['count','n_final',1,0],['retention','original_point_retention',100,2],['ghost','ghost_fraction_final',100,2],['mean','displacement_mean_m',100,2],['p95','displacement_p95_m',100,2],['cov5','coverage_3d_h005m',100,2],['cov10','coverage_3d_h010m',100,2]] as const;
  function report(f:Descriptor){
    for(const [id,key,scale,digits] of metricKeys)by('metric-'+id).textContent=num(f.geometry_metrics[key],scale,digits);
    const pair=track()==='V3'?room.order_pairs.find(p=>p.canonical===f.id||p.reverse===f.id):undefined;
    by('pair').hidden=!pair;
    by('pair').textContent=pair?'Forward vs reverse: '+pair.n_shared_original.toLocaleString('en-US')+' / '+pair.n_union_original.toLocaleString('en-US')+' shared original IDs · Jaccard '+num(pair.original_id_jaccard,1,3)+' · '+num(pair.order_xyz_mean_m,100,2)+' cm mean / '+num(pair.order_xyz_max_m,100,2)+' cm max shift · '+pair.ghost_count_AB+' / '+pair.ghost_count_BA+' ghosts.':'';
    status.textContent=f.id+' · '+f.ghost_count+' ghosts';
    status.dataset.frame=f.id;status.dataset.scene=room.scene_id;status.dataset.state='ready';
    by('label-clean').textContent=room.label;by('label-output').textContent=track()+' / '+f.label;
    const pairs=[['Scene',room.scene_id],['Protocol',f.protocol_id],['Setting',f.id],
      ['Levels',f.members.map(m=>m.family+':'+m.level).join(' · ')||f.label],['Order',f.execution_order.join(' → ')||f.label],
      ['Seed / replicate',String(f.seed)+' / '+f.replicate],['Clean digest',f.source_clean_digest],['Config SHA-256',f.config_sha256??'Not a compound setting'],
      ['Output digest',f.output_array_digest],['Source',f.provenance]];
    by('provenance').replaceChildren(...pairs.flatMap(([k,v])=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;return [dt,dd]}));
  }
  function syncCatalog(){
    const query=search.value.trim().toLowerCase(),matches=rows.filter(e=>e.id.includes(query));
    matches.sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0);
    if(select('catalog-sort').value==='desc')matches.reverse();
    const visible=new Set(previews());
    choose(catalog,matches.map(e=>[e.id,e.id+' · '+(visible.has(e.id)?'Preview available':'Generate locally')]),selected.id);
    if(!matches.some(e=>e.id===selected.id))catalog.selectedIndex=-1;
    by('catalog-count').textContent=matches.length+' of '+rows.length+' configurations';
    (by('copy-id') as HTMLButtonElement).disabled=!catalog.value;
  }
  function clearReport(){
    delete status.dataset.frame;
    for(const [key] of metricKeys)by('metric-'+key).textContent='N/A';
    by('pair').hidden=true;by('pair').textContent='';by('provenance').replaceChildren();
    by('label-output').textContent='';by('label-clean').textContent='';
  }
  async function refresh(){
    abort?.abort();const current=new AbortController();abort=current;
    const id=selected.id,t=track(),orig=room.frames_by_id.original,next=previews().includes(id)?room.frames_by_id[id]:undefined;
    clearReport();status.dataset.scene=room.scene_id;status.dataset.selection=id;
    by('panes').hidden=!next;by('panes').setAttribute('aria-busy',String(!!next));by('local-only').hidden=!!next;
    const command=next?'':'python -B -m sqa3dc_compound generate --scene-id "$SCENE_ID" --track '+t+' --setting-id '+id+' --data-root /path/to/licensed-inputs --cache-root /path/to/private/cache --cache-mode write';
    by('cli-command').textContent=command;
    if(!next){status.dataset.state='local';status.textContent=id+' · No static preview';return}
    status.dataset.state='loading';status.textContent='Loading '+room.label+'…';
    try{
      const [original,result]=await Promise.all([clean??loadFrame(orig,current.signal),previous?.hash===next.sha256?previous.frame:loadFrame(next,current.signal)]);
      if(current.signal.aborted)return;
      clean=original;previous={hash:next.sha256,frame:result};
      if(renderedClean!==room.scene_id){cleanView.show(clean,data.palette);renderedClean=room.scene_id}
      if(!heroReady&&room.scene_id==='synthetic_atelier'){heroRig.reset(room.camera);hero.show(clean,data.palette);heroReady=true}
      out.show(result,data.palette,g.checked);report(next);by('panes').setAttribute('aria-busy','false');
    }catch(e){if(current.signal.aborted)return;clearReport();status.dataset.state='error';status.textContent='Scene unavailable: '+String(e);by('panes').hidden=true;by('panes').setAttribute('aria-busy','false')}
  }
  function show(entry:Entry){
    selected=entry;
    const t=track(),key=combo(entry);
    for(const label of document.querySelectorAll<HTMLElement>('[data-for]'))label.hidden=!label.dataset.for!.split(' ').includes(t);
    if(t==='V1')fam.value=key;
    if(t==='V2'||t==='V3')choose(pair,combinations(rows,2).map(k=>[k,title(k)]),key);
    if(t==='V4'){
      arity.value=String(entry.families.length);
      choose(comb,combinations(rows,entry.families.length).map(k=>[k,title(k)]),key);
    }
    la.value=String(entry.levels[0]);lb.value=String(entry.levels[1]??2);
    by('level-a-label').textContent=t==='V2'?names[entry.families[0]]+' level':'Severity';
    by('level-b-label').textContent=(names[entry.families[1]]??'B')+' level';
    const reverse=entry.order[0]!==entry.families[0];
    rev.setAttribute('aria-pressed',String(reverse));rev.querySelector('span')!.textContent=reverse?'Reverse':'Forward';
    by('coverage').textContent='Static preview: '+previews().length+'/'+rows.length+' · '+t+' · per scene';
    syncCatalog();void refresh();
  }
  function lookup(key:string,levels:number[],reverse=false){
    const e=rows.find(e=>combo(e)===key&&e.levels.join()===levels.join()&&(e.order[0]!==e.families[0])===reverse);
    if(!e)throw Error('No matching registry entry');
    search.value='';show(e);
  }
  function trackChange(){
    const t=track(),previousId=selected?.id;
    rows=t==='V1'?previews().map(id=>{const f=room.frames_by_id[id];return {id,families:f.members.map(m=>m.family),levels:f.members.map(m=>m.level),order:f.execution_order}}):compoundRows[t];
    search.value='';
    const matched=rows.find(e=>e.id===previousId&&previews().includes(e.id));
    if(matched){show(matched);return}
    if(t==='V1'){lookup('den',[2]);return}
    lookup('den-jit',[2,2]);
  }
  function change(){
    room=data.scenes.find(s=>s.scene_id===sc.value)!;clean=undefined;previous=undefined;
    rig.reset(room.camera);
    if(selected){show(selected)}else{trackChange()}
  }
  function controls(){
    const t=track();
    if(t==='V1')lookup(fam.value,[+la.value]);
    if(t==='V2')lookup(pair.value,[+la.value,+lb.value]);
    if(t==='V3')lookup(pair.value,[2,2],rev.getAttribute('aria-pressed')==='true');
    if(t==='V4')lookup(comb.value,Array(+arity.value).fill(2));
  }
  sc.onchange=change;tr.onchange=trackChange;
  for(const field of [fam,pair,la,lb,comb])field.onchange=controls;
  arity.onchange=()=>{const k=+arity.value;lookup(combinations(rows,k)[0],Array(k).fill(2))};
  rev.onclick=()=>lookup(combo(selected),selected.levels,selected.order[0]===selected.families[0]);
  select('catalog-sort').onchange=syncCatalog;
  search.oninput=syncCatalog;catalog.onchange=()=>{const e=rows.find(e=>e.id===catalog.value);if(e)show(e)};
  for(const [id,value] of [['copy-cli',()=>by('cli-command').textContent??''],['copy-id',()=>catalog.value]] as const){
    by(id).onclick=async()=>{try{await navigator.clipboard.writeText(value());by(id).title='Copied'}catch{by(id).title='Copy unavailable'}};
  }
  change();
}
init().catch(e=>{
  const readout=by('readout');readout.dataset.state='error';delete readout.dataset.frame;
  readout.textContent='Synthetic scene unavailable: '+String(e);
  by('panes').hidden=true;by('panes').setAttribute('aria-busy','false');by('pair').hidden=true;
  by('pair').textContent='';by('provenance').replaceChildren();by('local-only').hidden=true;
  for(const value of document.querySelectorAll('[id^="metric-"]'))value.textContent='N/A';
});
