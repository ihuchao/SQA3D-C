import {createIcons, GitBranch, Layers, Boxes, SlidersHorizontal, Grid2x2, Menu, CodeXml, Scan, Box, ChartNoAxesCombined, Plus, Minus, RotateCcw, ExternalLink, Copy, Repeat2} from 'lucide';
import {CloudView, Rig, type CameraSpec, type Encoded} from './cloud-view';
createIcons({icons:{GitBranch,Layers,Boxes,SlidersHorizontal,Grid2x2,Menu,CodeXml,Scan,Box,ChartNoAxesCombined,Plus,Minus,RotateCcw,ExternalLink, Copy, Repeat2}});
const by=(id:string)=>document.getElementById(id)!;
const menu=document.querySelector<HTMLButtonElement>('.mobile')!;
const nav=by('nav');
function toggle(on:boolean){menu.setAttribute('aria-expanded',String(on));nav.classList.toggle('open',on)}
menu.onclick=()=>toggle(!nav.classList.contains('open'));
function active(){nav.querySelectorAll('a').forEach(a=>a.hash===(location.hash||'#overview')?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'))}
active();window.addEventListener('hashchange',active);nav.onclick=()=>toggle(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&nav.classList.contains('open')){toggle(false);menu.focus()}});

type Descriptor={
  id:string;label:string;track:string;url:string;count:number;ghost_count:number;
  members:{family:string;level:number}[];execution_order:string[];protocol_id:string;
  seed:number|string|null;replicate:number;source_clean_digest:string;config_sha256:string|null;
  output_array_digest:string;geometry_metrics:Record<string,number|null>;provenance:string;sha256:string
};
type Scene={scene_id:string;label:string;camera:CameraSpec;frames:Descriptor[];
  order_comparison:{canonical:string;reverse:string;n_shared_original:number;n_union_original:number;
    order_xyz_mean_m:number;ghost_count_AB:number;ghost_count_BA:number}};
type Index={schema:string;palette:string[];scenes:Scene[]};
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
  if(data.schema!=='sqa3dc.explorer.v2'||!data.scenes.length)throw Error('Unknown scene catalog');
  const sc=select('scene'),tr=select('track'),pr=select('preset'),g=by('highlight') as HTMLInputElement;
  const rig=new Rig(),heroRig=new Rig();
  const view=(id:string,r:Rig,interactive=true)=>new CloudView(by(id) as HTMLCanvasElement,r,interactive);
  const cleanView=view('canvas-clean',rig),out=view('canvas-output',rig),hero=view('hero',heroRig,false);
  choose(sc,data.scenes.map(s=>[s.scene_id,s.label]),'synthetic_atelier');
  let room:Scene,clean:Encoded|undefined,renderedClean='',heroReady=false,abort:AbortController|undefined;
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
    const pair=room.order_comparison;by('pair').hidden=f.track!=='V3';
    by('pair').textContent=f.track==='V3'?'Forward vs reverse: '+pair.n_shared_original.toLocaleString('en-US')+' / '+pair.n_union_original.toLocaleString('en-US')+' shared original IDs · '+num(pair.order_xyz_mean_m,100,2)+' cm mean shift on common IDs · '+pair.ghost_count_AB+' / '+pair.ghost_count_BA+' ghosts.':'';
    by('readout').textContent=f.id+' · '+f.ghost_count+' ghosts';
    by('readout').dataset.frame=f.id;by('readout').dataset.scene=room.scene_id;
    by('label-clean').textContent=room.label;by('label-output').textContent=f.track+' / '+f.label;
    const pairs=[['Scene',room.scene_id],['Protocol',f.protocol_id],['Setting',f.id],
      ['Levels',f.members.map(m=>m.family+':'+m.level).join(' · ')||f.label],['Order',f.execution_order.join(' → ')||f.label],
      ['Seed / replicate',String(f.seed)+' / '+f.replicate],['Clean digest',f.source_clean_digest],['Config SHA-256',f.config_sha256??'Not a compound setting'],
      ['Output digest',f.output_array_digest],['Source',f.provenance]];
    by('provenance').replaceChildren(...pairs.flatMap(([k,v])=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;return [dt,dd]}));
  }
  async function refresh(){
    abort?.abort();const current=new AbortController();abort=current;
    const orig=room.frames.find(f=>f.track==='Clean')!,next=room.frames.find(f=>f.id===pr.value);
    by('readout').removeAttribute('data-frame');by('panes').setAttribute('aria-busy','true');
    if(!next){by('readout').textContent='No verified preset for this track.';return}
    by('readout').textContent='Loading '+room.label+'…';
    try{
      const [original,result]=await Promise.all([clean??loadFrame(orig,current.signal),loadFrame(next,current.signal)]);
      if(current.signal.aborted)return;
      clean=original;
      if(renderedClean!==room.scene_id){cleanView.show(clean,data.palette);renderedClean=room.scene_id}
      if(!heroReady&&room.scene_id==='synthetic_atelier'){heroRig.reset(room.camera);hero.show(clean,data.palette);heroReady=true}
      out.show(result,data.palette,g.checked);report(next);by('panes').setAttribute('aria-busy','false');
    }catch(e){if(current.signal.aborted)return;by('readout').textContent='Scene unavailable: '+String(e);by('panes').setAttribute('aria-busy','false')}
  }
  function presets(){
    choose(pr,room.frames.filter(f=>f.track===tr.value).map(f=>[f.id,f.label]),pr.value);
    by('reverse').hidden=tr.value!=='V3';void refresh();
  }
  function change(){
    room=data.scenes.find(s=>s.scene_id===sc.value)!;clean=undefined;
    rig.reset(room.camera);
    const tracks=[...new Set(room.frames.map(f=>f.track))].filter(t=>t!=='Clean');
    choose(tr,tracks.map(t=>[t,t]),tr.value||'V2');presets();
  }
  by('reverse').onclick=()=>{
    const {canonical,reverse}=room.order_comparison;
    if(tr.value!=='V3'||![canonical,reverse].includes(pr.value))return;
    pr.value=pr.value===canonical?reverse:canonical;void refresh();
  };
  sc.onchange=change;tr.onchange=presets;pr.onchange=()=>void refresh();
  change();
}
init().catch(e=>{by('readout').textContent='Synthetic scene unavailable: '+String(e)});
