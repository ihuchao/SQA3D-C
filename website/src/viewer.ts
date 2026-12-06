import {createIcons, GitBranch, Layers, Boxes, SlidersHorizontal, Grid2x2, Menu, CodeXml, Scan, Box, ChartNoAxesCombined, Plus, Minus, RotateCcw, ExternalLink} from 'lucide';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
createIcons({icons:{GitBranch,Layers,Boxes,SlidersHorizontal,Grid2x2,Menu,CodeXml,Scan,Box,ChartNoAxesCombined,Plus,Minus,RotateCcw,ExternalLink}});
const by=(id:string)=>document.getElementById(id)!;
const menu=document.querySelector<HTMLButtonElement>('.mobile')!;
const nav=by('nav');
function toggle(on:boolean){menu.setAttribute('aria-expanded',String(on));nav.classList.toggle('open',on)}
menu.onclick=()=>toggle(!nav.classList.contains('open'));
function active(){nav.querySelectorAll('a').forEach(a=>a.hash===(location.hash||'#overview')?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'))}
active();window.addEventListener('hashchange',active);nav.onclick=()=>toggle(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&nav.classList.contains('open')){toggle(false);menu.focus()}});
type Frame={id:string,label:string,track:string,count:number,xyz:string,colors:string};
type Room={camera:{target:number[],direction:number[]},palette:string[],presets:Frame[],original:Frame};
const bytes=(s:string)=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
function viewer(id:string,room:Room){
  const canvas=by(id) as HTMLCanvasElement;
  const renderer=canvas.getContext('webgl2',{alpha:true,antialias:true,preserveDrawingBuffer:true})?new T.WebGLRenderer({canvas,alpha:true,antialias:true,preserveDrawingBuffer:true}):null;
  const ctx=renderer?null:canvas.getContext('2d');
  const scene=new T.Scene(),cam=new T.OrthographicCamera(-4,4,3,-3,.01,100);
  cam.up.set(0,0,1);
  const focus=new T.Vector3().fromArray(room.camera.target);
  cam.position.fromArray(room.camera.direction).setLength(15).add(focus);cam.lookAt(focus);
  const mat=new T.PointsMaterial({vertexColors:true,sizeAttenuation:false});
  const points=new T.Points(new T.BufferGeometry(),mat);
  scene.add(points);
  let pos:Float32Array=new Float32Array(),swatch:Uint8Array=new Uint8Array();
  const palette=room.palette.map(hex=>new T.Color(hex));
  const controls=id==='cloud'?new OrbitControls(cam,canvas):null;
  if(controls){controls.target.copy(focus);controls.minZoom=.6;controls.maxZoom=4;controls.update();controls.saveState();}
  function draw(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const scale=Math.min(w/7.1,h/5.85),dpr=Math.min(devicePixelRatio,2);
    cam.right=w/(2*scale);cam.left=-cam.right;cam.top=h/(2*scale);cam.bottom=-cam.top;
    cam.updateProjectionMatrix();cam.updateMatrixWorld();
    mat.size=Math.max(1.05,scale*.038);
    if(renderer){
      if(canvas.width!==Math.floor(w*dpr)||canvas.height!==Math.floor(h*dpr))renderer.setDrawingBufferSize(w,h,dpr);
      renderer.render(scene,cam);
    }else if(ctx){
      canvas.width=w;canvas.height=h;
      const pts=Array.from(swatch,(c,i)=>({c,v:new T.Vector3().fromArray(pos,3*i).project(cam)}));
      pts.sort((a,b)=>b.v.z-a.v.z);
      for(const {v,c} of pts){ctx.fillStyle=room.palette[c];ctx.fillRect((v.x+1)*w/2,(1-v.y)*h/2,mat.size,mat.size)}
    }
  }
  function show(f:Frame){
    const raw=new DataView(bytes(f.xyz).buffer);
    pos=new Float32Array(f.count*3);const rgb=new Float32Array(pos.length);
    for(let i=0;i<pos.length;i++)pos[i]=raw.getInt16(i*2,true)/1000;
    swatch=bytes(f.colors);
    swatch.forEach((c,i)=>palette[c].toArray(rgb,3*i));
    points.geometry.dispose();points.geometry=new T.BufferGeometry();
    points.geometry.setAttribute('position',new T.BufferAttribute(pos,3));
    points.geometry.setAttribute('color',new T.BufferAttribute(rgb,3));
    draw();
  }
  new ResizeObserver(draw).observe(canvas);
  if(controls){
    controls.addEventListener('change',draw);
    const zoom=(x:number)=>{cam.zoom=T.MathUtils.clamp(cam.zoom*x,.6,4);draw()};
    by('in').onclick=()=>zoom(1.25);by('out').onclick=()=>zoom(.8);by('reset').onclick=()=>{controls.reset();draw()};
    canvas.onkeydown=e=>{
      const dx=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),dy=Number(e.key==='ArrowUp')-Number(e.key==='ArrowDown');
      if(!(dx||dy))return;e.preventDefault();
      if(e.shiftKey){
        const delta=new T.Vector3(dx*.15,dy*.15,0).applyQuaternion(cam.quaternion);
        cam.position.add(delta);controls.target.add(delta);
      }else{
        const v=cam.position.clone().sub(controls.target);
        v.applyAxisAngle(new T.Vector3(1,0,0).applyQuaternion(cam.quaternion),dy*.09).applyAxisAngle(cam.up,dx*.09);
        cam.position.copy(controls.target).add(v);
      }
      controls.update();draw();
    };
  }
  return show;
}
async function init(){
  const r=await fetch('/SQA3D-C/scene.json');if(!r.ok)throw Error('scene');
  const data:Room=await r.json();
  viewer('hero',data)(data.original);
  const show=viewer('cloud',data);
  const track=by('track') as HTMLSelectElement, preset=by('preset') as HTMLSelectElement;
  let original=false;
  for(const t of new Set(data.presets.map(f=>f.track)))track.add(new Option(t,t));
  function update(){
    const frame=original?data.original:data.presets.find(x=>x.id===preset.value)!;
    show(frame);
    by('original').setAttribute('aria-pressed',String(original));by('degraded').setAttribute('aria-pressed',String(!original));
    by('readout').textContent=frame.count.toLocaleString('en-US')+' points / '+frame.id;
  }
  function options(){
    preset.replaceChildren(...data.presets.filter(x=>x.track===track.value).map(x=>new Option(x.label,x.id)));
    original=false;update();
  }
  track.onchange=options;preset.onchange=()=>{original=false;update()};
  by('original').onclick=()=>{original=true;update()};by('degraded').onclick=()=>{original=false;update()};
  options();
}
init().catch(()=>{by('readout').textContent='Synthetic scene unavailable. Reload to retry.'});
