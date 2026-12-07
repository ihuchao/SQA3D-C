import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

export type CameraSpec={target:number[];direction:number[];width:number;height:number};
export type Encoded={xyz:string;colors:string;count:number};
const decode=(s:string)=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
type Pose={target:T.Vector3;position:T.Vector3;zoom:number};

// OrbitControls operates on the same camera from either pane. Copy the pivot
// when the active surface changes so panning in one never resets the other.
export class Rig {
  camera=new T.OrthographicCamera(-4,4,3,-3,.01,150);
  target=new T.Vector3();
  specs:CameraSpec={target:[0,0,1],direction:[1,-1,1],width:7,height:6};
  private controls:OrbitControls[]=[];
  private draws:(()=>void)[]=[];
  constructor(){this.camera.up.set(0,0,1)}
  reset(spec=this.specs){
    this.specs=spec;this.target.fromArray(spec.target);
    this.camera.position.fromArray(spec.direction).normalize().multiplyScalar(24).add(this.target);
    this.camera.zoom=1;this.update();
  }
  zoom(ratio:number){this.camera.zoom=T.MathUtils.clamp(this.camera.zoom*ratio,.5,5);this.update()}
  pose():Pose{return {target:this.target,position:this.camera.position,zoom:this.camera.zoom}}
  private update(){
    this.controls.forEach(c=>c.target.copy(this.target));
    this.camera.lookAt(this.target);this.camera.updateProjectionMatrix();this.camera.updateMatrixWorld();
    this.draws.forEach(draw=>draw());
  }
  attach(canvas:HTMLCanvasElement,draw:()=>void,interactive:boolean){
    this.draws.push(draw);
    if(interactive){
      const control=new OrbitControls(this.camera,canvas);
      control.minZoom=.5;control.maxZoom=5;control.enableDamping=false;
      control.addEventListener('change',()=>{this.target.copy(control.target);this.update()});
      this.controls.push(control);
      canvas.addEventListener('keydown',e=>{
        if(['+','=','-'].includes(e.key)){e.preventDefault();this.zoom(e.key==='-'?.8:1.25);return}
        const dx=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft');
        const dy=Number(e.key==='ArrowUp')-Number(e.key==='ArrowDown');
        if(!(dx||dy))return;e.preventDefault();
        if(e.shiftKey){const d=new T.Vector3(dx*.15,dy*.15,0).applyQuaternion(this.camera.quaternion);this.target.add(d);this.camera.position.add(d)}
        else{const v=this.camera.position.clone().sub(this.target);
          v.applyAxisAngle(new T.Vector3(1,0,0).applyQuaternion(this.camera.quaternion),dy*.09).applyAxisAngle(this.camera.up,dx*.09);
          this.camera.position.copy(this.target).add(v)}
        this.update();
      });
    }
    new ResizeObserver(draw).observe(canvas);
  }
}
export class CloudView {
  private renderer:T.WebGLRenderer|null=null;
  private ctx:CanvasRenderingContext2D|null=null;
  private scene=new T.Scene();
  private material=new T.PointsMaterial({vertexColors:true,sizeAttenuation:false});
  private points=new T.Points(new T.BufferGeometry(),this.material);
  private pos=new Float32Array(0);
  private swatch:Uint8Array=new Uint8Array();
  private palette:string[]=[];
  private highlight=true;
  constructor(private canvas:HTMLCanvasElement,private rig:Rig,interactive:boolean){
    try{
      const gl=canvas.getContext('webgl2',{alpha:true,antialias:true,preserveDrawingBuffer:true});
      if(gl)this.renderer=new T.WebGLRenderer({canvas,context:gl,alpha:true,antialias:true,preserveDrawingBuffer:true});
    }catch{ /* A partially initialized GPU canvas cannot switch to a 2D context. */ }
    if(!this.renderer){
      const replacement=canvas.cloneNode(false) as HTMLCanvasElement;canvas.replaceWith(replacement);this.canvas=replacement;
      this.ctx=replacement.getContext('2d');
      if(!this.ctx)throw Error('No canvas renderer');
    }
    this.canvas.dataset.renderer=this.renderer?'webgl':'2d';
    this.scene.add(this.points);rig.attach(this.canvas,()=>this.draw(),interactive);
  }
  show(frame:Encoded,palette:string[],highlight=true){
    this.highlight=highlight;this.palette=palette;
    const raw=new DataView(decode(frame.xyz).buffer);this.swatch=decode(frame.colors);
    if(raw.byteLength!==frame.count*6||this.swatch.length!==frame.count)throw Error('Invalid frame dimensions');
    this.pos=new Float32Array(frame.count*3);
    for(let i=0;i<this.pos.length;i++)this.pos[i]=raw.getInt16(i*2,true)/1000;
    this.points.geometry.dispose();this.points.geometry=new T.BufferGeometry();
    this.points.geometry.setAttribute('position',new T.BufferAttribute(this.pos,3));this.colorize(highlight);
  }
  colorize(highlight:boolean){
    this.highlight=highlight;
    const colors=this.palette.map((hex,i)=>new T.Color(i===0?this.ghostColor():hex));
    const rgb=new Float32Array(this.pos.length);
    this.swatch.forEach((c,i)=>colors[c].toArray(rgb,3*i));
    this.points.geometry.setAttribute('color',new T.BufferAttribute(rgb,3));this.draw();
  }
  private ghostColor(){return this.highlight?'#ff4d82':'#87939a'}
  draw(){
    const {canvas,rig}=this,w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
    const scale=Math.min(w/rig.specs.width,h/rig.specs.height);
    const cam=rig.camera,dpr=Math.min(devicePixelRatio,2);
    cam.right=w/(2*scale);cam.left=-cam.right;cam.top=h/(2*scale);cam.bottom=-cam.top;
    cam.updateProjectionMatrix();cam.updateMatrixWorld();
    this.material.size=Math.max(1.1,scale*.038);
    if(this.renderer){
      if(canvas.width!==Math.floor(w*dpr)||canvas.height!==Math.floor(h*dpr))this.renderer.setDrawingBufferSize(w,h,dpr);
      this.renderer.render(this.scene,cam);
    }else if(this.ctx){
      canvas.width=w;canvas.height=h;
      const pts=Array.from(this.swatch,(c,i)=>({c,v:new T.Vector3().fromArray(this.pos,i*3).project(cam)}));
      pts.sort((a,b)=>b.v.z-a.v.z);
      for(const {c,v} of pts){this.ctx.fillStyle=c===0?this.ghostColor():this.palette[c];
        this.ctx.fillRect((v.x+1)*w/2,(1-v.y)*h/2,this.material.size,this.material.size)}
    }
  }
}
