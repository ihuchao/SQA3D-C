"""Build the synthetic cutaway in website/public/scene.json. See docs/demo.md."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "website/public/scene.json"
SCENE = "synthetic_atelier"
BACKGROUND = "#232529"
MATERIALS = {
    "mint": "72e8bc", "iris": "b79bff", "lemon": "ffda63", "poppy": "ff8777",
    "ivory": "fff3cd", "floor": "699f9b", "plaster": "94c8b7",
    "lilac": "a89dbd", "wool": "8acac8", "jade": "41bb94", "berry": "e57b9a",
}
# Palette slot zero is a display-only highlight for appended ghost rows.
PALETTE = ["#ffae91"]
SWATCH = {}
for name, hex_rgb in MATERIALS.items():
    SWATCH[name] = len(PALETTE)
    rgb = np.array(list(bytes.fromhex(hex_rgb)))
    for gain in (.50, .62, .74, .85, .94, 1., 1.15, 1.30):
        val = rgb * gain if gain <= 1 else rgb + (255 - rgb) * (gain - 1)
        PALETTE.append("#" + np.rint(val).astype("u1").tobytes().hex())

BASIC = "density_sparsification__moderate"
EXTERNAL = {
    "operators/pointcloud_c_ops_step08.py": "8918ce4a9e8e75cac1740fae5cb9317a3f8c57fd6f9bbbcab74931f98bc6f423",
    "benchmark.py": "eea85636b3e7d58150f810d4443e10ceac3460a60b2fae72fbe7f741f112fa63",
    "metadata/config.json": "05b445deb2322a87185a2538dacc6f42887f67aaeaa152f7ae8d1f44c70d628d",
}
SETTINGS = [
    ("V2", "c2__den1-jit3__o-den-jit", "Density + jitter"),
    ("V3", "c2__res3-jit2__o-res-jit", "Resolution then jitter"),
    ("V3", "c2__res3-jit2__o-jit-res", "Jitter then resolution"),
    ("V4", "c5__den1-res2-jit3-gho1-crp2__o-den-res-jit-gho-crp", "Full composition"),
]


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Studio:
    def __init__(self):
        self.rng = np.random.Generator(np.random.PCG64(217))
        self.parts = []
        self.place()

    def place(self, x=0., y=0., angle=0.):
        a = math.radians(angle)
        self.basis = np.array([[math.cos(a), math.sin(a), 0],
                               [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
        self.offset = np.array([x, y, 0])

    def emit(self, p, material, tone=5):
        p = np.asarray(p).reshape(-1, 3)
        tone = np.broadcast_to(tone, (len(p),)) + self.rng.uniform(-.65, .65, len(p))
        indices = SWATCH[material] + np.clip(np.rint(tone), 0, 7).astype("u1")
        self.parts.append((p @ self.basis + self.offset, indices))

    def lattice(self, w, h, step):
        step *= 1.52
        nx, ny = max(1, round(w / step)), max(1, round(h / step))
        xy = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1).reshape(-1, 2)
        return ((xy + self.rng.uniform(.22, .78, xy.shape)) / [nx, ny] - .5) * [w, h]

    def line(self, a, b, material, tone=5, step=.036):
        n = max(2, math.ceil(np.linalg.norm(np.subtract(a, b)) / (step*1.55)))
        self.emit(np.linspace(a, b, n), material, tone)

    def pad(self, center, size, material, r=.045, pitch=.045, tilt=0, roll=0):
        # Project each sampled face onto a rounded cuboid; use its normal for shading.
        half = np.array(size) / 2
        core = half - min(r, min(half))
        c, s = math.cos(tilt), math.sin(tilt)
        rot = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
        c, s = math.cos(roll), math.sin(roll)
        rot = rot @ [[c, 0, -s], [0, 1, 0], [s, 0, c]]
        for axis in range(3):
            i, j = (axis+1) % 3, (axis+2) % 3
            for sign in (-1, 1):
                if axis == 2 and sign == -1:
                    continue
                step = pitch if sign * self.basis[axis].dot([1,-1,1]) > 0 else pitch * 1.6
                uv = self.lattice(size[i], size[j], step)
                p = np.zeros((len(uv), 3))
                p[:, [i, j]], p[:, axis] = uv, half[axis] * sign
                q = p.clip(-core, core)
                normal = unit(p-q)
                points = (q + normal * min(r, min(half))) @ rot + center
                light = (normal @ rot @ self.basis) @ [-.43, -.49, .76]
                self.emit(points, material, 3.0 + 4.2*light)

    def turned(self, x, y, z, h, r0, r1, material, aspect=1., lid=True, pitch=.038):
        nz = max(2, round(h / (pitch*1.5)))
        for k, f in enumerate(np.linspace(0, 1, nz)):
            r = r0 + (r1-r0)*f
            n = max(6, round(math.tau*r/(pitch*1.5)))
            a = (np.arange(n) + .5*(k%2))*math.tau/n
            xyz = np.stack((x+r*np.cos(a), y+aspect*r*np.sin(a), np.full(n,z+h*f)), -1)
            self.emit(xyz, material, 3.8-1.6*np.cos(a)-1.6*np.sin(a))
        if lid:
            uv = self.lattice(2*r1, 2*r1*aspect, pitch)
            uv = uv[np.linalg.norm(uv/[1.,aspect], axis=1) < r1]
            self.emit(np.column_stack((uv+[x,y], np.full(len(uv),z+h))), material, 6.4)


def shell(s):
    x, y, h = 2.50, 2.00, 2.45
    # Planked platform with a double arris on the two exposed cut edges.
    for j in range(19):
        uv = s.lattice(2*x, 2*y/19-.02, .084)
        uv[:,1] += -y+(j+.5)*2*y/19
        s.emit(np.column_stack((uv, np.zeros(len(uv)))), "floor", 2.3+(j%3)*.45)
    for z, tone in [(0,5), (-.06,3), (-.12,4)]:
        s.line((-x,-y,z),(x,-y,z),"plaster",tone)
        s.line((x,-y,z),(x,y,z),"plaster",tone-1)
    # An actual opening, not a painted rectangle, with recessed mullions and sill.
    yz = s.lattice(2*y,h,.077) + [0,h/2]
    ya,yb,za,zb = -1.52,.85,.79,2.12
    yy,zz = yz.T
    yz = yz[~((yy>ya)&(yy<yb)&(zz>za)&(zz<zb))]
    s.emit(np.column_stack((np.full(len(yz),-x),yz)), "plaster", 3.2)
    for v in np.linspace(ya,yb,4):
        s.line((-x,v,za),(-x,v,zb),"mint")
    for v in (za,zb-.32,zb):
        s.line((-x,ya,v),(-x,yb,v),"mint")
    s.pad((-x+.06,(ya+yb)/2,za),(.16,yb-ya+.1,.065),"plaster")
    xz = s.lattice(2*x,h,.085) + [0,h/2]
    s.emit(np.column_stack((xz[:,0],np.full(len(xz),y),xz[:,1])), "lilac", 2.25)
    for a,b in [((-x,-y,0),(-x,-y,h)),((-x,-y,h),(-x,y,h)),
                ((-x,y,0),(-x,y,h)),((-x,y,h),(x,y,h)),((x,y,0),(x,y,h))]:
        s.line(a,b,"plaster",5)
    # A framed graphic diptych: sunset, stepped terraces and an arch.
    for k,cx in enumerate((-.63,.12)):
        uv = s.lattice(.63,.77,.032)
        u,v = uv.T
        colors = np.full(len(u),"ivory",dtype="U8")
        if k == 0:
            colors[(u+.08)**2+(v-.13)**2<.145**2] = "poppy"
            colors[v<.6*u-.15] = "iris"
            colors[v<-.37*u-.25] = "jade"
        else:
            arch = u*u + np.maximum(v-.025,0)**2
            colors[arch<.23**2] = "iris"
            colors[arch<.135**2] = "lemon"
            colors[(u>.035)&(v<-.13)] = "poppy"
        xyz = np.column_stack((cx+u, np.full(len(u),1.945), 1.71+v))
        for m in sorted(set(colors)):
            s.emit(xyz[colors==m],m)
        for sign in (-1,1):
            s.line((cx+sign*.33,1.93,1.31),(cx+sign*.33,1.93,2.11),"lemon",2)
            s.line((cx-.33,1.93,1.71+sign*.40),(cx+.33,1.93,1.71+sign*.40),"lemon",2)


def upholstery(s, seats, mat):
    w = seats*.73
    for x in (-w/2,w/2):
        for y in (-.31,.31):
            s.line((x*1.05,y*1.1,.025),(x,y,.27),"lemon",3,.021)
    s.pad((0,0,.25),(w+.15,.88,.20),mat,pitch=.065)
    for i in range(seats):
        x = (i-(seats-1)/2)*.73
        s.pad((x,-.11,.44),(.71,.66,.20),mat,.075)
        s.pad((x,.29,.70),(.71,.21,.62),mat,.082,tilt=-.14)
    for x in (-w/2-.075,w/2+.075):
        s.pad((x,0,.49),(.17,.92,.54),mat,.078)
    if seats == 3:
        s.pad((-.82,.07,.70),(.37,.14,.37),"lemon",.065,.033,-.22,-.22)
        s.pad((.81,.07,.72),(.37,.16,.40),"poppy",.07,.033,-.22,.26)
        s.pad((.52,-.04,.64),(.34,.14,.23),"ivory",.055,.033,-.2,-.12)


def plant(s):
    s.turned(0,0,.025,.43,.17,.235,"poppy",lid=False)
    s.turned(0,0,.42,.07,.245,.245,"poppy",lid=False)
    for i in range(11):
        a = i*2.4
        radial = np.array([math.cos(a),math.sin(a),0])
        across = np.array([-math.sin(a),math.cos(a),0])
        tier = i%3
        z0 = .73 + .23*tier + .07*math.sin(i)
        base = radial*.13 + [0,0,z0]
        s.line((0,0,.40),base,"jade",5,.022)
        # Folded lanceolate leaves: sweep out, arch upward, then bend at the tip.
        for t in np.linspace(.015,.99,15):
            center = base + radial*(.52-.09*tier)*t + [0,0,(.61+.23*tier)*t-.40*t*t]
            width = .105*math.sin(math.pi*t)**.7
            u = np.linspace(-1,1, max(2,round(width*42)))
            p = center + width*u[:,None]*across
            p[:,2] -= width*np.abs(u)*.5
            s.emit(p,"mint" if i%4 else "jade",np.where(u<0,3,6))


def make_room():
    from sqa3dc_compound.state import make_clean
    s = Studio()
    shell(s)
    # Woven bordered area rug.
    uv = s.lattice(2.85,1.72,.056)
    u,v = uv.T
    d = np.minimum(1.425-np.abs(u),.86-np.abs(v))
    stripe = (d<.045)|((d>.105)&(d<.145))
    p = np.column_stack((uv+[.28,-.48],np.full(len(uv),.024)))
    s.emit(p[~stripe],"wool",3.5)
    s.emit(p[stripe],"ivory",5)
    s.place(-.18,1.26)
    upholstery(s,3,"iris")
    s.place(-1.63,-.92,76)
    upholstery(s,1,"poppy")
    s.place(1.75,1.18)
    plant(s)
    s.place(-1.94,.92)
    s.turned(0,0,.01,.045,.19,.19,"lemon")
    s.line((0,0,.05),(0,0,1.63),"lemon",5,.019)
    s.turned(0,0,1.49,.38,.31,.165,"lemon")
    s.place(.31,-.46,-8)
    for x,y in ((-.43,-.14),(.43,-.14),(0,.18)):
        s.line((1.15*x,1.4*y,.04),(x,y,.44),"lemon",3,.018)
    s.turned(0,0,.425,.065,.68,.69,"lemon",aspect=.52)
    s.pad((-.19,0,.514),(.28,.21,.046),"iris",.009,.025)
    s.pad((-.16,.01,.554),(.26,.18,.035),"ivory",.009,.025)
    s.turned(.32,.02,.49,.13,.065,.09,"poppy",pitch=.024)
    s.turned(.32,.02,.62,.09,.09,.043,"poppy",pitch=.024)
    xyz = np.concatenate([a for a,b in s.parts])
    # Snap the authored fixture to mm before assigning stable IDs.
    mm = np.rint(xyz*1000).astype("i4")
    _,q = np.unique(mm,axis=0,return_index=True)
    q.sort()
    xyz = (mm[q]/1000).astype("f4")
    idx = np.concatenate([b for a,b in s.parts])[q]
    rgb = np.array([list(bytes.fromhex(h[1:])) for h in PALETTE],dtype="f4")[idx]
    groups = (idx.astype("i8")-1)//8
    blank = np.zeros(len(xyz),dtype="i8")
    attrs = dict(color=rgb,normal=np.zeros_like(rgb),semantic_gt20=blank,
                 semantic_gt200=blank,instance_gt=blank,swatch=idx)
    return make_clean(SCENE,xyz,attrs,groups,np.eye(4))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frame(xyz, attrs, sid, label, track, **meta):
    colors = attrs["swatch"]
    mm = np.rint(xyz.astype("f8")*1000)
    if not (mm.shape == (len(colors),3) and len(colors) and np.isfinite(mm).all()
            and mm.min() >= -32768 and mm.max() <= 32767
            and colors.dtype == np.uint8 and colors.max() < len(PALETTE)):
        raise ValueError(f"Invalid frame {sid}")
    def pack(arr):
        return base64.b64encode(arr.tobytes()).decode("ascii")
    return dict(id=sid,label=label,track=track,count=len(xyz),**meta,
                xyz=pack(mm.astype("<i2")),colors=pack(colors))


def historical(clean, root):
    from sqa3dc_compound.registry import OPS_SHA
    operator, bench, config = EXTERNAL
    if EXTERNAL[operator] != OPS_SHA:
        raise ValueError("V1 source does not match RC operator pin")
    files = {}
    for name, digest in EXTERNAL.items():
        files[name] = (root / name).read_bytes()
        if sha(files[name]) != digest:
            raise ValueError(f"V1 source hash mismatch: {name}")
    # Execute only the already-verified source bytes; never consult a pyc or sys.path.
    def load(name):
        module = ModuleType(Path(name).stem)
        module.__file__ = str(root/name)
        exec(compile(files[name],name,"exec"),module.__dict__)
        return module
    family, severity = BASIC.split("__")
    params = json.loads(files[config])["corruptions"][family][severity]
    seed = load(bench).seed(SCENE,family,severity)
    xyz, attrs, _ = load(operator).apply_density_sparsification(
        clean.xyz.astype("f8"),clean.point_attributes,params,np.random.default_rng(seed))
    return frame(xyz.astype("f4"),attrs,BASIC,"Density sparsification","V1",
                 severity=severity,parameters=params,seed=str(seed),operator_sha256=OPS_SHA)


def generate(v1_root):
    from sqa3dc_compound import composition as engine
    from sqa3dc_compound.digest import array_digest
    from sqa3dc_compound.registry import SEED, PROTOCOL, validate
    validate(engine.REG)
    clean = make_room()
    original = frame(clean.xyz,clean.point_attributes,"original","Original","clean",
                     array_digest=clean.clean_digest)
    frames = [historical(clean,v1_root)] if v1_root else []
    for track,sid,label in SETTINGS:
        config = engine.read_setting(sid,track)
        out = engine.compose(clean,sid,track=track)
        frames.append(frame(out.xyz,out.point_attributes,sid,label,track,
                            config_sha256=config["config_sha256"],array_digest=array_digest(out),
                            members=config["members"],execution_order=config["execution_order"],
                            ghost_count=int(out.origin.sum())))
    return dict(schema="sqa3dc.room.v1",scene_id=SCENE,synthetic=True,background=BACKGROUND,
                camera=dict(target=[0,0,1.165],direction=[1,-1.2,1.02],up=[0,0,1],
                            width=6.95,height=5.95),
                encoding=dict(xyz="base64:i16le:mm",colors="base64:u8:palette"),
                compound=dict(protocol=PROTOCOL,master_seed=SEED,replicate=0,
                              registry_lock=engine.LOCK),
                palette=PALETTE,original=original,presets=frames)


def dump(value):
    return (json.dumps(value,allow_nan=False,separators=(",",":"))+"\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--v1-root",type=Path,help="trusted external historical V1 tree")
    mode.add_argument("--compound-only",action="store_true",help="omit Basic (no V1 code needed)")
    parser.add_argument("--engine-root",type=Path,default=ROOT,
                        help="tree containing sqa3dc_compound (default: this checkout)")
    parser.add_argument("--output",type=Path,default=ASSET)
    parser.add_argument("--check",action="store_true",help="compare to --output without writing")
    args = parser.parse_args()
    if args.compound_only and not args.check and args.output.resolve()==ASSET.resolve():
        parser.error("choose a separate --output for a compound-only build")
    if not (args.engine_root / "sqa3dc_compound/__init__.py").is_file():
        parser.error("--engine-root must contain the sqa3dc_compound package")
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(args.engine_root.resolve()))
    scene = generate(args.v1_root)
    payload = dump(scene)
    if args.check:
        actual = args.output.read_bytes()
        if args.compound_only:
            doc = json.loads(actual)
            doc["presets"] = [v for v in doc["presets"] if v["id"] != BASIC]
            actual = dump(doc)
            print("V1 excluded from comparison (no historical source supplied)")
        if actual != payload:
            parser.exit(1,"Scene does not match regeneration\n")
    else:
        args.output.write_bytes(payload)
    for v in [scene["original"],*scene["presets"]]:
        print(f"{v['track']:5} {v['count']:6}  {v['id']}")
    print(f"{'Verified' if args.check else 'Built'} {len(payload)} bytes; SHA-256 {sha(payload)}")


if __name__ == "__main__":
    main()
