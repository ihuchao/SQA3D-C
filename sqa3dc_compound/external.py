"""Only verified processed Clean inputs. The user supplies the V1 root explicitly."""
import pickle
from pathlib import Path
import numpy as np
from .state import make_clean,check_scene
from .evaluation.common import PINS,pinned,lines,check,sha
from .real.io import arrays
from .fixture import load_clean as load_toy

ALIGN="scannet_axis_align_matrix_trainval.pkl"

def load(root,scene):
    root=Path(root).resolve()
    check_scene(scene)
    if scene.startswith("synthetic_"):
        return load_toy(root,scene)
    rows=[r for r in lines(pinned(root/"metadata/scene_settings.jsonl")) if r["scene_id"]==scene]
    check(len(rows)==15 and all(r["split"]=="test" for r in rows),"UNKNOWN_SCENE")
    clean=root/"private_clean"
    def data(name,h):
        path=clean/name
        check(path.resolve().is_relative_to(clean),"UNSAFE_PATH")
        b=path.read_bytes()
        check(b and sha(b)==h,"INVALID_INPUT_SHA256")
        return b
    blobs=[]
    for field in ("clean_scene","clean_superpoint"):
        ref=rows[0][field]
        check(all(r[field]==ref for r in rows),"INPUT_CONFLICT")
        b=data(ref["path"],ref["sha256"])
        check(len(b)==ref["bytes"],"INVALID_LENGTH")
        blobs.append(b)
    mat=pickle.loads(data(ALIGN,PINS[ALIGN]))[scene]
    raw,sp=arrays(*blobs,scene)
    return make_clean(scene,raw["coord"],{k:v for k,v in raw.items() if k not in ("coord","scene_id")},sp,np.asarray(mat,dtype="f8"))

def public(path,state,writing=False):
    if state.scene_id.startswith("synthetic_"):
        return {}
    import torch
    p,b=[path/d/(state.scene_id+ext) for d,ext in (("val",".pth"),("super_points",".bin"))]
    obj=dict(coord=state.xyz,scene_id=state.scene_id,**state.point_attributes)
    if writing:
        p.parent.mkdir()
        b.parent.mkdir()
        with p.open("xb") as f:torch.save(obj,f)
        with b.open("xb") as f:state.superpoint_state.astype("<i8",copy=False).tofile(f)
    check(p.resolve()==p and b.resolve()==b,"UNSAFE_PATH")
    pb,bb=p.read_bytes(),b.read_bytes()
    raw,groups=arrays(pb,bb,state.scene_id)
    check(np.array_equal(groups,state.superpoint_state),"PUBLIC_BIN_MISMATCH")
    for k,v in obj.items():
        if k!="scene_id":
            check(np.array_equal(v,raw[k]) and v.dtype==raw[k].dtype,"PUBLIC_PTH_MISMATCH")
    return {x.relative_to(path).as_posix():sha(y) for x,y in [(p,pb),(b,bb)]}
