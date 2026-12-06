"""Synthetic input only. No pickle, QA, or model dependencies."""
from pathlib import Path
import json
import numpy as np
from .registry import sha
from .state import CompoundState, require, check_scene, check_clean

FIXTURES=Path(__file__).resolve().parent/"synthetic_fixture"


def pack(path,state):
    with path.open("xb") as f:
        np.savez(f,xyz=state.xyz, alignment=state.alignment,origin=state.origin,
                 stable_ids=np.asarray(state.stable_ids), groups=state.superpoint_state,
                 **{"attr_"+k:v for k,v in state.point_attributes.items()})


def unpack(path,scene,digest,history=()):
    with np.load(path,allow_pickle=False) as f:
        attrs={k[5:]:f[k] for k in f.files if k.startswith("attr_")}
        names={"xyz","alignment","origin","stable_ids","groups"}|{"attr_"+k for k in attrs}
        require(set(f.files)==names and len(f.files)==len(names),"INVALID_ARCHIVE")
        ids=f["stable_ids"]
        require(ids.ndim==1 and ids.dtype.kind=="U","INVALID_IDS")
        return CompoundState(scene,digest,f["xyz"],attrs,tuple(ids.tolist()),f["origin"],
                             f["groups"],f["alignment"],stage_history=tuple(history))


def load_clean(root,scene):
    check_scene(scene)
    require(scene.startswith("synthetic_"),"UNVERIFIED_REAL_IO")
    root=Path(root)
    path=root/(scene+".npz")
    manifest=root/(scene+".json")
    require(path.is_file() and manifest.is_file(),"MISSING_CLEAN")
    m=json.loads(manifest.read_bytes())
    require(m["scene_id"]==scene and m["split"]=="synthetic","INVALID_FIXTURE")
    require(m["file_sha256"]==sha(path.read_bytes()),"CLEAN_HASH_MISMATCH")
    state=unpack(path,scene,m["clean_array_sha256"])
    check_clean(state)
    require(all(i==f"orig:{n}" for n,i in enumerate(state.stable_ids)),"INVALID_IDS")
    return state
