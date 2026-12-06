"""Internal lineage and row-aligned arrays. Raw float32, aligned float64."""
from dataclasses import dataclass, replace
import re
import numpy as np

FIELDS = ("color", "normal", "semantic_gt20", "semantic_gt200", "instance_gt")
ORIGINAL = re.compile(r"orig:(0|[1-9][0-9]*)")
GHOST = re.compile(r"ghost:gho:[123]:(0|[1-9][0-9]*)")


class Failure(ValueError):
    def __init__(self, code, detail="", **context):
        self.record = dict(status="fail", code=code, detail=str(detail), **context)
        super().__init__(f"{code}: {detail}")


def require(ok, code, detail=""):
    if not ok:
        raise Failure(code, detail)


@dataclass(frozen=True)
class CompoundState:
    scene_id: str
    clean_digest: str
    xyz: np.ndarray
    point_attributes: dict
    stable_ids: tuple
    origin: np.ndarray  # uint8: 0 original, 1 ghost
    superpoint_state: np.ndarray
    alignment: np.ndarray
    frame: str = "raw"
    stage_history: tuple = ()

    def subset(self, indices):
        return replace(self, xyz=self.xyz[indices],
                       point_attributes={k:v[indices] for k,v in self.point_attributes.items()},
                       stable_ids=tuple(self.stable_ids[int(i)] for i in indices),
                       origin=self.origin[indices], superpoint_state=self.superpoint_state[indices])


def check_array(array, shape, dtype, key):
    require(isinstance(array,np.ndarray) and array.shape==shape, "INVALID_SHAPE", key)
    require(array.dtype.newbyteorder("=")==np.dtype(dtype), "INVALID_DTYPE", key)
    require(np.isfinite(array).all(), "NONFINITE", key)


def check_scene(scene):
    require(isinstance(scene,str) and re.fullmatch(r"(?:synthetic_[a-z0-9_-]{1,60}|scene[0-9]{4}_[0-9]{2})",scene),
            "INVALID_SCENE", scene)


def validate(state, empty_code="EMPTY_INPUT"):
    check_scene(state.scene_id)
    require(state.frame in ("raw","aligned"), "INVALID_FRAME")
    require(isinstance(state.xyz,np.ndarray) and state.xyz.ndim==2,"INVALID_SHAPE","coord")
    n=len(state.xyz)
    require(n>0,empty_code)
    check_array(state.xyz,(n,3),"f4" if state.frame=="raw" else "f8","coord")
    with np.errstate(over="ignore"):
        require(np.isfinite(np.ptp(state.xyz.astype(np.float64),axis=0)).all(),"INVALID_BBOX")
    check_array(state.alignment,(4,4),"f8","alignment")
    require(np.array_equal(state.alignment[3], [0,0,0,1]) and np.linalg.slogdet(state.alignment)[0] != 0,
            "INVALID_ALIGNMENT")
    attrs=state.point_attributes
    require(isinstance(attrs,dict) and set(FIELDS)<=attrs.keys(),"MISSING_ATTRIBUTE")
    for k,v in attrs.items():
        require(isinstance(k,str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*",k)
                and k not in ("coord","scene_id","retained_clean_point_indices","outlier_mask"),"INVALID_ATTRIBUTE",k)
        if k in ("color","normal"):
            check_array(v,(n,3),"f4",k)
        elif k in FIELDS:
            check_array(v,(n,),"i8",k)
        else:
            require(isinstance(v,np.ndarray) and v.ndim>0 and len(v)==n and v.dtype.kind in "biuf"
                    and v.dtype.itemsize<=8,"INVALID_ATTRIBUTE",k)
            require(np.isfinite(v).all(),"NONFINITE",k)
            if k=="point_object_ids":
                require(v.shape==(n,) and v.dtype.kind=="i","INVALID_ATTRIBUTE",k)
    check_array(state.origin,(n,),"u1","origin")
    require(len(state.stable_ids)==n and all(isinstance(i,str) for i in state.stable_ids)
            and len(set(state.stable_ids))==n,"INVALID_IDS")
    require(all((o==0 and ORIGINAL.fullmatch(i)) or (o==1 and GHOST.fullmatch(i))
                for i,o in zip(state.stable_ids,state.origin.tolist())), "INVALID_ORIGIN")
    check_array(state.superpoint_state,(n,),"i8","superpoint")
    require(np.all(state.superpoint_state>=0),"INVALID_SUPERPOINT")


def transform(xyz,matrix):
    h=np.ones((len(xyz),4),dtype=np.float64)
    h[:,:3]=xyz
    return (h @ matrix.T)[:,:3]


def make_clean(scene,xyz,attrs,groups,alignment,expected_digest=None):
    from .digest import array_digest
    n=len(xyz)
    state=CompoundState(scene,"",xyz.copy(),{k:v.copy() for k,v in attrs.items()},
                        tuple(f"orig:{i}" for i in range(n)),np.zeros(n,dtype="u1"),
                        groups.copy(),alignment.copy())
    digest=array_digest(state)
    require(expected_digest is None or expected_digest==digest,"CLEAN_HASH_MISMATCH")
    for a in [state.xyz,state.origin,state.superpoint_state,state.alignment,*state.point_attributes.values()]:
        a.flags.writeable=False
    return replace(state,clean_digest=digest)


def check_clean(state):
    from .digest import array_digest
    validate(state)
    require(state.frame=="raw" and not state.stage_history and not state.origin.any(), "NOT_CLEAN")
    # A caller may permute the rows with their IDs. Check against the original
    # unpermuted Clean anchor, then retain the caller's current order.
    ids=[int(i[5:]) for i in state.stable_ids]
    require(sorted(ids)==list(range(len(ids))),"INVALID_IDS")
    restored=state.subset(np.argsort(ids))
    require(array_digest(restored)==state.clean_digest,"CLEAN_HASH_MISMATCH")
