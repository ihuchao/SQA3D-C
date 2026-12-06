"""Aligned-space adapters. Each mask indexes the immediate input only."""
from dataclasses import replace
import math
import numpy as np
from .seed import raw_key, normal3, uniform3
from .state import require

STREAM = dict(den="density_select",jit="jitter_xyz",gho="ghost_position",crp="crop_placement")


def apply(state, member, replicate):
    family,level,value=member["family"],member["level"],member["value"]
    x=state.xyz
    n=len(x)
    details={}
    require(state.frame=="aligned","INVALID_FRAME")
    if family in STREAM:
        base=(state.scene_id,family,level,replicate,STREAM[family])
    if family in ("den","crp"):
        def rank(i):
            sid=state.stable_ids[i]
            return raw_key(*base,sid),sid.encode("utf8")
        if family=="den":
            indices=sorted(sorted(range(n),key=rank)[:math.floor(n*value)])
        else:
            j=min(range(n),key=rank)
            lo,hi=x.min(axis=0),x.max(axis=0)
            half=(hi-lo)*value/2.
            lower,upper=np.maximum(lo,x[j]-half),np.minimum(hi,x[j]+half)
            indices=np.flatnonzero(np.all((x>=lower)&(x<=upper),axis=1))
            details=dict(center_id=state.stable_ids[j],center=x[j].tolist(),
                         window=[lower.tolist(),upper.tolist()])
        out=state.subset(indices)
    elif family=="res":
        out=replace(state,xyz=value*np.round(x/value))
    elif family=="jit":
        field=np.array([normal3(*base,i) for i in state.stable_ids])
        out=replace(state,xyz=x+field*value)
    elif family=="gho":
        count=math.floor(value*n)
        lo,hi=x.min(axis=0),x.max(axis=0)
        mid,half=(lo+hi)/2.,(hi-lo)*1.05/2.
        lower,upper=mid-half,mid+half
        ids=tuple(f"ghost:gho:{level}:{i}" for i in range(count))
        field=np.array([uniform3(*base,i) for i in ids]).reshape(count,3)
        new=lower+field*(upper-lower)
        attrs={}
        for k,v in state.point_attributes.items():
            extension=np.full((count,*v.shape[1:]),-1 if k=="point_object_ids" else 0,dtype=v.dtype)
            attrs[k]=np.concatenate((v,extension))
        voxels=np.floor(new/.25).astype(np.int64)
        unique,inv=np.unique(voxels,axis=0,return_inverse=True)
        old=state.superpoint_state
        require(int(old.max())+len(unique)<=np.iinfo(np.int64).max,"SUPERPOINT_OVERFLOW")
        sp=np.concatenate((old,inv.ravel().astype(np.int64)+int(old.max())+1))
        out=replace(state,xyz=np.concatenate((x,new)),point_attributes=attrs,
                    origin=np.concatenate((state.origin,np.ones(count,dtype="u1"))),
                    stable_ids=state.stable_ids+ids,superpoint_state=sp)
        details=dict(expanded_bbox=[lower.tolist(),upper.tolist()],appended=count,
                     ghost_voxel_size=.25,ghost_groups=len(unique))
    else:
        raise ValueError(f"Unknown family {family}")
    _,groups=np.unique(out.superpoint_state,return_inverse=True)
    return replace(out,superpoint_state=groups.astype(np.int64)),details
