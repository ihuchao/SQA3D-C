"""sqa3dc-array-1; see README for the byte grammar."""
import hashlib
import numpy as np
from .registry import canonical
from .state import FIELDS, validate


def block(data):
    return len(data).to_bytes(8,"little")+data


def feed(h,key,array):
    a=np.array(array,dtype=array.dtype.newbyteorder("<"),copy=True,order="C")
    if a.dtype.kind=="f":
        a[a==0]=0.0
    h.update(block(canonical([key,a.dtype.str,list(a.shape)])))
    h.update(block(a.tobytes(order="C")))


def alignment_digest(state):
    h=hashlib.sha256()
    feed(h,"alignment",state.alignment)
    return h.hexdigest()


def array_digest(state):
    validate(state)
    h=hashlib.sha256()
    h.update(block(canonical(["sqa3dc-array-1",state.scene_id,state.frame,alignment_digest(state)])))
    feed(h,"coord",state.xyz)
    attrs=state.point_attributes
    for k in (*FIELDS,*sorted(set(attrs)-set(FIELDS))):
        feed(h,"attr:"+k,attrs[k])
    feed(h,"superpoint",state.superpoint_state)
    feed(h,"origin",state.origin)
    h.update(block(canonical(["stable_ids","utf8",[len(state.stable_ids)]])))
    for i in state.stable_ids:
        h.update(block(i.encode("utf8")))
    return h.hexdigest()
