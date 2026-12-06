"""Analysis-only identities. This module does not extend the registry."""
from functools import lru_cache
from .common import REG, PROTOCOL, pinned, read, check, objhash, AUD, p3path

def ref_id(m):
    return f"r1__{m['family']}{m['level']}__compound-v1"

@lru_cache(None)
def references():
    out={}
    for f,meta in read(pinned(REG/"operators.json"))["operators"].items():
        for i,value in enumerate(meta["values"],1):
            m=dict(family=f,level=i,value=value,parameter=meta["parameter"])
            row=dict(reference_id=ref_id(m),members=[m],replicate=0,protocol_id=PROTOCOL,master_seed=20260628)
            out[ref_id(m)]=dict(**row,config_sha256=objhash(row))
    return out

def singleton(clean,reference_id,*,verified_clean_digest,replicate=0,protocol_id=PROTOCOL):
    from dataclasses import replace
    import numpy as np
    from sqa3dc_compound.operators import apply
    from sqa3dc_compound.state import check_clean,validate,transform
    from sqa3dc_compound.digest import array_digest
    check(type(replicate) is int and replicate==0 and protocol_id==PROTOCOL,"INVALID_REFERENCE")
    check_clean(clean)
    check(clean.clean_digest==verified_clean_digest==array_digest(clean),"CLEAN_MISMATCH")
    if not clean.scene_id.startswith("synthetic_"):
        from .common import PINS
        key=objhash(clean.scene_id)
        check(key not in PINS["known"] or PINS["known"][key]==verified_clean_digest,"CLEAN_MISMATCH")
    m=references()[reference_id]["members"][0]
    s=replace(clean.subset(np.arange(len(clean.xyz))),xyz=transform(clean.xyz,clean.alignment),
              alignment=clean.alignment.copy(),frame="aligned")
    t,details=apply(s,m,0)
    validate(t,empty_code="EMPTY_OUTPUT")
    step=dict(reference_id=reference_id,protocol_id=protocol_id,scene_id=s.scene_id,replicate=0,**m,
              input_array_digest=array_digest(s),output_array_digest=array_digest(t),details=details)
    result=replace(t,xyz=transform(t.xyz,np.linalg.inv(clean.alignment)).astype(clean.xyz.dtype),
                   frame="raw",stage_history=(step,))
    validate(result)
    return result
