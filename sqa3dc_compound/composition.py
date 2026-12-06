"""One setting, one verified input. External adapter verifies real inputs."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from .registry import canonical, sha, parse_id, PROTOCOL
from .operators import STREAM, apply
from .state import Failure, require, check_clean, validate, transform
from .digest import array_digest, alignment_digest

REG=Path(__file__).resolve().parent/"registry"
LOCK="7f4d59e4212538b12a78d1a8bdf6d4f3d1d110a9f36c91dec22bb02b0e9ad6d7"
VERSION="phase2.1"


def read_setting(sid,track=None):
    require(track in (None,"V2","V3","V4"),"UNKNOWN_TRACK")
    try:
        expected=parse_id(sid)
    except (TypeError,ValueError) as e:
        raise Failure("INVALID_SETTING",str(e)) from e
    checks=(REG/"registry_checksums.sha256").read_bytes()
    require(sha(checks)==LOCK,"REGISTRY_CONFLICT")
    hashes={name:h for h,name in (line.split("  ") for line in checks.decode().splitlines())}
    for t in ([track] if track else ("V2","V3","V4")):
        name=f"settings_{t.lower()}.jsonl"
        data=(REG/name).read_bytes()
        require(sha(data)==hashes[name],"REGISTRY_CONFLICT",name)
        token=canonical(expected)
        for line in data.splitlines():
            if line==token:
                return json.loads(line)
    raise Failure("UNKNOWN_SETTING",sid)


def bbox(x):
    return [x.min(axis=0).tolist(),x.max(axis=0).tolist()]


def check_input(clean,replicate):
    require(type(replicate) is int and replicate>=0,"INVALID_REPLICATE")
    check_clean(clean)
    require(replicate==0,"INVALID_REPLICATE")


def compose(clean,setting_id,replicate=0,track=None):
    context=dict(setting_id=setting_id,scene_id=clean.scene_id,replicate=replicate,
                 stage_index=-1,family=None,level=None,input_array_digest=clean.clean_digest)
    history=[]
    try:
        check_input(clean,replicate)
        row=read_setting(setting_id,track)
        members={m["family"]:m for m in row["members"]}
        # Never expose aliases into the caller's arrays.
        current=clean.subset(np.arange(len(clean.xyz)))
        alignment=clean.alignment.copy()
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            current=replace(current,xyz=transform(current.xyz,alignment),alignment=alignment,frame="aligned")
            for i,f in enumerate(row["execution_order"]):
                m=members[f]
                context.update(stage_index=i,family=f,level=m["level"])
                before=array_digest(current)
                context["input_array_digest"]=before
                out,details=apply(current,m,replicate)
                validate(out,empty_code="EMPTY_OUTPUT")
                after=array_digest(out)
                ghosts=int(out.origin.sum())
                history.append(dict(**context,parameter=m["parameter"],value=m["value"],
                    input_count=len(current.xyz),output_count=len(out.xyz),
                    input_ghost_count=int(current.origin.sum()),
                    input_original_count=len(current.xyz)-int(current.origin.sum()),
                    original_retained_count=len(out.xyz)-ghosts,ghost_count=ghosts,
                    input_bbox=bbox(current.xyz),output_bbox=bbox(out.xyz),
                    stream_ids=[STREAM[f]] if f in STREAM else [],
                    input_groups=len(np.unique(current.superpoint_state)),output_groups=len(np.unique(out.superpoint_state)),
                    alignment_sha256=alignment_digest(out),output_array_digest=after,
                    frame="aligned",status="pass",details=details))
                current=out
            context.update(input_array_digest=after, stage_index=len(history),family="export",level=None)
            xyz=transform(current.xyz,np.linalg.inv(alignment)).astype(clean.xyz.dtype)
            final=replace(current,xyz=xyz,frame="raw",stage_history=tuple(history))
            validate(final)
            return final
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,OSError,np.linalg.LinAlgError) as err:
        exc=err if isinstance(err,Failure) else Failure("COMPOSITION_FAILED",str(err))
        exc.record.update(context,completed_stages=history)
        if exc is err:
            raise
        raise exc from err
