"""RC internal NPZ and optional public PTH/BIN; sealed directory published by atomic local rename."""
from pathlib import Path
import json
import os
import platform
import tempfile
import zipfile
import numpy as np

from .external import public
from .composition import VERSION, check_input, compose, read_setting
from .digest import array_digest, alignment_digest
from .fixture import pack, unpack
from .operators import STREAM
from .registry import PROTOCOL, canonical, sha
from .seed import payload
from .state import Failure, require

OUTPUT="cloud.npz"


def fingerprint():
    package=Path(__file__).parent
    code={p.relative_to(package).as_posix():sha(p.read_bytes()) for p in sorted(package.rglob("*.py"))}
    return dict(implementation_sha256=sha(canonical(code)),python=platform.python_version(),
                os=platform.platform(),cpu=os.environ.get("PROCESSOR_IDENTIFIER") or platform.machine(),
                numpy=np.__version__,bit_generator="PCG64")


def identity(clean,row,replicate):
    streams=[payload(clean.scene_id,m["family"],m["level"],replicate,STREAM[m["family"]])
             for m in row["members"] if m["family"] in STREAM]
    return dict(protocol_id=PROTOCOL,setting_id=row["setting_id"],scene_id=clean.scene_id,
                split=("synthetic" if clean.scene_id.startswith("synthetic_") else "test"),replicate=replicate,clean_array_sha256=clean.clean_digest,
                input_row_order_sha256=array_digest(clean),config_sha256=row["config_sha256"],
                operator_semantics_version=VERSION,environment=fingerprint(),
                alignment_sha256=alignment_digest(clean),seed_identity_sha256=sha(canonical(streams)),
                execution_order=row["execution_order"],point_count_before=len(clean.xyz))


def location(root,key):
    base=Path(root).resolve()
    dest=base/PROTOCOL/key["setting_id"]/key["scene_id"]/f"replicate-{key['replicate']}"
    require(dest.resolve()==dest and dest.resolve().is_relative_to(base),"UNSAFE_PATH")
    return dest


def info(state,key,stored=None,files=None):
    digest=array_digest(state)
    return dict(**key,canonical_array_sha256=digest,output_array_sha256=digest,
                output_file_sha256=stored,output_relative_path=OUTPUT if stored else None,
                point_count_after=len(state.xyz),stages=list(state.stage_history),
                status="pass",synthetic_only=key["split"]=="synthetic",public_files=files or {})


def load(path,key,row,*,sealed=True):
    require(path.is_dir(),"CACHE_MISSING")
    for name in ([OUTPUT,"manifest.json","COMPLETE"] if sealed else [OUTPUT,"manifest.json"]):
        p=path/name
        require(p.is_file() and p.resolve()==p,"CACHE_INCOMPLETE",name)
    raw=(path/"manifest.json").read_bytes()
    if sealed:
        require((path/"COMPLETE").read_bytes()==sha(raw).encode(),"CACHE_MANIFEST_HASH")
    m=json.loads(raw)
    require(all(canonical(m[k])==canonical(v) for k,v in key.items()),"CACHE_IDENTITY_MISMATCH")
    stored=sha((path/OUTPUT).read_bytes())
    require(m["output_file_sha256"]==stored,"CACHE_FILE_HASH")
    state=unpack(path/OUTPUT,key["scene_id"],key["clean_array_sha256"],m["stages"])
    require(alignment_digest(state)==key["alignment_sha256"],"CACHE_ALIGNMENT")
    require(raw==canonical(info(state,key,stored,public(path,state))),"CACHE_CONTENT_MISMATCH")
    members={r["family"]:r for r in row["members"]}
    require(len(state.stage_history)==row["k"],"CACHE_STAGES")
    count,previous=key["point_count_before"],None
    for idx,(f,step) in enumerate(zip(row["execution_order"],state.stage_history)):
        require(all(step[k]==key[k] for k in ("setting_id","scene_id","replicate","alignment_sha256"))
                and all(step[k]==v for k,v in members[f].items()) and step["stage_index"]==idx
                and step["status"]=="pass" and step["input_count"]==count
                and (idx==0 or step["input_array_digest"]==previous),"CACHE_STAGES")
        count,previous=step["output_count"],step["output_array_digest"]
    require(count==len(state.xyz),"CACHE_STAGES")
    return state,m


def publish(path,key,row,state):
    path.parent.mkdir(parents=True,exist_ok=True)
    # A process killed mid-write may leave an orphaned .pending directory.
    # Readers resolve only the exact replicate directory.
    with tempfile.TemporaryDirectory(dir=path.parent,prefix=".pending-") as base:
        temp=Path(base)/"item"
        temp.mkdir()
        pack(temp/OUTPUT,state)
        data=canonical(info(state,key,sha((temp/OUTPUT).read_bytes()),public(temp,state,True)))
        (temp/"manifest.json").write_bytes(data)
        load(temp,key,row,sealed=False)
        (temp/"COMPLETE").write_bytes(sha(data).encode())
        require(not path.exists(),"CACHE_EXISTS")
        temp.rename(path)


def execute(clean,setting_id,cache_root=None,mode="off",replicate=0,track=None):
    """Reuse verifies an existing entry, builds on miss. Verify also replays from Clean."""
    try:
        require(mode in ("off","reuse","write","verify","read"),"INVALID_CACHE_MODE")
        check_input(clean,replicate)
        row=read_setting(setting_id,track)
        key=identity(clean,row,replicate)
        if mode=="off":
            state=compose(clean,setting_id,replicate,track)
            return state,info(state,key),"off"
        require(cache_root is not None,"CACHE_ROOT_REQUIRED")
        path=location(cache_root,key)
        if mode in ("verify","read") or (path.exists() and mode=="reuse"):
            state,m=load(path,key,row)
            if mode=="verify":
                expected=compose(clean,setting_id,replicate,track)
                require(info(expected,key,m["output_file_sha256"],m["public_files"])==m,"CACHE_REPLAY_MISMATCH")
            return state,m,"verified" if mode=="verify" else "reused"
        require(not path.exists(),"CACHE_EXISTS")
        state=compose(clean,setting_id,replicate,track)
        publish(path,key,row,state)
        restored,m=load(path,key,row)
        return restored,m,"written"
    except (OSError,ValueError,KeyError,TypeError,IndexError,ArithmeticError,EOFError,zipfile.BadZipFile) as err:
        exc=err if isinstance(err,Failure) else Failure("CACHE_ERROR",str(err))
        if "stage_index" not in exc.record:
            exc.record.update(setting_id=setting_id,scene_id=clean.scene_id,replicate=replicate,
                              input_array_digest=clean.clean_digest,stage_index=-1,family=None,level=None)
        if exc is err:
            raise
        raise exc from err
