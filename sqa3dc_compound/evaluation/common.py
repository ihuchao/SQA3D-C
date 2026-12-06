"""Frozen roots and canonical evidence helpers (stdlib only)."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import tempfile
from sqa3dc_compound.registry import PROTOCOL, canonical, sha

ENGINE=Path(__file__).resolve().parents[1]
REG=ENGINE/"registry"
AUD=INDEX=CLEAN=QA=V1=PRED=Path("__explicit_root_required__")
CACHE=ENGINE/"cache/phase3_real_smoke"
TOY=ENGINE/"synthetic_fixture"
PINS=json.loads((ENGINE/"pins.json").read_bytes())
SCORING="sqa3dc_scoring_v1"
GEOMETRY="sqa3dc_geometry_metrics_v1"
NO_REAL="NO_REAL_COMPOUND_PREDICTIONS"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def objhash(obj):
    return sha(canonical(obj))


def unique(pairs):
    d={}
    for k,v in pairs:
        check(k not in d,"DUPLICATE_JSON_KEY: "+k)
        d[k]=v
    return d


def parse(data):
    return json.loads(data,object_pairs_hook=unique,parse_constant=lambda k:check(False,"INVALID_NUMBER: "+k))


def read(p):
    return parse(Path(p).read_bytes())


def lines(p):
    with Path(p).open(encoding="utf8") as f:
        for n,line in enumerate(f,1):
            try:
                obj=parse(line)
                check(isinstance(obj,dict),"expected JSON object")
                yield obj
            except ValueError as e:
                raise ValueError(f"line {n}: {e}") from e


def write(path,obj,*,jsonl=False):
    path=Path(path).resolve()
    check(not path.exists() and path.suffix==(".jsonl" if jsonl else ".json"),"INVALID_OUTPUT_PATH")
    data=(b"".join(canonical(r)+b"\n" for r in obj) if jsonl else
          (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(data)
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def pinned(p,original=None):
    name=(original or p).name
    check(digest(p)==PINS[name],"FROZEN_SHA: "+name)
    return p

INDEX=Path("index.json")
p3path=pinned

@lru_cache(None)
def registry(track):
    check(track in ("V2","V3","V4"),"INVALID_TRACK")
    rows=lines(pinned(REG/f"settings_{track.lower()}.jsonl"))
    return {r["setting_id"]:r for r in rows}


def selection(ids):
    ids=sorted(ids)
    check(len(ids)==len(set(ids)),"DUPLICATE_SETTING")
    return dict(setting_ids_sorted=ids,setting_ids_sha256=objhash(ids),n_settings_requested=len(ids))


def not_evaluated():
    return {t:dict(status="NOT_EVALUATED",reason=NO_REAL,em=None,em_r=None) for t in ("V2","V3","V4")}


