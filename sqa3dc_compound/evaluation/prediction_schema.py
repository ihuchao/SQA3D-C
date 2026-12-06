"""Strict identities; no model imports, no fuzzy QA mapping."""
import re
from functools import lru_cache
from .common import QA,TOY,V1,PROTOCOL,registry,check,lines,pinned,objhash,digest,read
from .singleton_reference import references

FAILURES=("no_prediction","invalid_prediction","missing_input","input_generation_failed","skipped_by_user")
CONTRACT={"qa_id","scene_id","setting_id","replicate","prediction"}
OPTIONAL={"model_id","inference_protocol_id","status","fixture_only","clean_array_sha256","protocol_id","config_sha256"}
LEGACY="sqa3dc_v1_historical"

def is_hash(x):
    return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None

@lru_cache(None)
def catalog(track):
    if track=="singleton":
        return references()
    if track=="clean":
        return {"clean":dict(config_sha256=objhash("clean"))}
    if track=="V1":
        from .common import PINS
        families=PINS["v1_parameters"]
        return {f+"__"+s:dict(config_sha256=objhash([LEGACY,f,s,v])) for f,levels in families.items() for s,v in levels.items()}
    return registry(track)

def protocol(track):
    return LEGACY if track=="V1" else PROTOCOL

def qa_index(root,fixture=False):
    name="toy_qa.jsonl" if fixture else "answers.jsonl"
    if not (root/name).is_file() and (root/"metadata").is_dir():
        root=root/"metadata"
    path=root/name
    if not fixture:
        pinned(path,QA/name)
    data={}
    for r in lines(path):
        q,s,v=r["question_id"],r["scene_id"],r["text"]
        check(isinstance(q,str) and q and isinstance(s,str) and s and q not in data
              and isinstance(v,list) and v and all(isinstance(x,str) for x in v),"BLOCKED_QA_MAPPING")
        check(not fixture or r.get("fixture_only") is True,"UNMARKED_FIXTURE")
        data[q]=(s,v)
    if not fixture:
        rows=list(lines(pinned(root/"questions.jsonl",QA/"questions.jsonl")))
        check(len(rows)==len(data)==3519 and len({s for s,v in data.values()})==67 and
              {r["question_id"]:(r["scene_id"],r["answers"]) for r in rows}==data,"BLOCKED_QA_MAPPING")
    check(data,"EMPTY_QA")
    return dict(sorted(data.items())),digest(path)

class Invalid(ValueError):
    def __init__(self,code,record_number,identity):
        self.record=dict(status="FAILED",code=code,record_number=record_number,
                         identity=identity,n_duplicate=int(code=="DUPLICATE"),failure_counts=dict.fromkeys(FAILURES,0))
        self.record["failure_counts"]["invalid_prediction"]=1
        super().__init__(f"{code}: record {record_number} {identity}")

def validate_row(r,n,qa,allowed,model,inference,fixture,proto):
    ident={k:r.get(k) for k in ("qa_id","scene_id","setting_id","replicate")}
    def need(condition,reason):
        if not condition:
            raise Invalid(reason,n,ident)
    need(CONTRACT<=r.keys()<=CONTRACT|OPTIONAL,"SCHEMA")
    q,s,k=r["qa_id"],r["scene_id"],r["setting_id"]
    need(isinstance(q,str) and q in qa,"UNKNOWN_QA")
    need(s==qa[q][0],"SCENE_MISMATCH")
    need(isinstance(k,str) and k in allowed,"UNKNOWN_OR_UNDECLARED_SETTING")
    need(type(r["replicate"]) is int and r["replicate"]==0,"INVALID_REPLICATE")
    need(r.get("model_id",model)==model and r.get("inference_protocol_id",inference)==inference,"MIXED_MODEL_OR_PROTOCOL")
    need(r.get("fixture_only",False) is fixture,"FIXTURE_MISMATCH")
    need(r.get("protocol_id",proto)==proto and r.get("config_sha256",allowed[k])==allowed[k],"CONFIG_MISMATCH")
    if "clean_array_sha256" in r:
        need(is_hash(r["clean_array_sha256"]),"INVALID_CLEAN_HASH")
    status=r.get("status","ok")
    need(status=="ok" or status in FAILURES,"INVALID_STATUS")
    need(isinstance(r["prediction"],str) if status=="ok" else r["prediction"] is None,"INVALID_PREDICTION")
    return q,s,k,status,ident
