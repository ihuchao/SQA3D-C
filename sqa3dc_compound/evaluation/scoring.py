"""Official first-reference scoring. Reports contain counts, never QA text."""
from array import array
from collections import Counter
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys
import types
from .common import (QA,TOY,V1,PRED,SCORING,AUD,canonical,p3path,check,lines,pinned,digest,read,selection,objhash)
from .prediction_schema import (FAILURES,catalog,protocol,qa_index,validate_row,Invalid)

from .official import official,scorer_digest
from .common import PINS

def counts(cells):
    n=sum(r[0] for r in cells.values())
    return dict(n=n,em=100*(sum(r[1] for r in cells.values())/n) if n else None,
                em_r=100*(sum(r[2] for r in cells.values())/n) if n else None)

def mean(scores,ids):
    return {m:sum(scores[k][m] for k in ids)/len(ids) for m in ("em","em_r")}

def summary_name(track,ids,fixture):
    full=set(ids)==set(catalog(track))
    name=("Mean-"+str(len(ids))) if full and track.startswith("V") else (
        "clean_score" if track=="clean" else "reference_mean" if track=="singleton" else "subset_mean")
    return ("fixture_"+name if fixture else name)

def transitions(a,b):
    # Codes 1,2,3 encode both wrong, refined only, exact+refined.
    def table(threshold):
        d=Counter((x>=threshold,y>=threshold) for x,y in zip(a,b))
        return dict(correct_to_wrong=d[True,False],wrong_to_correct=d[False,True],
                    unchanged_correct=d[True,True],unchanged_wrong=d[False,False])
    return dict(em=table(3),em_r=table(2))

def seal(r):
    r["report_sha256"]=objhash({k:v for k,v in r.items() if k!="report_sha256"})
    return r

def score(rows,track,model_id,inference_protocol_id,qa_root=QA,*,ids=None,fixture_only=False,
          diagnostics_only=False,include_clean=False,file_digest=None):
    check(all(isinstance(s,str) and s.strip()==s and s for s in (model_id,inference_protocol_id)),"MODEL_METADATA_REQUIRED")
    settings=catalog(track)
    ids=sorted(settings if ids is None else ids)
    check(ids and set(ids)<=settings.keys(),"INVALID_SELECTION")
    chosen=selection(ids)
    configs={k:settings[k]["config_sha256"] for k in ids}
    if include_clean or (track=="V1" and set(ids)==set(settings)):
        configs.update(clean=catalog("clean")["clean"]["config_sha256"])
    qa,qa_hash=qa_index(qa_root,fixture_only)
    n=len(qa)
    qi={q:i for i,q in enumerate(qa)}
    scenes=sorted({s for s,v in qa.values()})
    mapping=objhash([(q,s) for q,(s,_) in qa.items()])
    scorer=official(fixture_only)
    norm=lru_cache(maxsize=8192)(scorer.clean_answer)
    gold={q:norm(v[0]) for q,(s,v) in qa.items()}
    status={k:bytearray(n) for k in configs}
    texts={k:array("I",[0])*n for k in configs} if "clean" in configs else {}
    vocabulary={}
    clean_ids={}
    known=PINS["known"] if not fixture_only else {}
    failures=dict.fromkeys(FAILURES,0)
    attested={k:True for k in configs}
    seen=0
    h=hashlib.sha256()
    for seen,r in enumerate(rows,1):
        q,s,k,state,ident=validate_row(r,seen,qa,configs,model_id,inference_protocol_id,fixture_only,protocol(track))
        j=qi[q]
        if status[k][j]:
            raise Invalid("DUPLICATE",seen,ident)
        h.update(canonical(r)+b"\n")
        anchor=r.get("clean_array_sha256")
        if anchor:
            check(clean_ids.setdefault(s,anchor)==anchor and (objhash(s) not in known or known[objhash(s)]==anchor),"CLEAN_HASH_MISMATCH")
        attested[k] &= anchor is not None and r.get("protocol_id")==protocol(track)
        if state!="ok":
            failures[state]+=1
            status[k][j]=4
            continue
        normalized=norm(r["prediction"])
        em,emr=scorer.answer_match(normalized,[gold[q]])
        status[k][j]=1+em+emr
        if texts:
            texts[k][j]=vocabulary.setdefault(normalized,len(vocabulary))
    expected=len(configs)*n
    failures["no_prediction"]+=expected-seen
    missing={}
    scores={}
    for k,codes in status.items():
        ids_missing=[q for q,j in qi.items() if codes[j] in (0,4)]
        if ids_missing:
            missing[k]=dict(count=len(ids_missing),qa_ids_sha256=objhash(ids_missing),first_ids=ids_missing[:10])
        cells={s:[0,0,0] for s in scenes}
        for (s,_),v in zip(qa.values(),codes):
            if 0<v<4:
                a=cells[s]
                a[0]+=1
                a[1]+=int(v==3)
                a[2]+=int(v>=2)
        if not ids_missing or diagnostics_only:
            scores[k]=dict(**counts(cells),scene_cells=cells)
    source=h.hexdigest()
    valid=expected-sum(failures.values())
    report=dict(protocol_id=protocol(track),scoring_protocol_version=SCORING,track=track,fixture_only=fixture_only,
                model_id=model_id,inference_protocol_id=inference_protocol_id,replicate=0,**chosen,
                scene_ids_sorted=scenes,n_scenes=len(scenes),n_qa_per_setting=n,scene_counts=dict(Counter(s for s,v in qa.values())),
                n_settings_complete=len(set(ids)-missing.keys()),clean_control="clean" in configs and track!="clean",
                n_records_expected=expected,n_records_present=seen,n_valid=valid,n_missing=expected-valid,n_duplicate=0,
                failure_counts=failures,failure_unit="qa-setting",missing=missing,source_digest=source,
                config_digest=objhash(configs),config_sha256=configs,qa_mapping_sha256=mapping,qa_file_sha256=qa_hash,
                provenance=dict(kind="fixture" if fixture_only else "external_predictions",prediction_file_sha256=file_digest,
                                scorer_sha256=scorer_digest(fixture_only),clean_array_sha256=clean_ids,
                                pairing_attested=attested),unit="percent")
    if diagnostics_only or missing:
        report.update(status="NOT_COMPARABLE" if diagnostics_only else "INCOMPLETE",coverage=valid/expected)
        if diagnostics_only:
            report["descriptive_only"]=scores
        return seal(report)
    report.update(status="COMPLETE",scores=scores)
    report[summary_name(track,ids,fixture_only)]=mean(scores,ids)
    if track=="V1" and set(ids)==set(settings):
        # Preserve V1 arithmetic order: average fractions before converting to percent.
        report[summary_name(track,ids,fixture_only)]={
            m:100*(sum(sum(c[j] for c in scores[k]["scene_cells"].values())/n
                       for k in scorer.SETTINGS)/len(ids)) for j,m in enumerate(("em","em_r"),1)}
    if report["clean_control"]:
        diagnostics={}
        for k in ids:
            a,b=scores["clean"],scores[k]
            diagnostics[k]=dict(loss_EM_pp=a["em"]-b["em"],loss_EMR_pp=a["em_r"]-b["em_r"],
                answer_change_rate=sum(x!=y for x,y in zip(texts["clean"],texts[k]))/n,
                transitions=transitions(status["clean"],status[k]))
        report["clean_diagnostics"]=diagnostics
    return seal(report)

def score_file(path,*args,**kwargs):
    before=digest(path)
    result=score(lines(path),*args,**kwargs,file_digest=before)
    check(before==digest(path),"PREDICTIONS_CHANGED")
    result["provenance"]["prediction_basename"]=Path(path).name
    return seal(result)

def verify_source(report,prediction_root=None):
    p=report["provenance"]
    root=Path(prediction_root or os.environ.get("SQA3DC_PREDICTION_ROOT",".")).resolve()
    name=p["prediction_basename"]
    check(name and Path(name).name==name and (root/name).resolve().parent==root,"INVALID_SOURCE_PATH")
    check(digest(root/name)==p["prediction_file_sha256"],"PREDICTION_SOURCE_MISMATCH")
    replay=score_file(root/name,report["track"],report["model_id"],report["inference_protocol_id"],
                      TOY if report["fixture_only"] else QA,ids=report["setting_ids_sorted"],
                      fixture_only=report["fixture_only"],include_clean=report["clean_control"])
    check(replay==report,"PREDICTION_SOURCE_MISMATCH")

