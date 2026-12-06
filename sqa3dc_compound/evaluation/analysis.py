from .official import scorer_digest
"""Validate a complete score report before using any of its sufficient statistics."""
from collections import Counter
from .common import QA,TOY,V1,PROTOCOL,SCORING,check,digest,pinned,objhash,selection
from .prediction_schema import catalog,is_hash,qa_index,FAILURES
from .scoring import counts,mean,summary_name,verify_source

def validate(r,track,fixture=False,paired=False):
    check(r["report_sha256"]==objhash({k:v for k,v in r.items() if k!="report_sha256"}),"SCORE_REPORT_DIGEST")
    check(r["status"]=="COMPLETE" and r["track"]==track and r["protocol_id"]==PROTOCOL
          and r["scoring_protocol_version"]==SCORING and type(r["replicate"]) is int and r["replicate"]==0
          and r["unit"]=="percent","INVALID_SCORE_REPORT")
    check(r["fixture_only"] is fixture,"FIXTURE_NOT_FORMAL")
    p=r["provenance"]
    check(p["kind"]==("fixture" if fixture else "external_predictions") and is_hash(r["source_digest"])
          and (fixture or is_hash(p["prediction_file_sha256"]))
          and p["scorer_sha256"]==scorer_digest(fixture),"MISSING_PROVENANCE")
    check(all(isinstance(r[k],str) and r[k].strip() for k in ("model_id","inference_protocol_id")),"INVALID_MODEL")
    scenes=r["scene_ids_sorted"]
    ns=r["scene_counts"]
    check(scenes==sorted(ns) and r["n_scenes"]==len(scenes) and len(scenes)>0 and
          all(type(n) is int and n>0 for n in ns.values()) and sum(ns.values())==r["n_qa_per_setting"],"INVALID_SCENE_COVERAGE")
    if not fixture:
        qa,h=qa_index(QA)
        check(h==r["qa_file_sha256"] and ns==Counter(s for s,v in qa.values())
              and r["qa_mapping_sha256"]==objhash([(q,s) for q,(s,_) in qa.items()]),"QA_MAPPING")
    ids=r["setting_ids_sorted"]
    check(ids and all(r[k]==v for k,v in selection(ids).items()),"INVALID_SELECTION")
    configs={k:catalog(track)[k]["config_sha256"] for k in ids}
    if r["clean_control"]:
        configs["clean"]=catalog("clean")["clean"]["config_sha256"]
    check(set(configs)==set(r["scores"]) and r["config_sha256"]==configs and r["config_digest"]==objhash(configs),"INVALID_CONFIG")
    expected=len(configs)*sum(ns.values())
    check(r["n_settings_complete"]==len(ids) and r["n_records_expected"]==r["n_records_present"]==r["n_valid"]==expected
          and r["n_missing"]==r["n_duplicate"]==0 and not r["missing"] and r["failure_counts"]==dict.fromkeys(FAILURES,0),"INCOMPLETE")
    for val in r["scores"].values():
        cells=val["scene_cells"]
        check(set(cells)==set(ns),"INCOMPLETE_SCENES")
        for s,(n,a,b) in cells.items():
            check(all(type(i) is int for i in (n,a,b)) and n==ns[s] and 0<=a<=b<=n,"INVALID_COUNTS")
        check(all(val[k]==v for k,v in counts(cells).items()),"SCORE_MISMATCH")
    check(r[summary_name(track,ids,fixture)]==mean(r["scores"],ids),"MEAN_MISMATCH")
    if paired:
        check(set(p["clean_array_sha256"])==set(ns) and all(is_hash(h) for h in p["clean_array_sha256"].values())
              and all(p["pairing_attested"].get(k) is True for k in ids),"PAIR_PROVENANCE_REQUIRED")
    if not fixture:
        verify_source(r)

def compatible(a,b):
    for k in ("model_id","inference_protocol_id","fixture_only","protocol_id","replicate","scene_counts",
              "qa_mapping_sha256","qa_file_sha256","scoring_protocol_version"):
        check(a[k]==b[k],"PAIR_MISMATCH: "+k)
    check(a["provenance"]["clean_array_sha256"]==b["provenance"]["clean_array_sha256"],"CLEAN_HASH_MISMATCH")

def header(r,*others):
    fields=("protocol_id","scoring_protocol_version","fixture_only","track","model_id","inference_protocol_id",
            "replicate","scene_ids_sorted","n_scenes","n_qa_per_setting","n_records_expected","n_records_present",
            "n_missing","n_duplicate","n_settings_complete","config_digest","source_digest","qa_mapping_sha256")
    return dict(**{k:r[k] for k in fields},**selection(r["setting_ids_sorted"]),
                status="FIXTURE_ONLY" if r["fixture_only"] else "COMPLETE",
                provenance={v["track"]:dict(report_sha256=v["report_sha256"],source_digest=v["source_digest"],
                                            config_digest=v["config_digest"],**v["provenance"]) for v in (r,*others)})
