"""Unified release CLI. Activates dependencies only for the requested command."""
import argparse,json,os,sys
from pathlib import Path
from .registry import PROTOCOL,validate
REG=Path(__file__).resolve().parent/"registry"

def parser():
    p=argparse.ArgumentParser(description="Offline SQA3D-C benchmark")
    sub=p.add_subparsers(dest="command",required=True)
    v=sub.add_parser("registry").add_subparsers(dest="kind",required=True).add_parser("validate")
    v.add_argument("--registry",type=Path,default=REG)
    l=sub.add_parser("settings").add_subparsers(dest="kind",required=True).add_parser("list")
    group=l.add_mutually_exclusive_group(required=True)
    group.add_argument("--track",choices=("V1","V2","V3","V4"))
    group.add_argument("--preset")
    gen=sub.add_parser("generate")
    for f in ("dry-run","all","confirm-large-run"):
        gen.add_argument("--"+f,action="store_true")
    gen.add_argument("--cache-mode",choices=["off","write","reuse"],default="reuse")
    from .evaluation.cli import attach
    geom=attach(sub)
    for c in (gen,sub.add_parser("verify"),geom):
        for f in ("scene-id","setting-id"):
            c.add_argument("--"+f)
        for f in ("data-root","cache-root"):
            c.add_argument("--"+f,type=Path)
        c.add_argument("--track",choices=["V2","V3","V4"])
        c.add_argument("--replicate",type=int,choices=[0],default=0)
        c.add_argument("--protocol",choices=[PROTOCOL],default=PROTOCOL)
    v1=sub.add_parser("historical-score")
    for k in ("qa-root","predictions-dir","scorer","output"):
        v1.add_argument("--"+k,type=Path,required=True)
    return p

def run(a):
    from .evaluation import common as c
    from .evaluation.prediction_schema import catalog
    cmd=a.command
    if cmd=="registry":
        validate(a.registry)
        return dict(status="REGISTRY_VERIFIED")
    validate(REG)
    if cmd=="settings":
        ids=sorted(catalog(a.track)) if a.track else c.read(REG/"presets.json")[a.preset]["setting_ids"]
        print(*ids,sep="\n")
        return
    if cmd=="generate":
        if a.dry_run:
            c.check(a.track or a.setting_id,"TRACK_OR_SETTING_REQUIRED")
            settings=catalog(a.track) if a.track else {**catalog("V3"),**catalog("V4")}
            c.check(not a.setting_id or a.setting_id in settings,"UNKNOWN_SETTING")
            if a.scene_id:
                from .state import check_scene
                check_scene(a.scene_id)
            n=1 if a.setting_id else len(settings)
            ns=1 if a.scene_id else 67
            return dict(status="DRY_RUN",track=a.track,n_settings=n,n_scenes=ns,scene_settings=n*ns,
                        qa_settings=n*3519 if ns==67 else None,qa_per_full_setting=3519)
        if a.all or a.confirm_large_run:
            c.check(a.all and a.confirm_large_run,"DOUBLE_CONFIRMATION_REQUIRED")
            raise ValueError("BULK_GENERATION_DISABLED_IN_RC")
    if cmd in ("score","analyze","historical-score"):
        if not getattr(a, "fixture_only", False) and not (a.scorer or os.getenv("SQA3DC_SCORER")):
            raise ValueError("EXTERNAL_OFFICIAL_SCORER_REQUIRED: supply --scorer per DATA_ACCESS.md")
        if a.scorer:
            os.environ["SQA3DC_SCORER"]=str(a.scorer.resolve())
        if cmd=="historical-score":
            from .evaluation.official import historical
            r=historical(a.qa_root,a.predictions_dir)
            c.write(a.output,r)
            return dict(status=r["status"])
        if cmd=="analyze" and not a.fixture_only:
            c.check(a.qa_root and a.prediction_root,"EXTERNAL_ROOTS_REQUIRED")
            import importlib
            for name in ("analysis","bootstrap","scoring"):
                importlib.import_module(".evaluation."+name,__package__).QA=a.qa_root
            os.environ["SQA3DC_PREDICTION_ROOT"]=str(a.prediction_root)
        from .evaluation.cli import execute
        return dict(status=execute(a))
    if cmd=="diagnostics" and a.phase3_manifest:
        from .evaluation import geometry as g
        c.check(a.phase3_audit and a.clean_root and a.cache_root and not (a.setting_id or a.scene_id or a.track or a.data_root),"PHASE3_ROOTS_REQUIRED")
        g.AUD=a.phase3_audit
        rows,report=g.diagnostics(a.phase3_manifest,a.clean_root,a.cache_root)
        c.write(a.output,rows,jsonl=True)
        if a.report:c.write(a.report,report)
        return dict(status=report["status"])
    from .external import load
    from .cache import execute
    c.check(a.data_root and a.cache_root and a.setting_id and a.scene_id,"EXPLICIT_ROOTS_SCENE_SETTING_REQUIRED")
    c.check(not a.cache_root.resolve().is_relative_to(a.data_root.resolve()),"CACHE_INSIDE_DATA_ROOT")
    clean=load(a.data_root,a.scene_id)
    mode=getattr(a,"cache_mode","read" if cmd=="diagnostics" else "verify")
    state,m,action=execute(clean,a.setting_id,a.cache_root,mode,a.replicate,a.track)
    if cmd=="diagnostics":
        from .evaluation.geometry import metrics,physical
        row=dict(protocol_id=PROTOCOL,scene_id=a.scene_id,setting_id=a.setting_id,replicate=0,
                 geometry_metric_version=c.GEOMETRY,config_sha256=m["config_sha256"],clean_array_sha256=clean.clean_digest,
                 output_array_sha256=m["canonical_array_sha256"],frame="aligned_m",fixture_only=m["synthetic_only"],
                 stages=m["stages"],**metrics(physical(clean),physical(state),True))
        c.write(a.output,[row],jsonl=True)
        if a.report:c.write(a.report,dict(n_records=1,status=row["status"]))
    return dict(status="PASS",cache_action=action,canonical_array_sha256=m["canonical_array_sha256"],
                n_final=m["point_count_after"],synthetic_only=m["synthetic_only"])

def main():
    a=parser().parse_args()
    try:
        r=run(a)
        if r:
            print(json.dumps(r))
            if r["status"] in ("FAILED","INCOMPLETE"):sys.exit(2)
    except Exception as e:
        print(json.dumps(getattr(e,"record",dict(status="FAILED",reason=str(e)))),file=sys.stderr)
        sys.exit(1)

if __name__=="__main__":main()
