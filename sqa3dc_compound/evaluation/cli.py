import argparse
import json
import sys
from pathlib import Path
from .common import write,read,check,REG,pinned
from .prediction_schema import Invalid

def attach(sub):
    s=sub.add_parser("score")
    s.add_argument("--track",required=True,choices=["V1","V2","V3","V4","singleton","clean"])
    for k in ("predictions","qa-root"):
        s.add_argument("--"+k,type=Path,required=True)
    for k in ("model-id","inference-protocol-id"):
        s.add_argument("--"+k,required=True)
    sel=s.add_mutually_exclusive_group()
    sel.add_argument("--setting-id",action="append")
    sel.add_argument("--preset")
    sel.add_argument("--setting-ids",type=Path,help="JSON array of exact setting IDs")
    for flag in ("fixture-only","diagnostics-only","include-clean"):
        s.add_argument("--"+flag,action="store_true")
    g=sub.add_parser("diagnostics").add_subparsers(dest="kind",required=True).add_parser("geometry")
    for k in ("phase3-manifest","clean-root","phase3-audit"):
        g.add_argument("--"+k,type=Path)
    g.add_argument("--report",type=Path)
    analysis=sub.add_parser("analyze").add_subparsers(dest="kind",required=True)
    commands=[s,g]
    for name in ("interaction","order","higher-order"):
        cmd=analysis.add_parser(name)
        cmd.add_argument("--scores",type=Path,required=True)
        cmd.add_argument("--fixture-only",action="store_true")
        if name!="higher-order":
            cmd.add_argument("--bootstrap",action="store_true")
        if name=="interaction":
            cmd.add_argument("--singleton-scores",type=Path,required=True)
            cmd.add_argument("--clean-scores",type=Path,required=True)
        cmd.add_argument("--qa-root",type=Path)
        cmd.add_argument("--prediction-root",type=Path)
        commands.append(cmd)
    for c in commands:
        c.add_argument("--output",type=Path,required=True)
    for c in commands:
        if c is not g:c.add_argument("--scorer",type=Path)
    return g

def execute(a):
    if a.command=="score":
        from .scoring import score_file
        ids=a.setting_id
        if a.setting_ids is not None:
            ids=read(a.setting_ids)
            check(isinstance(ids,list),"INVALID_SELECTION")
        if a.preset:
            ids=read(pinned(REG/"presets.json"))[a.preset]["setting_ids"]
        r=score_file(a.predictions,a.track,a.model_id,a.inference_protocol_id,a.qa_root,ids=ids,
                     fixture_only=a.fixture_only,diagnostics_only=a.diagnostics_only,include_clean=a.include_clean)
    else:
        from .interaction import interaction
        from .order_effect import order
        from .higher_order import higher_order
        scores=read(a.scores)
        kw=dict(fixture_only=a.fixture_only)
        if a.kind=="interaction":
            r=interaction(scores,read(a.singleton_scores),read(a.clean_scores),bootstrap=a.bootstrap,**kw)
        elif a.kind=="order":
            r=order(scores,bootstrap=a.bootstrap,**kw)
        else:
            r=higher_order(scores,**kw)
    write(a.output,r)
    return r["status"]

