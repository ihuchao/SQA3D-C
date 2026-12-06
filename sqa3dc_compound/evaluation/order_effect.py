from .analysis import validate,header
from .common import check,registry
from .bootstrap import paired

def pairs():
    v3=registry("V3")
    lookup={(tuple((m["family"],m["level"]) for m in r["members"]),tuple(r["execution_order"])):k for k,r in v3.items()}
    out={}
    for k,row in registry("V2").items():
        reverse=lookup[(tuple((m["family"],m["level"]) for m in row["members"]),tuple(reversed(row["execution_order"])))]
        check(v3[k]==row and v3[reverse]["members"]==row["members"],"INVALID_PAIR")
        out[k]=reverse
    check(len(out)==90 and len(set(out)|set(out.values()))==len(v3)==180,"INVALID_PAIR_COUNT")
    return out

def order(scores,*,fixture_only=False,bootstrap=False):
    validate(scores,"V3",fixture_only,True)
    selected=set(scores["setting_ids_sorted"])
    rows=[]
    for k,r in pairs().items():
        if not {k,r}&selected:
            continue
        check({k,r}<=selected,"INCOMPLETE_PAIR: "+k+" / "+r)
        a,b=scores["scores"][k],scores["scores"][r]
        row=dict(canonical=k,reverse=r,OrderDelta_EM_pp=a["em"]-b["em"],OrderDelta_EMR_pp=a["em_r"]-b["em_r"],
                 scores_AB={m:a[m] for m in ("em","em_r")},scores_BA={m:b[m] for m in ("em","em_r")})
        if bootstrap:
            row["bootstrap"]=paired([a["scene_cells"],b["scene_cells"]],[1,-1],fixture_only=fixture_only)
        rows.append(row)
    return dict(**header(scores),scope="all_pairs" if len(rows)==90 else "paired_subset",n_pairs=len(rows),order=rows)
