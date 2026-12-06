from .analysis import validate,compatible,header
from .common import registry,check
from .singleton_reference import ref_id
from .bootstrap import paired

def residual(clean,a,b,ab):
    la,lb,lab=clean-a,clean-b,clean-ab
    return dict(clean=clean,A=a,B=b,AB=ab,L_A=la,L_B=lb,L_AB=lab,I_AB=lab-(la+lb))

def interaction(scores,singleton_scores,clean_scores,*,fixture_only=False,bootstrap=False):
    for r,t in ((scores,"V2"),(singleton_scores,"singleton"),(clean_scores,"clean")):
        validate(r,t,fixture_only,True)
        compatible(scores,r)
    results={}
    for k in scores["setting_ids_sorted"]:
        a,b=map(ref_id,registry("V2")[k]["members"])
        check({a,b}<=singleton_scores["scores"].keys(),"MISSING_SINGLETON")
        vals=[clean_scores["scores"]["clean"],singleton_scores["scores"][a],singleton_scores["scores"][b],scores["scores"][k]]
        row=dict(ids=["clean",a,b,k],**{m:residual(*(v[m] for v in vals)) for m in ("em","em_r")})
        if bootstrap:
            row["bootstrap"]=paired([v["scene_cells"] for v in vals],[-1,1,1,-1],fixture_only=fixture_only)
        results[k]=row
    return dict(**header(scores,singleton_scores,clean_scores),contrast_unit="pp",interaction=results)
