"""Public regression checks adapted from the project-owned Phase 5 synthetic probes."""
import json, hashlib, os, sys, shutil, tempfile, subprocess, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from sqa3dc_compound import seed,cache
from sqa3dc_compound.evaluation import common,geometry as geo
from sqa3dc_compound.evaluation.prediction_schema import catalog
from sqa3dc_compound.evaluation.singleton_reference import references,singleton
from sqa3dc_compound.evaluation.order_effect import pairs
from sqa3dc_compound.evaluation.scoring import score,score_file
from sqa3dc_compound.registry import validate,canonical,sha,PROTOCOL
from sqa3dc_compound.composition import compose,read_setting
from sqa3dc_compound.external import load
from sqa3dc_compound.digest import array_digest

TREE=common.ENGINE
K="c2__den1-jit3__o-den-jit"
R="c2__den1-jit3__o-jit-den"
S="synthetic_rc"
FX=TREE/"synthetic_fixture"
D=TREE/"demo"
read=common.read
def error(fn,code=None):
    try:fn()
    except (ValueError,OSError,KeyError) as e:
        if code:assert code in str(e),str(e)
        return str(e)[:80]
    raise AssertionError("accepted invalid input")
def signature(s):
    def h(b):return hashlib.sha256(b).hexdigest()
    fields={k:dict(shape=list(a.shape),dtype=a.dtype.str,sha256=h(a.tobytes())) for k,a in
            dict(xyz=s.xyz,**s.point_attributes,sp=s.superpoint_state,origin=s.origin,alignment=s.alignment).items()}
    return dict(frame=s.frame,scene_id=s.scene_id,clean=s.clean_digest,fields=fields,
                stable_ids_sha256=h("\n".join(s.stable_ids).encode()),r3=array_digest(s))


def registry():
    from collections import Counter
    validate(TREE/"registry")
    tracks=[catalog(t) for t in ["V1","V2","V3","V4"]]
    assert list(map(len,tracks))==[15,90,180,1008]
    v1,v2,v3,v4=tracks
    assert set(v3)&set(v4)==set(v2) and len(set(v3)|set(v4))==1098 and len(pairs())==90
    assert all(v2[k]==v3[k]==v4[k] for k in v2)
    layer=Counter(x["k"] for x in v4.values())
    assert layer=={2:90,3:270,4:405,5:243}
    for k,r in (v4|v3).items():
        no={k:v for k,v in r.items() if k!="config_sha256"}
        assert sha(canonical(no))==r["config_sha256"] and r["master_seed"]==20260628 and r["protocol_id"]==PROTOCOL
    vectors=read(FX/"seed_vectors.json")["vectors"]
    for r in vectors:
        i=r["identity"]
        assert str(seed.compound_seed(*i))==r["seed"] and str(seed.raw_key(*i))==r["raw"]
        assert seed.normal3(*i).tolist()==r["normal"] and seed.uniform3(*i).tolist()==r["uniform"]
    c=load(FX,S)
    for rid,row in references().items():
        m,=row["members"]
        t=singleton(c,rid,verified_clean_digest=c.clean_digest)
        k=next(k for k,q in v3.items() if m in q["members"] and q["execution_order"][0]==m["family"] and q["execution_order"][1] in ("jit","res"))
        assert t.stage_history[0]["output_array_digest"]==compose(c,k).stage_history[0]["output_array_digest"]
    assert len(references())==15
    return dict(counts=list(map(len,tracks)),unique=1098,pairs=90,layer=layer,vectors=len(vectors),singleton=15)

def toy():
    c=load(FX,S)
    assert read(FX/(S+".json"))["synthetic_only"]
    r=list(common.lines(D/"geometry.jsonl"))[0]
    expected=compose(c,K)
    assert r["n_clean"]==64 and r["n_final"]==32 and array_digest(expected)==r["output_array_sha256"]
    assert all(r[k]==v for k,v in geo.metrics(geo.physical(c),geo.physical(expected),True).items())
    ident=[]
    with patch.object(cache,"compose",side_effect=AssertionError("reuse regenerated")):
        for track in ("V2","V3","V4"):
            state,m,action=cache.execute(c,K,D/"cache","reuse",track=track)
            assert action=="reused" and m["synthetic_only"] and signature(state)==signature(expected)
            ident.append(str(cache.location(D/"cache",m)))
    assert len(set(ident))==1
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        a,m,_=cache.execute(c,K,tmp,"write")
        b,n,_=cache.execute(c,R,tmp,"write")
        assert cache.location(tmp,m)!=cache.location(tmp,n) and m["config_sha256"]!=n["config_sha256"]
        assert signature(a)==signature(b)==signature(expected)
    i=read(D/"interaction.json")
    delta=read(D/"order.json")
    layers=read(D/"layers.json")
    assert i["fixture_only"] and delta["fixture_only"] and layers["fixture_only"]
    assert i["interaction"][K]["em"]["I_AB"]==5 and delta["order"][0]["OrderDelta_EM_pp"]==-5
    assert layers["per_k"]["2"]["fixture_subset_mean_k"]["em"]==60
    return dict(n=32,fixture_only=True,r3=array_digest(expected),interaction=5,order=-5,shared=True)


def faults():
    cases=[]
    c=load(FX,S)
    d=D/"cache"
    dest=cache.location(d,dict(scene_id=S,setting_id=K,replicate=0))
    error(lambda:cache.execute(c,K,d,"write"),"CACHE_EXISTS")
    cases.append("overwrite")
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        root=Path(temp)
        p=shutil.copytree(dest,root/dest.relative_to(d))
        manifest=p/"manifest.json"
        seal=p/"COMPLETE"
        def reject(name):
            error(lambda:cache.execute(c,K,root,"reuse"))
            cases.append(name)
        seal.unlink()
        reject("missing seal")
        m=read(manifest)
        for key in ("clean_array_sha256","config_sha256","protocol_id","scene_id","setting_id","replicate","environment","canonical_array_sha256"):
            raw=canonical(dict(m,**{key:"wrong"}))
            manifest.write_bytes(raw);seal.write_bytes(sha(raw).encode())
            reject(key)
        manifest.write_text("{");seal.write_bytes(sha(b"{").encode())
        reject("invalid manifest json")
        for name in ("manifest.json","COMPLETE"):shutil.copyfile(dest/name,p/name)
        reverse=cache.location(root,dict(scene_id=S,setting_id=R,replicate=0))
        shutil.copytree(p,reverse)
        error(lambda:cache.execute(c,R,root,"reuse"),"CACHE_IDENTITY_MISMATCH")
        cases.append("reverse")
        (p/"cloud.npz").write_bytes(b"bad")
        reject("corrupt cloud")
        shutil.copytree(FX,root/"fx")
        (root/"fx"/(S+".npz")).write_bytes(b"truncated")
        error(lambda:load(root/"fx",S),"CLEAN_HASH_MISMATCH")
        cases.append("clean source")
    rows=list(common.lines(FX/"toy_predictions.jsonl"))
    run=lambda data: score(data,"V2","toy","toy",FX,ids=[K],fixture_only=True)
    error(lambda:run(rows*2),"DUPLICATE")
    cases.append("duplicate QA")
    for k,v in [("scene_id","synthetic_b"),("qa_id","other"),("setting_id",R),("replicate",1),
                ("config_sha256","wrong"),("protocol_id","old"),("model_id","other"),("inference_protocol_id","other"),
                ("prediction",None),("prediction","unknown phrase")]:
        error(lambda:run([dict(rows[0],**{k:v})]))
        cases.append("prediction "+k)
    partial=run(rows[:-1])
    assert partial["status"]=="INCOMPLETE" and partial["n_missing"]==1 and "scores" not in partial
    assert run(rows)["fixture_subset_mean"]["em"]==60
    error(lambda:score(rows,"V2","toy","toy",FX,ids=[K]))
    from sqa3dc_compound.evaluation.order_effect import order
    error(lambda:order(read(D/"v3.json")),"FIXTURE_NOT_FORMAL")
    return dict(rejected=cases,missing=partial["missing"])

def interrupt(root):
    c=load(FX,S)
    cache.execute(c,K,root,"write")
    def partial(path,state):
        path.write_bytes(b"partial")
        os._exit(77)
    cache.pack=partial
    cache.execute(c,R,root,"write")

def recovery(root):
    c=load(FX,S)
    assert len(list(root.rglob("COMPLETE")))==1 and any(p.read_bytes()==b"partial" for p in root.rglob("cloud.npz"))
    cache.execute(c,K,root,"verify")
    error(lambda:cache.execute(c,R,root,"read"),"CACHE_MISSING")
    assert cache.execute(c,R,root,"reuse")[2]=="written"
    return dict(partial_rejected=True,old_verified=True,retry="written")



class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global WORK, D
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        WORK=Path(tmp.name)
        D=WORK/"demo"
        repo=Path(__file__).resolve().parents[1]
        doc=(repo/"docs/walkthrough.md").read_text(encoding="utf8")
        shutil.copytree(FX,WORK/"sqa3dc_compound/synthetic_fixture")
        for cmd in doc.split("```sh\n")[1].split("```")[0].splitlines():
            args=cmd.split()
            assert args[:4]==["python","-B","-m","sqa3dc_compound"]
            subprocess.run([sys.executable,"-I",*args[1:]],cwd=WORK,check=True,stdout=subprocess.DEVNULL)

    def test_registry_seeds_singletons(self): print(registry())
    def test_replay_and_analysis(self): print(toy())
    def test_fault_rejection(self): print(faults())
    def test_interruption(self):
        root=WORK/"interrupted"
        r=subprocess.run([sys.executable,"-I",__file__,str(root)],cwd=WORK)
        self.assertEqual(r.returncode,77)
        print(recovery(root))

    def test_formal_scorer(self):
        from sqa3dc_compound.evaluation.official import official
        with patch.dict(os.environ,{},clear=True):
            error(official,"EXTERNAL_OFFICIAL_SCORER_REQUIRED")
            os.environ["SQA3DC_SCORER"]=__file__
            error(official,"OFFICIAL_SCORER_MISMATCH")

if __name__=="__main__":
    interrupt(Path(sys.argv[1]))
