"""Metrics in operator space, reconstructed once from the exported raw coordinates."""
import io
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
from sqa3dc_compound.digest import array_digest, alignment_digest
from sqa3dc_compound.state import make_clean, transform, validate
from sqa3dc_compound.real.io import arrays, JOBS, SCENES, IDS, LINEAGE
from .common import (INDEX,CACHE,CLEAN,AUD,ENGINE,GEOMETRY,PROTOCOL,check,sha,parse,read,lines,
                     p3path,registry,not_evaluated,selection)


def verified(root,name,h):
    path=root/name
    check(path.resolve().is_relative_to(root.resolve()),"INVALID_PATH")
    data=path.read_bytes()
    check(sha(data)==h,"INVALID_CACHE_DIGEST: "+name)
    return data


def load_clean(scene,root,lock):
    check(scene in SCENES,"UNKNOWN_SCENE")
    ref=lock["scenes"][scene]
    blobs=[verified(root,ref["files"][k]["path"],ref["files"][k]["sha256"]) for k in ("clean_scene","clean_superpoint")]
    mat=lock["alignment_file"]
    alignment=np.asarray(pickle.loads(verified(root,mat["path"],mat["sha256"]))[scene],dtype="f8")
    raw,sp=arrays(*blobs,scene)
    result=make_clean(scene,raw["coord"],{k:v for k,v in raw.items() if k not in ("coord","scene_id")},
                      sp,alignment,ref["clean_array_sha256"])
    check(alignment_digest(result)==ref["alignment_sha256"],"INVALID_ALIGNMENT")
    return result


def config(sid):
    return registry("V3").get(sid) or registry("V4")[sid]


def load_final(c,entry,root):
    scene,sid=c.scene_id,entry["setting_id"]
    prefix=Path(entry["path"]).relative_to(CACHE.relative_to(ENGINE))
    check(prefix==Path(PROTOCOL)/sid/scene/"replicate-0","INVALID_LOCATION")
    path=root/prefix
    check(path.resolve().is_relative_to(root.resolve()),"INVALID_CACHE_PATH")
    h=entry["manifest_sha256"]
    verified(path,"COMPLETE",sha(h.encode()))
    m=parse(verified(path,"manifest.json",h))
    check(m["setting_id"]==sid and m["scene_id"]==scene and m["protocol_id"]==PROTOCOL
          and m["replicate"]==entry["replicate"]==0 and m["config_sha256"]==config(sid)["config_sha256"]
          and m["status"]=="PASS" and m["clean_array_sha256"]==c.clean_digest
          and m["alignment_sha256"]==alignment_digest(c),"INVALID_CACHE_IDENTITY")
    blobs={n:verified(path,n,d) for n,d in m["files"].items()}
    pth,=[n for n in blobs if n.endswith(".pth")]
    binfile,=[n for n in blobs if n.endswith(".bin")]
    raw,sp=arrays(blobs[pth],blobs[binfile],scene)
    with np.load(io.BytesIO(blobs[LINEAGE]),allow_pickle=False) as z:
        state=replace(c,xyz=raw["coord"],point_attributes={k:raw[k] for k in c.point_attributes},superpoint_state=sp,
                      stable_ids=tuple(x.decode() for x in z["stable_ids"].tolist()),origin=z["origin"],
                      stage_history=tuple(m["stages"]))
    check(array_digest(state)==entry["r3"]==m["canonical_array_sha256"],"INVALID_CACHE_R3")
    return state


def physical(s):
    validate(s)
    return replace(s,frame="aligned",xyz=transform(s.xyz,s.alignment)) if s.frame=="raw" else s


def voxels(x,origin,scale):
    # h = 1/scale metres exactly. Multiplication avoids division by binary 0.1/0.05.
    a=np.floor((x-origin)*scale)
    check((np.abs(a)<2.**63).all(),"INVALID_VOXEL")
    return np.unique(np.ascontiguousarray(a,dtype="<i8").view("V24"))


def metrics(c,f,verified_cache=False):
    check(c.frame==f.frame=="aligned","INVALID_FRAME")
    check(len(c.xyz)>0 and not c.origin.any(),"INVALID_CLEAN")
    validate(c)
    check(c.scene_id==f.scene_id and c.clean_digest==f.clean_digest and
          np.array_equal(c.alignment,f.alignment),"SCENE_MISMATCH")
    if len(f.xyz):
        validate(f)
    else:
        check(f.xyz.shape==(0,3) and f.xyz.dtype==c.xyz.dtype and f.stable_ids==()
              and f.origin.shape==f.superpoint_state.shape==(0,) and f.origin.dtype==c.origin.dtype
              and f.superpoint_state.dtype==c.superpoint_state.dtype,"INVALID_EMPTY")
    mapping={k:i for i,k in enumerate(c.stable_ids)}
    orig=np.flatnonzero(f.origin==0)
    check(all(f.stable_ids[j] in mapping for j in orig),"UNKNOWN_ORIGINAL_ID")
    idx=np.fromiter((mapping[f.stable_ids[j]] for j in orig),dtype=np.int64)
    check(f.point_attributes.keys()==c.point_attributes.keys(),"INVALID_FIELDS")
    for k,v in f.point_attributes.items():
        old=c.point_attributes[k]
        check(v.shape==(len(f.xyz),*old.shape[1:]) and v.dtype==old.dtype and np.array_equal(v[orig],old[idx]),"INVALID_ATTRIBUTE: "+k)
    check(np.array_equal(np.unique(c.superpoint_state[idx],return_inverse=True)[1],
                         np.unique(f.superpoint_state[orig],return_inverse=True)[1]),"INVALID_SUPERPOINT")
    x,y=c.xyz,f.xyz
    z=y[orig]
    d=np.linalg.norm(z-x[idx],axis=1)
    n,t,o=len(x),len(y),len(z)
    g=t-o
    origin=x.min(0)
    out=dict(n_clean=n,n_final=t,n_original_final=o,n_ghost_final=g,original_point_retention=o/n,
             ghost_fraction_final=g/t if t else None,ghost_to_clean_ratio=g/n,
             displacement_rms_m=float(np.sqrt(np.mean(d*d))) if o else None,
             displacement_mean_m=float(d.mean()) if o else None,
             displacement_p50_m=float(np.quantile(d,.5,method="linear")) if o else None,
             displacement_p95_m=float(np.quantile(d,.95,method="linear")) if o else None,
             bbox_min_all_m=y.min(0).tolist() if t else None,bbox_max_all_m=y.max(0).tolist() if t else None,
             bbox_extent_all_m=np.ptp(y,axis=0).tolist() if t else None,
             bbox_extent_original_m=np.ptp(z,axis=0).tolist() if o else None,
             grid_origin_m=origin.tolist(),status="PASS" if t else "FAILED",
             reason="EMPTY_OUTPUT" if not t else ("NO_ORIGINAL_SURVIVORS" if not o else None),
             validity=dict(finite_xyz=True,aligned_fields=True,unique_stable_ids=True,scene_id_match=True,
                           cache_digest_verified=True if verified_cache else None))
    for suffix,scale in [("h005m",20),("h010m",10)]:
        v=voxels(x,origin,scale)
        count=len(np.intersect1d(v,voxels(z,origin,scale),assume_unique=True))
        out["n_clean_voxels_"+suffix]=len(v)
        out["n_matched_voxels_"+suffix]=count
        out["coverage_3d_"+suffix]=count/len(v)
    return out


def order_geometry(a,b,ra,rb):
    check(a is not None and b is not None,"INCOMPLETE_PAIR")
    x,y=config(ra["setting_id"]),config(rb["setting_id"])
    check(x["members"]==y["members"] and x["execution_order"]==y["execution_order"][::-1]
          and ra["setting_id"] in registry("V2") and a.scene_id==b.scene_id and a.clean_digest==b.clean_digest
          and ra["replicate"]==rb["replicate"]==0 and a.frame==b.frame=="aligned","INVALID_PAIR")
    def original(s):
        return {k:j for j,k in enumerate(s.stable_ids) if k.startswith("orig:")}
    p,q=original(a),original(b)
    ids=sorted(p.keys()&q.keys())
    union=len(p)+len(q)-len(ids)
    d=np.linalg.norm(a.xyz[[p[i] for i in ids]]-b.xyz[[q[i] for i in ids]],axis=1)
    fields=("coverage_3d_h005m","coverage_3d_h010m","bbox_min_all_m","bbox_max_all_m","bbox_extent_all_m",
            "output_array_sha256","config_sha256")
    other={s["family"]:s for s in b.stage_history}
    diffs=[]
    for step in a.stage_history:
        rev=other[step["family"]]
        diffs.append(dict(family=step["family"],index_AB=step["stage_index"],index_BA=rev["stage_index"],
            **{k+"_bbox_AB_minus_BA_m":(np.array(step[k]["bbox"])-rev[k]["bbox"]).tolist() for k in ("input","output")}))
    return dict(scene_id=a.scene_id,replicate=0,clean_array_sha256=a.clean_digest,canonical=ra["setting_id"],
        reverse=rb["setting_id"],n_final_AB=len(a.xyz),n_final_BA=len(b.xyz),delta_n_final=len(a.xyz)-len(b.xyz),
        original_id_jaccard=len(ids)/union if union else None,n_shared_original=len(ids),n_union_original=union,
        order_xyz_mean_m=float(d.mean()) if ids else None,order_xyz_max_m=float(d.max()) if ids else None,
        ghost_count_AB=int(a.origin.sum()),ghost_count_BA=int(b.origin.sum()),stage_bbox_deltas=diffs,
        AB={k:ra[k] for k in fields},BA={k:rb[k] for k in fields},inference_status="NO_PREDICTIONS",
        OrderDelta_EM_pp=None,OrderDelta_EMR_pp=None)


def diagnostics(manifest=INDEX,clean_root=CLEAN,cache_root=CACHE):
    lock=read(p3path(AUD/"PHASE3_INPUT_LOCK.json"))
    entries=read(p3path(manifest,INDEX))["entries"]
    check([(e["scene_id"],e["setting_id"]) for e in entries]==JOBS,"INCOMPLETE_PAIR_OR_MATRIX")
    stages=list(lines(p3path(AUD/"PHASE3_STAGE_AUDIT.jsonl")))
    check(len(stages)==40,"INVALID_STAGES")
    records=[]
    pairs=[]
    for scene in SCENES:
        clean=load_clean(scene,clean_root,lock)
        c=physical(clean)
        for entry in [e for e in entries if e["scene_id"]==scene]:
            sid=entry["setting_id"]
            f=physical(load_final(clean,entry,cache_root))
            steps=[s for s in stages if s["scene_id"]==scene and s["setting_id"]==sid]
            check(steps==list(f.stage_history) and len(steps)==config(sid)["k"],"INVALID_STAGES")
            r=dict(scene_id=scene,setting_id=sid,replicate=0,protocol_id=PROTOCOL,geometry_metric_version=GEOMETRY,
                   clean_array_sha256=c.clean_digest,output_array_sha256=entry["r3"],
                   config_sha256=config(sid)["config_sha256"],source_manifest=entry["path"]+"/manifest.json",
                   source_digest=entry["manifest_sha256"],frame="aligned_m",stages=steps,
                   tracks=[t for t in ("V2","V3","V4") if sid in registry(t)],**metrics(c,f,True))
            records.append(r)
            if sid in (IDS[0],IDS[4],IDS[6]):
                prev,pr=f,r
            elif sid in (IDS[1],IDS[5],IDS[7]):
                pairs.append(order_geometry(prev,f,pr,r))
    records.sort(key=lambda r:(r["scene_id"],r["setting_id"],r["replicate"]))
    failed=sum(r["status"]!="PASS" for r in records)
    return records,dict(protocol_id=PROTOCOL,geometry_metric_version=GEOMETRY,frame="aligned_m",
        status="PASS" if failed==0 else "FAILED",scene_ids_sorted=list(SCENES),n_scenes=2,**selection(IDS),
        n_records_expected=16,n_records_present=len(records),n_failed=failed,n_stages=len(stages),
        order_pairs=pairs,knn="UNVERIFIED_OPTIONAL_KNN",real_task_scores=not_evaluated())
