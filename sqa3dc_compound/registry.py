"""Frozen static identities for the three compound registries."""
import hashlib
import itertools
import json
import re
from pathlib import Path

SCHEMA = "1.0"
PROTOCOL = "sqa3dc_compound_v1"
SEED = 20260628
PARAMS = {
    "den": ("retention_ratio", "ratio", (.50, .25, .10)),
    "res": ("voxel_size_m", "m", (.02, .05, .10)),
    "jit": ("sigma_m", "m", (.01, .03, .05)),
    "gho": ("outlier_ratio", "ratio", (.05, .10, .20)),
    "crp": ("crop_side_ratio", "ratio", (.80, .60, .40)),
}
ORDER = tuple(PARAMS)
SMOKE = (
    "c2__den1-jit3__o-den-jit",
    "c2__den1-jit3__o-jit-den",
    "c3__den1-res2-gho3__o-den-res-gho",
    "c5__den1-res2-jit3-gho1-crp2__o-den-res-jit-gho-crp",
)
SCENES = ("scene0015_00", "scene0704_00")
OPS_SHA = "8918ce4a9e8e75cac1740fae5cb9317a3f8c57fd6f9bbbcab74931f98bc6f423"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def setting(families, levels, execution):
    families, levels, execution = tuple(families), tuple(levels), tuple(execution)
    k = len(families)
    if not 2 <= k <= 5 or families != tuple(f for f in ORDER if f in families):
        raise ValueError("Invalid or noncanonical family vector")
    if len(levels) != k or any(type(i) is not int or i not in (1,2,3) for i in levels):
        raise ValueError("Invalid level vector")
    if execution != families and (k != 2 or execution != families[::-1]):
        raise ValueError("Unsupported execution order")
    members = [dict(family=f, level=i, parameter=PARAMS[f][0], value=PARAMS[f][2][i-1])
               for f,i in zip(families,levels)]
    tokens = "-".join(f"{f}{i}" for f,i in zip(families,levels))
    sid = f"c{k}__{tokens}__o-{'-'.join(execution)}"
    row = dict(schema_version=SCHEMA, protocol_id=PROTOCOL, setting_id=sid, k=k,
               members=members, execution_order=list(execution), default_replicate=0, master_seed=SEED)
    row["config_sha256"] = sha(canonical(row))
    return row


def parse_id(sid):
    match = re.fullmatch(r"c([2-5])__([a-z1-3-]+)__o-([a-z-]+)", sid)
    if not match:
        raise ValueError(f"Invalid setting ID: {sid}")
    parts = match[2].split("-")
    if not all(re.fullmatch(r"[a-z]{3}[123]", p) for p in parts):
        raise ValueError(f"Invalid member token: {sid}")
    row = setting([p[:-1] for p in parts], [int(p[-1]) for p in parts], match[3].split("-"))
    if row["setting_id"] != sid:
        raise ValueError(f"Inconsistent ID: {sid}")
    return row


def tracks():
    out = {t: {} for t in ("V2","V3","V4")}
    for k in range(2,6):
        for families in itertools.combinations(ORDER,k):
            for levels in itertools.product((1,2,3), repeat=k):
                row = setting(families,levels,families)
                sid = row["setting_id"]
                out["V4"][sid] = row
                if k == 2:
                    out["V2"][sid] = out["V3"][sid] = row
                    reverse = setting(families,levels,families[::-1])
                    out["V3"][reverse["setting_id"]] = reverse
    return out


def presets(groups):
    result = {}
    for name,t in [("pair_uniform_30","V2"),("pair_order_uniform_60","V3"),("full_uniform_78","V4")]:
        result[name] = {"setting_ids":sorted(s for s,r in groups[t].items()
                                            if len({m["level"] for m in r["members"]})==1)}
    for k in range(2,6):
        result[f"v4_k{k}"] = {"setting_ids":sorted(s for s,r in groups["V4"].items() if r["k"]==k)}
    result["smoke_fixed"] = {"setting_ids":sorted(SMOKE), "scene_ids":list(SCENES)}
    return result


def payloads():
    groups = tracks()
    ops = dict(schema_version=SCHEMA, protocol_id=PROTOCOL, family_order=ORDER,
               severity={"1":"Mild","2":"Moderate","3":"Severe"},
               source="scripts/degradation/pointcloud_c_ops_step08.py", source_sha256=OPS_SHA,
               operators={f:dict(parameter=p,unit=u,values=v) for f,(p,u,v) in PARAMS.items()})
    files = {"operators.json":canonical(ops)+b"\n", "presets.json":canonical(presets(groups))+b"\n"}
    for t,rows in groups.items():
        files[f"settings_{t.lower()}.jsonl"] = b"".join(canonical(rows[s])+b"\n" for s in sorted(rows))
    files["registry_checksums.sha256"] = "".join(f"{sha(files[n])}  {n}\n" for n in sorted(files)).encode()
    return files


def build(directory):
    directory.mkdir(parents=True,exist_ok=True)
    for name,data in payloads().items():
        (directory/name).write_bytes(data)


def validate(directory):
    # Exact canonical bytes detect duplicate IDs/keys, cross-track conflicts, invalid
    # self-hashes, reordered records, and a tampered registry with updated checksums.
    for name,expected in payloads().items():
        if (directory/name).read_bytes() != expected:
            raise ValueError(f"Registry differs from frozen protocol: {name}")
