"""Private replay evidence and index-last installation of bounded explorer assets."""
import gzip
import json
import platform
import stat
import tempfile
from pathlib import Path

import numpy as np

from tools import generate_scene as room
from tools.explorer_historical import SOURCES

V2_INDEX = "b7657474ecec2f1c88942d8750cd013b3e11b3535bc04890cea11ef9080c40c9"
ANCHORS = {
    ("synthetic_atelier", "original"): ("c5fcddf8704fa7235a7bf1801980a8d9b1196de3142ce9e93ff03231c042b79e",
                                        "5aeb18470bcc3c6b2efd673bca8f609d1719b228d28d3b1e8e8133067d58e4b8"),
    ("synthetic_atelier", room.BASIC): ("597e153370ee7ec43a0ed4c17b493d58169a6d42c4ef04407949426a920f27fa",
                                        "47613d87d33909a9c914a48c2ad71eb5175dbd674fcd9ba67a960f2eea0f1114"),
    ("synthetic_office", "original"): ("9b33bdaae3bcb6b3ea38a965b98ee04dd370730522e35b4ffcc14fe4fd3bd1af",
                                       "13fa7aca8835756e62be587abd01721593c3118c577dc09ac40b2f7c9cb647bc"),
    ("synthetic_corridor", "original"): ("1d2da24b94c8bb72d1ce9dfad93bc7d5781bed76d273d83d87ad9e89672ed6ee",
                                         "7193a7ada95b0fd6a3a7036418d6e07ac37ba389a82ba3d0bf11f99f86fecfa9"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def write_logical(path, out):
    # R2 is an exact comparison of type, shape, row order and values. Do not use
    # the display codec, a pickle, or the R3 digest as a proxy for field equality.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        def block(data):
            stream.write(len(data).to_bytes(8, "little"))
            stream.write(data)
        block(room.dump([out.scene_id, out.frame, out.clean_digest, out.stable_ids, out.stage_history]))
        for k, v in [("xyz", out.xyz), ("origin", out.origin), ("superpoint", out.superpoint_state),
                     ("alignment", out.alignment), *sorted(out.point_attributes.items())]:
            block(room.dump([k, v.dtype.str, v.shape]))
            block(v.tobytes(order="C"))


def plain(path):
    info = path.lstat()
    require(not path.is_symlink() and not getattr(info, "st_file_attributes", 0) &
            stat.FILE_ATTRIBUTE_REPARSE_POINT, f"link/reparse point not allowed: {path}")


def inventory(path):
    plain(path)
    files = {}
    for item in sorted(path.rglob("*")):
        plain(item)
        if item.is_file():
            files[item.relative_to(path).as_posix()] = room.sha(item.read_bytes())
        else:
            require(item.is_dir(), f"not a plain directory: {item}")
    return files


def compare(a, b):
    manifests = [inventory(p / "demo") for p in (a, b)]
    require(manifests[0] == manifests[1] and len(manifests[0]) == 235, "cold SHA inventories differ")
    indexes = [json.loads((p / "demo/index.json").read_bytes()) for p in (a, b)]
    files, logical_names, names = {}, set(), {"index.json"}
    for sa, sb in zip(*(idx["scenes"] for idx in indexes), strict=True):
        scene = sa["scene_id"]
        for sid, record in sa["frames_by_id"].items():
            url = record["url"]
            require(url == f"scenes/{scene}/{sid}.json" and url not in names, "invalid frame identity")
            names.add(url)
            logical = f"{scene}/{sid}.r2"
            logical_names.add(logical)
            raw = (a / "logical" / logical).read_bytes()
            require(raw == (b / "logical" / logical).read_bytes(), "R2 logical fields differ: " + url)
            r3 = record["output_array_digest"]
            require(r3 == sb["frames_by_id"][sid]["output_array_digest"], "R3 mismatch: " + url)
            require(record["sha256"] == manifests[0][url], "frame pin mismatch: " + url)
            if (scene, sid) in ANCHORS:
                require((record["sha256"], r3) == ANCHORS[scene, sid], "baseline anchor mismatch: " + url)
            files[url] = dict(r2_sha256=room.sha(raw), r3=r3)
    require(names == set(manifests[0]) and len(logical_names) == 234, "unexpected file set")
    for p in (a, b):
        require(set(inventory(p / "logical")) == logical_names, "unexpected logical proof set")
    for name in sorted(names):
        raw = (a / "demo" / name).read_bytes()
        require(raw == (b / "demo" / name).read_bytes(), "R4 bytes differ: " + name)
        files.setdefault(name, {}).update(bytes=len(raw), gzip_bytes=len(gzip.compress(raw, mtime=0)),
                                           sha256=manifests[0][name])
    frames = {k: v for k, v in files.items() if k != "index.json"}
    total = sum(v["gzip_bytes"] for v in frames.values())
    largest = max(frames, key=lambda k: frames[k]["gzip_bytes"])
    index = files["index.json"]
    require(total <= 20 * 1024**2 and frames[largest]["gzip_bytes"] <= 300 * 1024 and
            index["gzip_bytes"] <= 500 * 1024,
            f"gzip budget: frames={total}, {largest}={frames[largest]['gzip_bytes']}, index={index['gzip_bytes']}")
    return dict(replay="R2/R3/R4 PASS; R5 UNVERIFIED", python=platform.python_version(), numpy=np.__version__,
                platform=platform.platform(), historical_source_sha256=SOURCES, registry_lock=indexes[0]["registry_lock"],
                num_frames=len(frames), frames_bytes=sum(v["bytes"] for v in frames.values()),
                frames_gzip_bytes=total, largest_frame=largest, largest_frame_gzip_bytes=frames[largest]["gzip_bytes"],
                index_bytes=index["bytes"], index_gzip_bytes=index["gzip_bytes"], index_sha256=index["sha256"],
                inventory_sha256=room.sha(room.dump(sorted(manifests[0].items()))), files=dict(sorted(files.items())))


def verify_installed(expected, dest):
    require(inventory(dest) == expected, "installed file set or hashes differ")


def install(src, dest, default, expected):
    # Windows cannot atomically replace a populated directory. Publish the index
    # as the single commit point. Shared old URLs must already be byte-identical.
    require(dest.resolve() == dest and src.resolve() == src, "indirect install path")
    require(inventory(src) == expected, "staged files changed after replay")
    new_index = expected["index.json"]
    if not dest.exists():
        dest.mkdir(exist_ok=False)
        prior = {}
    else:
        require(dest == default, "custom output must be a fresh directory")
        prior = inventory(dest)
        if prior == expected:
            return
        require(prior.get("index.json") == V2_INDEX, "refusing unrecognized prior index")
        old = json.loads((dest / "index.json").read_bytes())
        declared = {r["url"]: r["sha256"] for s in old["scenes"] for r in s["frames"]}
        require(prior == {"index.json": V2_INDEX, **declared}, "prior tree has unknown or modified files")
    shared = (set(expected) & set(prior)) - {"index.json"}
    require(all(expected[k] == prior[k] for k in shared), "refusing to overwrite a referenced frame")

    for k in sorted(set(expected) - set(prior) - {"index.json"}):
        write_new(dest / k, (src / k).read_bytes())
    pending = inventory(dest)
    require(pending == {**{k: v for k, v in expected.items() if k != "index.json"}, **prior},
            "install verification failed before index switch")
    with tempfile.NamedTemporaryFile(dir=dest, prefix=".index-", delete=False) as f:
        temp = Path(f.name)
        f.write((src / "index.json").read_bytes())
    try:
        require(room.sha(temp.read_bytes()) == new_index, "new index mismatch")
        temp.replace(dest / "index.json")
    finally:
        temp.unlink(missing_ok=True)
    for k in sorted(set(prior) - set(expected)):
        file = dest / k
        require(file.resolve().is_relative_to(dest) and room.sha(file.read_bytes()) == prior[k],
                "obsolete file changed: " + k)
        file.unlink()
    verify_installed(expected, dest)
