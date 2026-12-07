"""Build or verify the offline, original synthetic explorer (no external data)."""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import platform
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import generate_scene as room
from sqa3dc_compound import composition as engine
from sqa3dc_compound.digest import array_digest
from sqa3dc_compound.evaluation import geometry
from sqa3dc_compound.evaluation.common import GEOMETRY
from sqa3dc_compound.evaluation.prediction_schema import LEGACY, catalog
from sqa3dc_compound.registry import PROTOCOL, SEED, validate
from sqa3dc_compound.state import make_clean

OUT = ROOT / "website/public/demo"
LEGACY_SHA = "25bb33efc4a432d85bc41f4ddcb74b04f7b05ca62d26b14677cd931615966ee5"
SCHEMA = "sqa3dc.explorer.v2"
GHOST_CROP = "c2__gho3-crp1__o-gho-crp"
PRESETS = [room.SETTINGS[0], ("V2", GHOST_CROP, "Ghost field then crop"), *room.SETTINGS[1:]]
SCENES = {
    "synthetic_atelier": (217, "Original atelier cutaway with sofa, armchair and lamp; archived project geometry."),
    "synthetic_office": (403, "Original three-workstation studio with monitors, chairs and a binder shelf."),
    "synthetic_corridor": (719, "Original L-shaped passage with open doorways, lintels, a bench and inset wayfinding stripes."),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def legacy_archive():
    raw = room.ASSET.read_bytes()
    need(room.sha(raw) == LEGACY_SHA, "legacy room byte pin mismatch")
    return json.loads(raw)


def decode(encoded, dtype):
    return np.frombuffer(base64.b64decode(encoded, validate=True), dtype=dtype)


def authored_state(scene, mm, colors):
    """Same authored mm -> float32 and material grouping as the original atelier."""
    xyz = (mm.astype("f8") / 1000).astype("f4")
    colors = np.asarray(colors, dtype="u1")
    palette = np.array([list(bytes.fromhex(c[1:])) for c in room.PALETTE], dtype="f4")
    need(colors.min() > 0 and colors.max() < len(palette), "invalid original material")
    blank = np.zeros(len(colors), dtype="i8")
    attrs = dict(color=palette[colors], normal=np.zeros_like(xyz), semantic_gt20=blank,
                 semantic_gt200=blank, instance_gt=blank, swatch=colors)
    return make_clean(scene, xyz, attrs, (colors.astype("i8") - 1) // 8, np.eye(4))


def finish(scene, studio):
    xyz, swatches = zip(*studio.parts)
    mm = np.rint(np.concatenate(xyz) * 1000).astype("i4")
    _, first = np.unique(mm, axis=0, return_index=True)
    first.sort()
    return authored_state(scene, mm[first], np.concatenate(swatches)[first])


def desk(s):
    s.pad((0, 0, .77), (1.65, .86, .08), "ivory", pitch=.054)
    for x in (-.70, .70):
        for y in (-.32, .32):
            s.line((x, y, .04), (x, y, .74), "mint", 4, .027)
    s.pad((0, .20, 1.17), (.83, .065, .49), "lilac", pitch=.035)
    s.pad((0, .16, 1.17), (.76, .018, .41), "jade", pitch=.039)
    s.line((0, .20, .82), (0, .20, 1.02), "plaster")
    s.pad((0, -.10, .827), (.49, .18, .025), "iris", pitch=.026)
    s.turned(.59, -.12, .81, .14, .055, .065, "poppy", pitch=.024)
    s.pad((0, -.77, .45), (.53, .51, .08), "iris")
    s.pad((0, -.99, .68), (.53, .085, .43), "iris")
    for x in (-.20, .20):
        for y in (-.95, -.57):
            s.line((1.12*x, y, .03), (x, y, .43), "lemon", step=.026)


def office(s):
    s.pad((0, 0, -.06), (6.6, 4.6, .12), "floor", pitch=.087)
    s.pad((0, 2.28, 1.24), (6.6, .10, 2.48), "lilac", pitch=.095)
    for x, y, angle in [(-1.74, 1.10, 0), (.39, 1.10, 0), (1.73, -1.02, -28)]:
        s.place(x, y, angle)
        desk(s)
    s.place(-3.03, -.45, 90)
    for x in (-1.10, 1.10):
        s.pad((x, 0, 1.02), (.085, .46, 2.04), "lemon", pitch=.057)
    for z in (.13, .69, 1.25, 1.82):
        s.pad((0, 0, z), (2.22, .46, .065), "lemon", pitch=.06)
    for tier in range(3):
        for j in range(7):
            h = .31 + .06*((j+tier) % 3)
            s.pad((-.91 + .247*j, -.035, .17 + .56*tier + h/2),
                  (.14, .29, h), ("jade", "poppy", "iris")[(j+tier) % 3], pitch=.055)
    s.place()
    for x in (-2.05, .06):
        s.pad((x, 2.18, 1.64), (1.38, .035, .69), "wool", pitch=.058)


def corridor(s):
    # An L footprint, not a closed room; the unoccupied inside corner is intentional.
    for center, size in [((0, -1, -.06), (8.0, 1.8, .12)),
                         ((3.1, 1.70, -.06), (1.8, 3.60, .12))]:
        s.pad(center, size, "floor", pitch=.079)
    # Continuous header, separated piers and open bays on the long leg.
    for lo, hi in [(-4, -3.35), (-2.40, -.87), (.10, 2.2)]:
        s.pad(((lo+hi)/2, -.1, 1.02), (hi-lo, .11, 2.04), "plaster", pitch=.077)
        s.line((lo, -.17, 1.05), (hi, -.17, 1.05), "jade")
    s.pad((-.9, -.10, 2.23), (6.2, .11, .38), "plaster", pitch=.075)
    for x in (-2.88, -.38):
        s.pad((x, -.18, 2.24), (.44, .025, .14), "lemon", pitch=.029)
        for edge in (x-.47, x+.47):
            s.line((edge, -.17, .03), (edge, -.17, 2.03), "lemon", step=.025)
    s.pad((2.20, 1.70, 1.20), (.11, 3.60, 2.4), "lilac", pitch=.079)
    s.pad((3.10, 3.49, 1.20), (1.80, .11, 2.4), "plaster", pitch=.078)
    s.pad((3.15, 3.41, 1.04), (.87, .04, 2.08), "jade", pitch=.046)
    for x in np.arange(-3.75, 3.4, .43):
        s.line((x, -1.34, .017), (x+.26, -1.34, .017), "lemon", step=.022)
    for y in np.arange(-1.17, 3.23, .43):
        s.line((3.23, y, .017), (3.23, y+.26, .017), "lemon", step=.022)
    s.pad((1.1, -.47, .49), (1.47, .42, .10), "poppy", pitch=.042)
    for x in (.53, 1.67):
        s.pad((x, -.47, .25), (.09, .34, .48), "ivory")


def clean_state(scene, old):
    if scene == room.SCENE:
        f = old["original"]
        c = authored_state(scene, decode(f["xyz"], "<i2").reshape(-1, 3), decode(f["colors"], "u1"))
        need(c.clean_digest == f["array_digest"], "legacy clean logical digest mismatch")
        return c
    s = room.Studio()
    s.rng = np.random.Generator(np.random.PCG64(SCENES[scene][0]))
    {"synthetic_office": office, "synthetic_corridor": corridor}[scene](s)
    return finish(scene, s)


def historical_subset(clean, archive):
    # The pinned V1 density operator only selected rows. Authored Clean coordinates
    # are already unique millimetre triples, so this join recovers exact original IDs.
    src, = [v for v in archive["presets"] if v["id"] == room.BASIC]
    mm = np.rint(clean.xyz.astype("f8") * 1000).astype("i4")
    lookup = {tuple(row): i for i, row in enumerate(mm)}
    need(len(lookup) == len(mm), "ambiguous historical lineage")
    idx = [lookup[tuple(row)] for row in decode(src["xyz"], "<i2").reshape(-1, 3)]
    out = clean.subset(idx)
    need(len(set(idx)) == src["count"] and np.array_equal(
        decode(src["colors"], "u1"), out.point_attributes["swatch"]), "legacy row mismatch")
    return src, out


def camera(clean, old):
    if clean.scene_id == room.SCENE:
        return old["camera"]
    direction = [1, -1.65, 1.32] if clean.scene_id.endswith("office") else [1, -1.9, 1.60]
    eye = room.unit(direction)
    right = room.unit(np.cross([0, 0, 1], eye))
    up = np.cross(eye, right)
    basis = np.stack((right, up, eye))
    projected = clean.xyz @ basis.T
    low, high = projected.min(0), projected.max(0)
    margin = 1.22 if clean.scene_id.endswith("corridor") else 1.16
    return dict(target=(((low+high)/2) @ basis).round(6).tolist(),
                direction=direction, up=[0, 0, 1],
                width=round(float(high[0]-low[0])*margin, 5),
                height=round(float(high[1]-low[1])*margin, 5))


def export_scene(scene, old):
    clean = clean_state(scene, old)
    ref = geometry.physical(clean)
    seed, source = SCENES[scene]
    desc = dict(scene_id=scene, label=scene.split("_")[1].title(), provenance=source,
                clean_seed=seed, camera=camera(clean, old), frames=[])
    files, states = {}, {}

    def add(out, sid, label, track, protocol, frame_seed, rep, config, members, order, provenance):
        # Compute the diagnostics on full logical arrays, before the display codec.
        physical = geometry.physical(out)
        metrics = geometry.metrics(ref, physical)
        digest = array_digest(out)
        display = room.frame(out.xyz, out.point_attributes, sid, label, track)
        payload = {k: display[k] for k in ("id", "count", "xyz", "colors")}
        payload["origin"] = base64.b64encode(out.origin.tobytes()).decode("ascii")
        raw = room.dump(payload)
        url = f"scenes/{scene}/{sid}.json"
        record = dict(id=sid, label=label, track=track, url=url, count=len(out.xyz),
                      ghost_count=metrics["n_ghost_final"], members=members, execution_order=order,
                      protocol_id=protocol, seed=frame_seed, replicate=rep, source_clean_digest=clean.clean_digest,
                      config_sha256=config, output_array_digest=digest, geometry_metrics=metrics,
                      provenance=provenance, sha256=room.sha(raw))
        for stage in out.stage_history:
            if stage["family"] == "crp":
                record["crop"] = dict(original_before=stage["input_original_count"],
                                      original_after=stage["original_retained_count"],
                                      ghost_before=stage["input_ghost_count"], ghost_after=stage["ghost_count"])
                need(record["ghost_count"] > 0 and record["crop"]["original_before"] >
                     record["crop"]["original_after"], "ghost/crop example is not visible")
        files[url], states[sid] = raw, out
        desc["frames"].append(record)
        return record

    add(clean, "original", "Original", "Clean", "authored_clean", seed, None, None, [], [], source)
    if scene == room.SCENE:
        historical, subset = historical_subset(clean, old)
        r = add(subset, room.BASIC, historical["label"], "V1", LEGACY, historical["seed"], 0,
                catalog("V1")[room.BASIC]["config_sha256"],
                [dict(family="den", level=2, parameter="retention_ratio",
                      value=historical["parameters"]["retention_ratio"])], ["den"],
                "Pinned legacy atelier density rows; original IDs recovered by exact Clean lookup. No V1 regeneration.")
        r["historical_sources"] = dict(room.EXTERNAL)
        r["legacy_archive_sha256"] = LEGACY_SHA
        payload = json.loads(files[r["url"]])
        need(all(payload[k] == historical[k] for k in ("count", "xyz", "colors")), "V1 encoding changed")
    pair = []
    for track, sid, label in PRESETS:
        row = engine.read_setting(sid, track)
        out = engine.compose(clean, sid, replicate=0, track=track)
        r = add(out, sid, label, track, PROTOCOL, SEED, 0, row["config_sha256"],
                row["members"], row["execution_order"], "Frozen composition.compose, synthetic Clean, identity alignment.")
        if track == "V3":
            # Phase 4 consumes the Phase 3 audit envelope, not compose's flat bbox keys.
            audited = replace(geometry.physical(out), stage_history=tuple(
                dict(step, input={"bbox": step["input_bbox"]}, output={"bbox": step["output_bbox"]})
                for step in out.stage_history))
            pair.append((audited, dict(**r["geometry_metrics"], setting_id=sid,
                        replicate=0, output_array_sha256=r["output_array_digest"], config_sha256=r["config_sha256"])))
    (a, ra), (b, rb) = pair
    result = geometry.order_geometry(a, b, ra, rb)
    keys = ("canonical", "reverse", "n_shared_original", "n_union_original", "original_id_jaccard",
            "order_xyz_mean_m", "order_xyz_max_m", "ghost_count_AB", "ghost_count_BA",
            "n_final_AB", "n_final_BA", "delta_n_final")
    desc["order_comparison"] = {k: result[k] for k in keys}
    return desc, files, states


def verify_replay(a, b):
    """R2: every row-aligned logical field, not a rounded XYZ-only comparison."""
    need(a.scene_id == b.scene_id and a.frame == b.frame and a.clean_digest == b.clean_digest
         and a.stable_ids == b.stable_ids and a.stage_history == b.stage_history
         and a.point_attributes.keys() == b.point_attributes.keys(), "R2 state/lineage mismatch")
    for name in ("xyz", "origin", "superpoint_state", "alignment", *a.point_attributes):
        x, y = ((a.point_attributes[name], b.point_attributes[name]) if name in a.point_attributes
                else (getattr(a, name), getattr(b, name)))
        need(x.dtype == y.dtype and np.array_equal(x, y), "R2 field mismatch: " + name)
    need(array_digest(a) == array_digest(b), "R3 canonical digest mismatch")


def build():
    validate(engine.REG)
    old = legacy_archive()
    scenes, files = [], {}
    for scene in SCENES:
        desc, frames, states = export_scene(scene, old)
        other, again, fresh = export_scene(scene, legacy_archive())
        for sid, state in states.items():
            verify_replay(state, fresh[sid])
        need(room.dump(desc) == room.dump(other) and frames == again, "two independent exports differ")
        scenes.append(desc)
        files.update(frames)
    index = dict(schema=SCHEMA, synthetic=True, model_evaluation="NOT_EVALUATED",
                 geometry_metric_version=GEOMETRY, registry_lock=engine.LOCK,
                 generator_revision="explorer-v2.1", legacy_archive_sha256=LEGACY_SHA,
                 background=room.BACKGROUND, palette=room.PALETTE, scenes=scenes)
    files["index.json"] = room.dump(index)
    compressed = sum(len(gzip.compress(data, compresslevel=9, mtime=0)) for data in files.values())
    need(compressed < 5*1024**2, "compressed demo exceeds budget")
    return index, files, compressed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the public index and its lazy frames")
    mode.add_argument("--check", action="store_true", help="same-environment byte check against existing files")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--inventory", type=Path, help="optional private validation inventory (outside public assets)")
    args = p.parse_args()
    index, files, compressed = build()
    for name, raw in files.items():
        dest = args.output / name
        if args.write:
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(raw)
        else:
            need(dest.read_bytes() == raw, "same-host archived asset mismatch: " + name)
    actual = {p.relative_to(args.output).as_posix() for p in args.output.rglob("*") if p.is_file()}
    need(actual == files.keys(), "unexpected files in explorer output")
    if args.inventory:
        inventory = dict(index, status="PASS_OFFLINE_ASSETS", python=platform.python_version(),
                         platform=platform.system(), numpy=np.__version__, size_raw=sum(map(len, files.values())),
                         size_gzip_per_file_sum=compressed, index_sha256=room.sha(files["index.json"]),
                         replay="Two independent clean constructions and frozen compositions; logical fields, canonical "
                                "digests and static bytes matched. V1 checked against legacy bytes, not regenerated.",
                         scope="Geometry only; browser, CI, publishing and overall gates not evaluated here.")
        args.inventory.write_text(json.dumps(inventory, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for s in index["scenes"]:
        print(s["scene_id"], [(f["track"], f["count"], f["ghost_count"]) for f in s["frames"]])
    print(f"R2/R3 and repeat export PASS; {len(files)} files; {compressed} gzip bytes; "
          f"index SHA-256 {room.sha(files['index.json'])}")


if __name__ == "__main__":
    main()
