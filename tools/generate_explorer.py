"""Build bounded V3 previews offline, with two cold replays before installation."""
from __future__ import annotations

import argparse
import base64
import json
import multiprocessing
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import generate_scene as room
from tools import explorer_export as export
from tools.explorer_historical import Historical, SOURCES, FAMILIES, LEVELS
from sqa3dc_compound import composition as engine
from sqa3dc_compound.digest import array_digest
from sqa3dc_compound.evaluation import geometry
from sqa3dc_compound.evaluation.common import GEOMETRY, PINS
from sqa3dc_compound.evaluation.prediction_schema import LEGACY, catalog
from sqa3dc_compound.registry import PROTOCOL, SEED, validate
from sqa3dc_compound.state import make_clean

OUT = ROOT / "website/public/demo"
LEGACY_SHA = "25bb33efc4a432d85bc41f4ddcb74b04f7b05ca62d26b14677cd931615966ee5"
SCHEMA = "sqa3dc.explorer.v3"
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


def selection():
    validate(engine.REG)
    full, previews = {}, {"V1": list(PINS["v1_order"])}
    for track in ("V2", "V3", "V4"):
        rows = catalog(track)
        full[track] = sorted(rows)
        previews[track] = []
        for sid in full[track]:
            members = rows[sid]["members"]
            levels = {m["level"] for m in members}
            families = [m["family"] for m in members]
            selected = (len(levels) == 1 or families == ["den", "jit"]) if track == "V2" else levels == {2}
            if selected:
                previews[track].append(sid)
    need([len(v) for v in full.values()] == [90, 180, 1008], "catalog coverage")
    need([len(v) for v in previews.values()] == [15, 36, 20, 26], "preview coverage")
    need(len(set().union(*previews.values())) == 77, "preview deduplication")
    return full, previews


def order_pair(states, records, a, b):
    def audited(sid):
        out = states[sid]
        state = replace(geometry.physical(out), stage_history=tuple(
            dict(step, input={"bbox": step["input_bbox"]}, output={"bbox": step["output_bbox"]})
            for step in out.stage_history))
        r = records[sid]
        return state, dict(**r["geometry_metrics"], setting_id=sid, replicate=r["replicate"],
                           output_array_sha256=r["output_array_digest"], config_sha256=r["config_sha256"])
    sa, ra = audited(a)
    sb, rb = audited(b)
    result = geometry.order_geometry(sa, sb, ra, rb)
    keys = ("canonical", "reverse", "n_shared_original", "n_union_original", "original_id_jaccard",
            "order_xyz_mean_m", "order_xyz_max_m", "ghost_count_AB", "ghost_count_BA",
            "n_final_AB", "n_final_BA", "delta_n_final")
    return {k: result[k] for k in keys}


def export_scene(scene, old, historical, previews, run):
    clean = clean_state(scene, old)
    ref = geometry.physical(clean)
    scene_seed, source = SCENES[scene]
    frames, paired_states = {}, {}
    desc = dict(scene_id=scene, label=scene.split("_")[1].title(), provenance=source,
                clean_seed=scene_seed, camera=camera(clean, old), preview_ids_by_track=previews)

    def add(out, sid, label, protocol, seed, config, members, order, provenance, **extra):
        tracks = [t for t, ids in previews.items() if sid in ids] or ["Clean"]
        metrics = geometry.metrics(ref, geometry.physical(out))
        digest = array_digest(out)
        display = room.frame(out.xyz, out.point_attributes, sid, label, tracks[0])
        payload = {k: display[k] for k in ("id", "count", "xyz", "colors")}
        payload["origin"] = base64.b64encode(out.origin.tobytes()).decode("ascii")
        raw = room.dump(payload)
        url = f"scenes/{scene}/{sid}.json"
        frames[sid] = dict(id=sid, scene_id=scene, setting_id=sid, label=label, tracks=tracks,
            url=url, count=len(out.xyz), ghost_count=metrics["n_ghost_final"], members=members,
            execution_order=order, protocol_id=protocol, seed=seed, replicate=0 if members else None,
            source_clean_digest=clean.clean_digest, config_sha256=config, output_array_digest=digest,
            geometry_metrics=metrics, provenance=provenance, sha256=room.sha(raw), **extra)
        export.write_new(run / "demo" / url, raw)
        export.write_logical(run / "logical" / scene / (sid + ".r2"), out)
        if sid in previews["V3"]:
            paired_states[sid] = out
        return frames[sid]

    add(clean, "original", "Original", "authored_clean", scene_seed, None, [], [], source)
    for sid in previews["V1"]:
        family, severity = sid.split("__")
        short = FAMILIES[family]
        out, seed, params, meta = historical.produce(clean, sid)
        primary, = [k for k in params if k != "expansion_factor"]
        r = add(out, sid, f"{family.replace('_', ' ').capitalize()} ({severity})", LEGACY, seed,
            catalog("V1")[sid]["config_sha256"],
            [dict(family=short, level=LEVELS[severity], parameter=primary, value=params[primary])], [short],
            "Historical benchmark.seed(scene, family, severity); original row-order operator and writer on synthetic Clean.",
            historical_sources=SOURCES, parameters=params, historical_metadata=meta)
        if scene == room.SCENE and sid == room.BASIC:
            archived, _ = historical_subset(clean, old)
            payload = json.loads((run / "demo" / r["url"]).read_bytes())
            need(all(payload[k] == archived[k] for k in ("count", "xyz", "colors")), "legacy density changed")
            r["legacy_archive_sha256"] = LEGACY_SHA

    for sid in sorted(set().union(*(previews[t] for t in ("V2", "V3", "V4")))):
        track = next(t for t in ("V2", "V3", "V4") if sid in previews[t])
        row = engine.read_setting(sid, track)
        out = engine.compose(clean, sid, replicate=0, track=track)
        order = row["execution_order"]
        r = add(out, sid, " then ".join(order), PROTOCOL, SEED, row["config_sha256"], row["members"],
                order, "Frozen composition.compose; per-entity Compound seed fields; synthetic Clean, identity alignment.")
        for stage in out.stage_history:
            if stage["family"] == "crp":
                r["crop"] = dict(original_before=stage["input_original_count"],
                                 original_after=stage["original_retained_count"],
                                 ghost_before=stage["input_ghost_count"], ghost_after=stage["ghost_count"])
    pairs = []
    lookup = {tuple(frames[sid]["execution_order"]): sid for sid in previews["V3"]}
    for a in previews["V3"]:
        if a in previews["V2"]:
            b = lookup[tuple(reversed(frames[a]["execution_order"]))]
            pairs.append(order_pair(paired_states, frames, a, b))
    need(len(pairs) == 10 and len(frames) == 78, "incomplete scene")
    return dict(desc, frames_by_id=dict(sorted(frames.items())), order_pairs=pairs)


def cold(root, run):
    run.mkdir(exist_ok=False)
    historical = Historical(root)
    full, previews = selection()
    old = legacy_archive()
    scenes = []
    for scene in SCENES:
        scenes.append(export_scene(scene, old, historical, previews, run))
        print(run.name, scene, "78 frames", flush=True)
    index = dict(schema=SCHEMA, synthetic=True, model_evaluation="NOT_EVALUATED",
                 geometry_metric_version=GEOMETRY, registry_lock=engine.LOCK, catalog=full,
                 generator_revision="explorer-v3", legacy_archive_sha256=LEGACY_SHA,
                 background=room.BACKGROUND, palette=room.PALETTE, scenes=scenes)
    export.write_new(run / "demo/index.json", room.dump(index))


def replay(args, audit):
    a, b = (audit / name for name in ("cold-a", "cold-b"))
    processes = [multiprocessing.get_context("spawn").Process(target=cold, args=(args.v1_root, path))
                 for path in (a, b)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    need(all(p.exitcode == 0 for p in processes), "cold export failed; public files unchanged")
    receipt = export.compare(a, b)
    export.write_new(audit / "comparison.json", room.dump(receipt))
    output = args.output.resolve()
    expected = {name: entry["sha256"] for name, entry in receipt["files"].items()}
    if args.write:
        export.install(a / "demo", output, OUT, expected)
    export.verify_installed(expected, output)
    export.write_new(audit / "verified.json", room.dump(dict(mode="write" if args.write else "check",
        index_sha256=receipt["index_sha256"], status="PASS", public_files=235)))
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="install only after both cold exports agree")
    mode.add_argument("--check", action="store_true", help="compare with installed files; no public writes")
    p.add_argument("--v1-root", type=Path, required=True, help="authorized pinned historical source tree")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--audit", type=Path, help="new private directory for both builds and replay receipts")
    args = p.parse_args()
    output = args.output.resolve()
    if output != OUT and (output.is_relative_to(ROOT) or output.is_relative_to(args.v1_root.resolve())):
        p.error("custom output must not be inside the checkout or historical source")
    if args.write and output != OUT and output.exists():
        p.error("custom output must be a fresh directory")
    Historical(args.v1_root)  # Refuse missing or mismatched sources before creating anything.
    if args.audit:
        audit = args.audit.resolve()
        if any(audit.is_relative_to(p.resolve()) or p.resolve().is_relative_to(audit)
               for p in (ROOT, args.v1_root, args.output)):
            p.error("audit must be separate from checkout, output and historical source")
        audit.mkdir(exist_ok=False)
        replay(args, audit)
    else:
        with TemporaryDirectory(prefix="explorer-replay-") as tmp:
            replay(args, Path(tmp))


if __name__ == "__main__":
    main()
