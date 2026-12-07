"""Offline release contracts. Regeneration byte equality is local, not a cross-OS pin."""
import base64
import gzip
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import generate_explorer as ex
from sqa3dc_compound import composition
from sqa3dc_compound.digest import array_digest
from sqa3dc_compound.evaluation import geometry
from sqa3dc_compound.evaluation.prediction_schema import LEGACY, catalog
from sqa3dc_compound.registry import PROTOCOL, SEED


def load_frame(frame):
    return json.loads((ex.OUT / frame["url"]).read_bytes())


def unpack(f):
    def decode(field, dtype):
        return np.frombuffer(base64.b64decode(f[field], validate=True), dtype)
    return decode("xyz", "<i2").reshape(-1, 3), decode("colors", "u1"), decode("origin", "u1")


class ExplorerAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = json.loads((ex.OUT / "index.json").read_bytes())
        cls.old = ex.legacy_archive()

    def test_catalog_and_preview_membership(self):
        self.assertEqual(self.index["registry_lock"], composition.LOCK)
        self.assertTrue(self.index["synthetic"])
        self.assertEqual(set(self.index["catalog"]), {"V2", "V3", "V4"})
        expected = {"V1": ex.PINS["v1_order"]}
        for t, total in zip(("V2", "V3", "V4"), (90, 180, 1008)):
            rows = [json.loads(line) for line in (composition.REG / f"settings_{t.lower()}.jsonl").read_bytes().splitlines()]
            self.assertEqual(self.index["catalog"][t], [r["setting_id"] for r in rows])
            self.assertEqual(len(rows), total)
            def included(r):
                levels = [m["level"] for m in r["members"]]
                if t == "V2":
                    return len(set(levels)) == 1 or r["execution_order"] == ["den", "jit"]
                return all(level == 2 for level in levels)
            expected[t] = [r["setting_id"] for r in rows if included(r)]
        for scene in self.index["scenes"]:
            tracks, frames = scene["preview_ids_by_track"], scene["frames_by_id"]
            self.assertEqual(tracks, expected)
            self.assertEqual(list(map(len, [tracks[t] for t in expected])), [15, 36, 20, 26])
            self.assertEqual(set(frames), set().union(*tracks.values(), {"original"}))
            self.assertEqual(len(frames), 78)
            self.assertEqual([sum(len(frames[s]["members"]) == k for s in tracks["V4"]) for k in range(2, 6)],
                             [10, 10, 5, 1])
            for sid, d in frames.items():
                self.assertEqual(d["tracks"], [t for t in expected if sid in tracks[t]] or ["Clean"])
                self.assertEqual((d["id"], d["setting_id"], d["scene_id"]), (sid, sid, scene["scene_id"]))
                self.assertEqual(d["source_clean_digest"], frames["original"]["output_array_digest"])
                self.assertRegex(d["output_array_digest"], "^[0-9a-f]{64}$")

    def test_lazy_assets_budget_and_fixed_framing(self):
        self.assertEqual(self.index["schema"], "sqa3dc.explorer.v3")
        self.assertEqual(self.index["model_evaluation"], "NOT_EVALUATED")
        self.assertEqual(self.index["palette"], self.old["palette"])
        self.assertEqual([s["scene_id"] for s in self.index["scenes"]], list(ex.SCENES))
        index = ex.OUT / "index.json"
        paths, compressed = {index}, 0
        self.assertLessEqual(len(gzip.compress(index.read_bytes(), mtime=0)), 500 * 1024)
        for scene in self.index["scenes"]:
            camera = scene["camera"]
            outside_ghost_rows = 0
            eye = ex.room.unit(camera["direction"])
            side = ex.room.unit(np.cross(camera["up"], eye))
            axes = np.stack((side, np.cross(eye, side)))
            for d in scene["frames_by_id"].values():
                with self.subTest(scene=scene["scene_id"], setting=d["id"]):
                    self.assertEqual(d["url"], f"scenes/{scene['scene_id']}/{d['id']}.json")
                    path = ex.OUT / d["url"]
                    self.assertNotIn(path, paths)
                    paths.add(path)
                    raw = path.read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), d["sha256"])
                    size = len(gzip.compress(raw, mtime=0))
                    self.assertLessEqual(size, 300 * 1024)
                    compressed += size
                    f = json.loads(raw)
                    self.assertEqual(set(f), {"id", "count", "xyz", "colors", "origin"})
                    self.assertEqual((f["id"], f["count"]), (d["id"], d["count"]))
                    xyz, colors, origin = unpack(f)
                    self.assertEqual((len(xyz), len(colors), len(origin)), (d["count"],)*3)
                    self.assertTrue(np.all(origin <= 1))
                    np.testing.assert_array_equal(colors == 0, origin == 1)
                    self.assertLess(int(colors.max()), len(self.index["palette"]))
                    self.assertEqual(int(origin.sum()), d["ghost_count"])
                    projected = (xyz/1000 - camera["target"]) @ axes.T
                    outside = (np.abs(projected) > np.array([camera["width"], camera["height"]])/2).any(axis=1)
                    self.assertFalse(outside[origin == 0].any())
                    # Preserve full framing of every carried-over V2-gallery asset.
                    if d["id"] in {"original", ex.room.BASIC, *(s[1] for s in ex.room.SETTINGS)}:
                        self.assertFalse(outside.any())
                    outside_ghost_rows += int(outside.sum())
            # New uncropped ghosts can land beyond the original fixed Clean camera.
            # Pin the observed exceptions; never shrink, refit, or drop those rows.
            self.assertEqual(outside_ghost_rows, {"synthetic_atelier": 4, "synthetic_office": 0,
                                                "synthetic_corridor": 291}[scene["scene_id"]])
        self.assertEqual(paths, {p for p in ex.OUT.rglob("*") if p.is_file()})
        self.assertEqual(len(paths), 235)
        self.assertLessEqual(compressed, 20 * 1024**2)

    def test_preserved_baseline(self):
        atelier = self.index["scenes"][0]
        frames = atelier["frames_by_id"]
        self.assertEqual(atelier["camera"], self.old["camera"])
        for old in [self.old["original"], *self.old["presets"]]:
            if old["id"] not in frames:  # superseded V2 gallery examples live in the immutable legacy room
                continue
            f = load_frame(frames[old["id"]])
            for k in ("count", "xyz", "colors"):
                self.assertEqual(f[k], old[k])
            if "array_digest" in old:
                self.assertEqual(frames[old["id"]]["output_array_digest"], old["array_digest"])
        for scene in self.index["scenes"]:
            for (name, sid), anchor in ex.export.ANCHORS.items():
                if name == scene["scene_id"]:
                    r = scene["frames_by_id"][sid]
                    self.assertEqual((r["sha256"], r["output_array_digest"]), anchor)
        v1 = frames[ex.room.BASIC]
        self.assertEqual(v1["seed"], "11328413304487803785")
        self.assertEqual(v1["legacy_archive_sha256"], ex.LEGACY_SHA)

    def test_historical_public_lineage_and_diagnostics(self):
        vector = []
        for scene in self.index["scenes"]:
            name = scene["scene_id"]
            frames = scene["frames_by_id"]
            base, swatches, _ = unpack(load_frame(frames["original"]))
            clean = ex.authored_state(name, base, swatches)
            by_xyz = {tuple(x): i for i, x in enumerate(base)}
            for sid in scene["preview_ids_by_track"]["V1"]:
                with self.subTest(scene=name, setting=sid):
                    d = frames[sid]
                    vector.append([name, sid, [d[k] for k in ("seed", "config_sha256", "output_array_digest",
                                                "sha256", "geometry_metrics", "historical_metadata")]])
                    family, severity = sid.split("__")
                    short = ex.FAMILIES[family]
                    self.assertEqual(d["protocol_id"], LEGACY)
                    self.assertEqual(d["replicate"], 0)
                    self.assertEqual(d["execution_order"], [short])
                    member, = d["members"]
                    self.assertEqual((member["family"], member["level"]), (short, ex.LEVELS[severity]))
                    self.assertEqual(d["historical_sources"], ex.SOURCES)
                    self.assertEqual(d["config_sha256"], catalog("V1")[sid]["config_sha256"])
                    params = ex.PINS["v1_parameters"][family][severity]
                    self.assertEqual(d["parameters"], params)
                    self.assertEqual(member["value"], params[member["parameter"]])
                    seed_key = f"20260628|{name}|{family}|{severity}|0".encode()
                    self.assertEqual(d["seed"], str(int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "little")))
                    x, c, origin = unpack(load_frame(d))
                    m, md = d["geometry_metrics"], d["historical_metadata"]["operator"]
                    self.assertEqual(md["operation"], family)
                    self.assertEqual((m["n_clean"], m["n_final"], m["n_ghost_final"]), (len(base), len(x), origin.sum()))
                    self.assertEqual(m["original_point_retention"], (len(x)-origin.sum())/len(base))
                    self.assertEqual(m["ghost_fraction_final"], origin.mean())
                    if short in ("den", "crp"):
                        ids = [by_xyz[tuple(row)] for row in x]
                        self.assertEqual(ids, sorted(set(ids)))
                        np.testing.assert_array_equal(c, swatches[ids])
                        if short == "den":
                            self.assertEqual(len(ids), int(params["retention_ratio"] * len(base)))
                        else:
                            center = md["crop_center_clean_point_index"]
                            np.testing.assert_allclose(md["crop_center"], base[center]/1000, atol=1e-6)
                            self.assertIn(center, ids)
                        self.check_metrics(geometry.metrics(geometry.physical(clean), geometry.physical(clean.subset(ids))), m)
                    else:
                        np.testing.assert_array_equal(c[:len(base)], swatches)
                        ghosts = int(len(base) * params.get("outlier_ratio", 0))
                        self.assertEqual(len(x), len(base) + ghosts)
                        np.testing.assert_array_equal(origin, np.arange(len(x)) >= len(base))
                        if ghosts:
                            np.testing.assert_array_equal(base, x[:len(base)])
                            self.assertEqual(md["outlier_point_count"], ghosts)
                        # Full-precision survivor distances must agree within the mm codec's XYZ error.
                        diff = np.linalg.norm((x[:len(base)].astype(float)-base)/1000, axis=1)
                        np.testing.assert_allclose([m["displacement_mean_m"], m["displacement_p95_m"]],
                            [diff.mean(), np.quantile(diff, .95)], rtol=0, atol=.000867)
        # All 45 entries were independently verified against the pinned V1 writer and Phase 4.
        raw = json.dumps(sorted(vector), sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "0a50ea700ba3431bdc291a4abf15232debf157ffc23e7cfd9e5db53be76eab83")

    def test_blocked_historical_sources(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "BLOCKED_V1_SOURCE: cannot read operators/"):
                ex.Historical(root)
            ex.export.write_new(root / next(iter(ex.SOURCES)), b"wrong source")
            with self.assertRaisesRegex(ValueError, "BLOCKED_V1_SOURCE: pin mismatch: operators/"):
                ex.Historical(root)

    def test_guarded_install(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            src, dest = parent / "verified", parent / "new"
            ex.export.write_new(src / "index.json", b"index")
            ex.export.write_new(src / "scenes/synthetic_x/example.json", b"frame")
            expected = ex.export.inventory(src)
            with self.assertRaisesRegex(ValueError, "changed after replay"):
                ex.export.install(src, dest, dest, dict(expected, unexpected="hash"))
            self.assertFalse(dest.exists())
            ex.export.install(src, dest, dest, expected)
            ex.export.install(src, dest, dest, expected)  # byte-identical install is idempotent
            unknown = dest / "unrelated.txt"
            ex.export.write_new(unknown, b"keep")
            with self.assertRaisesRegex(ValueError, "unrecognized prior index"):
                ex.export.install(src, dest, dest, expected)
            self.assertEqual(unknown.read_bytes(), b"keep")
            self.assertEqual((dest / "index.json").read_bytes(), b"index")

    def check_metrics(self, expected, observed):
        self.assertEqual(expected.keys(), observed.keys())
        for key, value in expected.items():
            if isinstance(value, (float, list)):
                np.testing.assert_allclose(observed[key], value, rtol=1e-6, atol=1e-8, err_msg=key)
            else:
                self.assertEqual(observed[key], value, key)

    def test_compound_full_geometry_and_order(self):
        for scene in self.index["scenes"]:
            frames = scene["frames_by_id"]
            first = frames["original"]
            xyz, colors, _ = unpack(load_frame(first))
            clean = ex.authored_state(scene["scene_id"], xyz, colors)
            self.assertEqual(array_digest(clean), first["source_clean_digest"])
            ref = geometry.physical(clean)
            pair = {}
            for sid, d in frames.items():
                if d["tracks"] == ["V1"]:
                    continue
                with self.subTest(scene=scene["scene_id"], setting=sid):
                    if sid == "original":
                        out = clean
                    else:
                        t = d["tracks"][0]
                        row = composition.read_setting(sid, t)
                        for key in ("config_sha256", "members", "execution_order"):
                            self.assertEqual(d[key], row[key])
                        self.assertEqual((d["protocol_id"], d["replicate"], d["seed"]), (PROTOCOL, 0, SEED))
                        out = composition.compose(clean, sid, track=t)
                    f = geometry.physical(out)
                    self.check_metrics(geometry.metrics(ref, f), d["geometry_metrics"])
                    mm, colors, origin = unpack(load_frame(d))
                    np.testing.assert_array_equal(colors, out.point_attributes["swatch"])
                    np.testing.assert_array_equal(origin, out.origin)
                    np.testing.assert_allclose(mm/1000, out.xyz, rtol=0, atol=.000501)
                    if "crp" in d["execution_order"]:
                        stage, = [step for step in out.stage_history if step["family"] == "crp"]
                        self.assertEqual(d["crop"], dict(original_before=stage["input_original_count"],
                            original_after=stage["original_retained_count"], ghost_before=stage["input_ghost_count"],
                            ghost_after=stage["ghost_count"]))
                        self.assertGreater(d["crop"]["original_before"], d["crop"]["original_after"])
                    if "V3" in d["tracks"]:
                        pair[sid] = f
            self.assertEqual(len(scene["order_pairs"]), 10)
            seen = []
            for stats in scene["order_pairs"]:
                sa, sb = stats["canonical"], stats["reverse"]
                self.assertIn(sa, scene["preview_ids_by_track"]["V2"])
                self.assertEqual(frames[sa]["members"], frames[sb]["members"])
                self.assertEqual(frames[sa]["execution_order"], frames[sb]["execution_order"][::-1])
                a, b = pair[sa], pair[sb]
                seen.extend([sa, sb])
                ids_a = {s: a.xyz[i] for i, s in enumerate(a.stable_ids) if a.origin[i] == 0}
                ids_b = {s: b.xyz[i] for i, s in enumerate(b.stable_ids) if b.origin[i] == 0}
                shared, union = ids_a.keys() & ids_b.keys(), ids_a.keys() | ids_b.keys()
                self.assertEqual((stats["n_shared_original"], stats["n_union_original"]), (len(shared), len(union)))
                self.assertEqual(stats["original_id_jaccard"], len(shared)/len(union))
                self.assertEqual((stats["ghost_count_AB"], stats["ghost_count_BA"]), (a.origin.sum(), b.origin.sum()))
                self.assertEqual((stats["n_final_AB"], stats["n_final_BA"], stats["delta_n_final"]),
                                 (len(a.xyz), len(b.xyz), len(a.xyz)-len(b.xyz)))
                if shared:
                    delta = np.linalg.norm([ids_a[s]-ids_b[s] for s in shared], axis=1)
                    np.testing.assert_allclose([stats["order_xyz_mean_m"], stats["order_xyz_max_m"]],
                                               [delta.mean(), delta.max()], rtol=1e-6, atol=1e-8)
                else:
                    self.assertEqual((stats["order_xyz_mean_m"], stats["order_xyz_max_m"]), (None, None))
                if frames[sa]["execution_order"] == ["den", "jit"]:
                    self.assertEqual((stats["original_id_jaccard"], stats["order_xyz_max_m"]), (1, 0))
                if frames[sa]["execution_order"] == ["res", "jit"]:
                    self.assertGreater(stats["order_xyz_mean_m"], 0)
            self.assertCountEqual(seen, scene["preview_ids_by_track"]["V3"])

    def test_independent_public_replay(self):
        # Compare full logical fields across two local compositions; same-host
        # replay does not imply that foreign platform serializations are identical.
        from tempfile import TemporaryDirectory
        for scene in self.index["scenes"]:
            a, b = [ex.clean_state(scene["scene_id"], ex.legacy_archive()) for _ in range(2)]
            mm, _, _ = unpack(load_frame(scene["frames_by_id"]["original"]))
            np.testing.assert_allclose(np.rint(a.xyz.astype(float)*1000), mm, rtol=0, atol=1)
            sid = next(s for s in scene["preview_ids_by_track"]["V4"] if len(scene["frames_by_id"][s]["members"]) == 5)
            with TemporaryDirectory() as tmp:
                proofs = []
                for i, clean in enumerate((a, b)):
                    out = composition.compose(clean, sid, track="V4")
                    path = Path(tmp) / str(i)
                    ex.export.write_logical(path, out)
                    proofs.append((path.read_bytes(), array_digest(out)))
                self.assertEqual(proofs[0], proofs[1])
