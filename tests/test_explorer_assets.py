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

    def test_lazy_assets_budget_and_fixed_framing(self):
        self.assertEqual(self.index["schema"], "sqa3dc.explorer.v2")
        self.assertEqual(self.index["model_evaluation"], "NOT_EVALUATED")
        self.assertEqual(self.index["palette"], self.old["palette"])
        self.assertEqual([s["scene_id"] for s in self.index["scenes"]], list(ex.SCENES))
        index = ex.OUT / "index.json"
        paths = {index}
        self.assertLess(index.stat().st_size, 64*1024)
        for scene in self.index["scenes"]:
            camera = scene["camera"]
            eye = ex.room.unit(camera["direction"])
            side = ex.room.unit(np.cross(camera["up"], eye))
            axes = np.stack((side, np.cross(eye, side)))
            for d in scene["frames"]:
                with self.subTest(scene=scene["scene_id"], setting=d["id"]):
                    self.assertEqual(d["url"], f"scenes/{scene['scene_id']}/{d['id']}.json")
                    path = ex.OUT / d["url"]
                    self.assertNotIn(path, paths)
                    paths.add(path)
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), d["sha256"])
                    f = load_frame(d)
                    self.assertEqual(set(f), {"id", "count", "xyz", "colors", "origin"})
                    self.assertEqual((f["id"], f["count"]), (d["id"], d["count"]))
                    xyz, colors, origin = unpack(f)
                    self.assertEqual((len(xyz), len(colors), len(origin)), (d["count"],)*3)
                    self.assertTrue(np.all(origin <= 1))
                    self.assertTrue(np.array_equal(colors == 0, origin == 1))
                    self.assertLess(int(colors.max()), len(self.index["palette"]))
                    self.assertEqual(int(origin.sum()), d["ghost_count"])
                    projected = (xyz/1000 - camera["target"]) @ axes.T
                    self.assertTrue((np.abs(projected) <= np.array([camera["width"], camera["height"]])/2).all())
        self.assertEqual(paths, {p for p in ex.OUT.rglob("*") if p.is_file()})
        self.assertLess(sum(len(gzip.compress(p.read_bytes(), mtime=0)) for p in paths), 5*1024**2)

    def test_archived_atelier_and_v1_scope(self):
        atelier, *others = self.index["scenes"]
        frames = {f["id"]: f for f in atelier["frames"]}
        self.assertFalse(any(f["track"] == "V1" for s in others for f in s["frames"]))
        for old in [self.old["original"], *self.old["presets"]]:
            f = load_frame(frames[old["id"]])
            for k in ("count", "xyz", "colors"):
                self.assertEqual(f[k], old[k])
            if "array_digest" in old:
                self.assertEqual(frames[old["id"]]["output_array_digest"], old["array_digest"])
        v1 = frames[ex.room.BASIC]
        self.assertEqual(v1["protocol_id"], LEGACY)
        self.assertEqual(v1["seed"], "11328413304487803785")
        self.assertEqual(v1["legacy_archive_sha256"], ex.LEGACY_SHA)
        self.assertEqual(v1["config_sha256"], catalog("V1")[v1["id"]]["config_sha256"])

    def test_registry_geometry_and_order_on_archived_clean(self):
        for scene in self.index["scenes"]:
            frames = scene["frames"]
            self.assertEqual([(f["track"], f["id"]) for f in frames if f["track"] in ("V2", "V3", "V4")],
                             [(track, sid) for track, sid, _ in ex.PRESETS])
            first, = [d for d in frames if d["track"] == "Clean"]
            xyz, colors, _ = unpack(load_frame(first))
            clean = ex.authored_state(scene["scene_id"], xyz, colors)
            self.assertEqual(array_digest(clean), first["source_clean_digest"])
            pair = []
            for d in frames:
                with self.subTest(scene=scene["scene_id"], setting=d["id"]):
                    if d["track"] == "Clean":
                        out = clean
                    elif d["track"] == "V1":
                        _, out = ex.historical_subset(clean, self.old)
                    else:
                        row = composition.read_setting(d["id"], d["track"])
                        for key in ("config_sha256", "members", "execution_order"):
                            self.assertEqual(d[key], row[key])
                        self.assertEqual((d["protocol_id"], d["replicate"], d["seed"]), (PROTOCOL, 0, SEED))
                        out = composition.compose(clean, d["id"], track=d["track"])
                    self.assertEqual(d["source_clean_digest"], clean.clean_digest)
                    self.assertRegex(d["output_array_digest"], "^[0-9a-f]{64}$")
                    f = geometry.physical(out)
                    metrics = geometry.metrics(geometry.physical(clean), f)
                    self.assertEqual(metrics.keys(), d["geometry_metrics"].keys())
                    for key, v in metrics.items():
                        got = d["geometry_metrics"][key]
                        if isinstance(v, (float, list)):
                            np.testing.assert_allclose(got, v, rtol=1e-6, atol=1e-8, err_msg=key)
                        else:
                            self.assertEqual(got, v, key)
                    mm, colors, origin = unpack(load_frame(d))
                    np.testing.assert_array_equal(colors, out.point_attributes["swatch"])
                    np.testing.assert_array_equal(origin, out.origin)
                    # Tolerate a half-mm boundary; do not require foreign archives to be byte-identical.
                    np.testing.assert_allclose(mm/1000, out.xyz, rtol=0, atol=.000501)
                    if "crp" in d["execution_order"]:
                        stage, = [step for step in out.stage_history if step["family"] == "crp"]
                        self.assertEqual(d["crop"], dict(original_before=stage["input_original_count"],
                            original_after=stage["original_retained_count"], ghost_before=stage["input_ghost_count"],
                            ghost_after=stage["ghost_count"]))
                        self.assertGreater(d["crop"]["original_before"], d["crop"]["original_after"])
                        self.assertGreater(d["ghost_count"], 0)
                    if d["track"] == "V3":
                        pair.append((d, f))
            (forward, a), (reverse, b) = pair
            self.assertEqual(forward["members"], reverse["members"])
            self.assertEqual(forward["execution_order"], reverse["execution_order"][::-1])
            stats = scene["order_comparison"]
            self.assertEqual((stats["canonical"], stats["reverse"]), (forward["id"], reverse["id"]))
            ids_a = {sid: a.xyz[i] for i, sid in enumerate(a.stable_ids) if a.origin[i] == 0}
            ids_b = {sid: b.xyz[i] for i, sid in enumerate(b.stable_ids) if b.origin[i] == 0}
            shared = ids_a.keys() & ids_b.keys()
            union = ids_a.keys() | ids_b.keys()
            delta = np.linalg.norm([ids_a[sid]-ids_b[sid] for sid in shared], axis=1)
            self.assertEqual((stats["n_shared_original"], stats["n_union_original"]), (len(shared), len(union)))
            self.assertEqual(stats["original_id_jaccard"], len(shared)/len(union))
            self.assertEqual((stats["ghost_count_AB"], stats["ghost_count_BA"]), (a.origin.sum(), b.origin.sum()))
            np.testing.assert_allclose([stats["order_xyz_mean_m"], stats["order_xyz_max_m"]],
                                       [delta.mean(), delta.max()], rtol=1e-6, atol=1e-8)
            self.assertGreater(delta.mean(), 0)

    def test_independent_local_replay(self):
        # Run R2/R3 + byte replay twice on this runner; do not pin the entire
        # committed Windows JSON serialization as a CI regeneration requirement.
        index, files, _ = ex.build()
        self.assertEqual(len(files), 1+sum(len(s["frames"]) for s in self.index["scenes"]))
        for generated, archived in zip(index["scenes"], self.index["scenes"], strict=True):
            self.assertEqual(generated["scene_id"], archived["scene_id"])
            a = unpack(json.loads(files[generated["frames"][0]["url"]]))[0]
            b = unpack(load_frame(archived["frames"][0]))[0]
            np.testing.assert_allclose(a, b, rtol=0, atol=1)
