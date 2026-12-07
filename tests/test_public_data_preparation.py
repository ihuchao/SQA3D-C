"""Public-only regression checks. No dataset, model or historical manifest required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import prepare_scene_settings as prep


class PreparationTests(unittest.TestCase):
    def test_public_index_is_only_measurements(self):
        data = prep.INDEX.read_bytes()
        self.assertEqual(hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(),
                         "fe2db90d4e0013b5511973093c1be9344c37fd2c0177f5532a59efb5978199b1")
        table = prep.check_index(json.loads(data))
        self.assertEqual(sum(map(len, table.values())), 1005)
        self.assertEqual(prep.PINS[prep.MANIFEST], "980fe87f01115996796b1675cdd46f38ea82ec7748f8ff48b78ff5d3a1046676")
        self.assertFalse((prep.INDEX.parent / prep.MANIFEST).exists())

    def test_reject_extra_or_malformed_metadata(self):
        for mutation in ("extra", "short", "digest", "length"):
            with self.subTest(mutation=mutation):
                index = json.loads(prep.INDEX.read_bytes())
                entries = index["settings"][prep.PINS["v1_order"][0]]
                if mutation == "extra":
                    index["identifiers"] = []
                elif mutation == "short":
                    entries.pop()
                elif mutation == "digest":
                    entries[0][0] = "not a digest"
                else:
                    entries[0][1] = True
                with self.assertRaises(ValueError):
                    prep.check_index(index)

    def test_historical_byte_layout(self):
        groups = {"toy_b": ["q2", "q1"], "toy_a": ["q3"]}
        clean = {s: [prep.reference(s + suf, "0"*64, 10) for suf in (".pth", ".bin")] for s in groups}
        table = {k: [["1"*64, 11, "2"*64, 12], ["3"*64, 13, "4"*64, 14]] for k in prep.PINS["v1_order"]}
        data = prep.manifest_bytes(groups, clean, table)
        rows = list(map(json.loads, data.splitlines()))
        self.assertEqual(data.count(b"\r\n"), 30)
        self.assertTrue(data.endswith(b"\r\n"))
        self.assertEqual([(r["setting"], r["scene_id"]) for r in rows],
                         [(k, s) for k in prep.PINS["v1_order"] for s in sorted(groups)])
        self.assertEqual(rows[1]["question_ids"], ["q2", "q1"])
        self.assertEqual(rows[1]["degraded_scene"]["sha256"], "3"*64)
        self.assertEqual(list(rows[0]["clean_scene"]), ["path", "sha256", "bytes"])
        self.assertEqual(list(rows[0]), ["scene_id", "setting", "split", "corruption", "severity", "parameters",
                                         "seed", "replicate_id", "question_ids", "clean_scene", "clean_superpoint",
                                         "degraded_scene", "degraded_superpoint"])

    def test_cli_rejects_missing_and_wrong_qa_without_output(self):
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d)
            qa, out = parent / "member", parent / "inputs"
            cmd = [sys.executable, "-B", str(Path(prep.__file__)), "--clean-root", str(parent / "clean"),
                   "--questions", str(qa), "--output", str(out)]
            for expected in ("Missing authorized", "SHA mismatch"):
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(expected, result.stderr)
                self.assertFalse(out.exists())
                qa.write_bytes(b"not authorized test data")

    def test_protect_existing_output_and_sources(self):
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d)
            with self.assertRaisesRegex(ValueError, "already exists"):
                prep.prepare(parent, parent, parent, parent)
            with self.assertRaisesRegex(ValueError, "outside"):
                prep.prepare(parent, parent, parent, parent / "new")
            with self.assertRaisesRegex(ValueError, "outside"):
                prep.prepare(parent, parent, parent, prep.ROOT / "not-a-private-output")
            self.assertEqual(list(parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
