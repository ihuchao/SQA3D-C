"""Keep public academic metadata and software metadata distinct."""
import re
import unittest
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
TITLE = "Robust 3D Spatial Reasoning under Point-Cloud Degradation: From Diagnosis to Geometry-Anchored Visual Token Restoration"
AUTHORS = ["Chao Hu", "Guanlin Wu", "Yueling Che", "Jie Xu"]


class Citation(unittest.TestCase):
    def test_paper_identity(self):
        read = lambda name: (ROOT / name).read_text(encoding="utf8")
        bib, cff = read("CITATION.bib"), read("CITATION.cff")
        self.assertIn("title  = {" + TITLE + "}", bib)
        self.assertRegex(bib, r"(?m)^@misc\{hu2027robust3d,")
        self.assertIn("Hu, Chao and Wu, Guanlin and Che, Yueling and Xu, Jie", bib)
        self.assertNotRegex(bib.lower(), r"\b(?:doi|url|pages|volume|journal)\s*=")
        for doc in ("README.md", "website/src/pages/index.astro", "website/src/Paper.astro"):
            text = read(doc)
            self.assertIn(TITLE,text)
            self.assertIn(" · ".join(AUTHORS),text)
        self.assertIn(bib.strip(),read("README.md"))
        self.assertIn("import bib from '../../CITATION.bib?raw'",read("website/src/Paper.astro"))
        version=tomllib.loads(read("pyproject.toml"))["project"]["version"]
        self.assertIn('version: "'+version+'"',cff)
        self.assertIn('title: "'+TITLE+'"',cff)
        names=re.findall(r"given-names: (\w+)\s+family-names: (\w+)",cff)
        self.assertEqual([" ".join(n) for n in names],AUTHORS*2)
