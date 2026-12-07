# SQA3D-C

**Robust 3D Spatial Reasoning under Point-Cloud Degradation: From Diagnosis to Geometry-Anchored Visual Token Restoration**

Chao Hu · Guanlin Wu · Yueling Che · Jie Xu

AAAI 2027 · Paper link forthcoming

[Project website](https://ihuchao.github.io/SQA3D-C/) · [Code](https://github.com/ihuchao/SQA3D-C) · [Documentation](docs/protocol.md) · [Data access](DATA_ACCESS.md) · [Citation](#citation)

**A benchmark for robust 3D spatial reasoning under point-cloud degradation.**
Hold the situated question fixed, change the geometry, and measure how the same
model's answers change. This release contains the frozen compound engine,
configuration registries and model-independent evaluation interfaces. No
restricted scenes, questions, predictions, weights or official evaluator source.

[Project website and interactive synthetic scene](https://ihuchao.github.io/SQA3D-C/) · [Protocol](docs/protocol.md) · [Data access](DATA_ACCESS.md) · [Schemas](docs/schemas.md)

## Quick start (synthetic)

From a fresh clone, activate a Python 3.11 or 3.12 virtual environment. In the
repository root run the following (PowerShell or POSIX shell). No GPU needed.
Installation resolves NumPy; the benchmark commands themselves are offline.

```sh
python -m pip install .
python -B -m sqa3dc_compound registry validate
python -B -m sqa3dc_compound generate --track V4 --dry-run
python -B -m sqa3dc_compound generate --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root demo/cache --cache-mode write
python -B -m sqa3dc_compound verify --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root demo/cache
python -B -m sqa3dc_compound diagnostics geometry --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root demo/cache --output demo/geometry.jsonl
python -B -m sqa3dc_compound score --track V2 --setting-id c2__den1-jit3__o-den-jit --predictions sqa3dc_compound/synthetic_fixture/toy_predictions.jsonl --qa-root sqa3dc_compound/synthetic_fixture --model-id toy --inference-protocol-id toy --fixture-only --output demo/v2.json
```

Expect REGISTRY_VERIFIED and a dry-run plan, then 32 survivors from 64
grid points. Verify independently replays generation; geometry.jsonl records
aligned distances and voxel coverage. v2.json is a **fixture-only** report
on 20 independent toy questions, not an accuracy estimate for this grid.
Use fresh output names; reports and write-mode caches refuse overwrite.
Use reuse mode for validated hits. [Full synthetic walkthrough](docs/walkthrough.md).

## Tracks

| Track | Settings | Comparison |
|---|---:|---|
| V1 Basic | 15 | Five single families × three severities; historical row-order RNG |
| V2 Pair-Severity | 90 | Ten pairs × nine independent severity assignments |
| V3 Pair-Order | 180 | Canonical and reverse order for each V2 pair |
| V4 Full-Composition | 1,008 | Two to five families in canonical order, not all permutations |

V2 = V3 ∩ V4; 1,098 unique compound IDs. The CLI lists and scores V1;
it does **not** regenerate historical V1 clouds. Generate one V2–V4 scene
and setting at a time. Bulk materialization is disabled. Matched singletons
use compound fields, not V1 draws.

## Scene Explorer

[Compare three original synthetic scenes](https://ihuchao.github.io/SQA3D-C/#demo). Each offers **15/15 V1, 36/90 V2, 20/180 V3 and 26/1,008 V4** static previews. The 97 selections reuse 78 physical frames per scene including Clean. All ten Moderate V3 pairs can be reversed; V4 covers all 26 family combinations at Moderate. Search the full Registry for settings marked **Generate locally**. Preview availability measures geometry coverage, not model accuracy. [Frame provenance and offline rebuild](docs/demo.md).

## Data access

Researchers with authorized processed Clean files, alignment and the pinned test question member can now [build the exact scene manifest locally](docs/real_data_setup.md). No project manifest needs to be requested from the authors. The public checksum table describes historical V1 outputs; it contains no scene names or question IDs. [Data access and formal scoring](DATA_ACCESS.md) identify exact revisions, hashes and upstream terms. Real scenes, QA and the official scorer are not distributed here.

## Your own model predictions

Use your licensed processed Clean input with explicit roots as in [Data access](DATA_ACCESS.md).
Keep the QA, alignment, model and decoding protocol fixed. Run inference
externally; return JSONL with qa_id, scene_id, setting_id, replicate (0) and
prediction. See [schemas](docs/schemas.md) for paired analysis metadata.

## Evaluation and official scorer

Formal score requires pinned external QA and a trusted, hash-matched evaluator
via --scorer. Missing or modified evaluator: error, never a toy fallback.
The finite toy lookup is available only in fixture mode. Mean-15/90/180/1008
requires full setting and QA coverage; a subset reports sorted IDs, their hash
and a subset mean. Missing required QA is incomplete.

Historical V1 audit rescore (3D-LLaVA, 67 test scenes, 3,519 QA, 52,785
degraded QA-setting pairs): Clean EM/EM-R **55.1861/57.8858%**;
Mean-15 **49.9896/52.3956%**. These are archived results, not new inference.
**V2/V3/V4 real model EM/EM-R: NOT_EVALUATED.**

## Reproducibility and limits

Based on Phase 5 internal RC, SHA-256
`df56e4de8d488fed47c158a980c4de725e9d5ebc2e23512ddf1c315e6878b11c`.
Registry bytes and operator kernels are frozen. Stable point IDs, canonical
JSON, SHA-256 and PCG64 with master seed 20260628; setting order does
not enter the random field. Windows private smoke: 16 scene-settings
matched logically and by digest (R2/R3); not a full-track validation.
**R5_UNVERIFIED**: no independent cross-platform real-scene replay.
No end-to-end raw preprocessing, model service or leaderboard.

## Citation

[Paper BibTeX](CITATION.bib):

```bibtex
@misc{hu2027robust3d,
  title  = {Robust 3D Spatial Reasoning under Point-Cloud Degradation: From Diagnosis to Geometry-Anchored Visual Token Restoration},
  author = {Hu, Chao and Wu, Guanlin and Che, Yueling and Xu, Jie},
  year   = {2027},
  note   = {AAAI 2027; publication URL and final bibliographic metadata forthcoming}
}
```

[Cite the software](CITATION.cff) separately when referring to the implementation.

## Acknowledgments and upstream attribution

SQA3D-C builds upon the ScanNet indoor scene reconstructions, the SQA3D situated question-answering benchmark, and the processed 3D inputs and evaluation pipeline associated with 3D-LLaVA. We acknowledge these projects and their authors for the research resources that make controlled studies of point-cloud degradation possible. The historical answer normalization and matching convention also traces to LEO, as documented in our third-party notices. Please cite the corresponding original works when using their resources.

[ScanNet](https://github.com/ScanNet/ScanNet) · [SQA3D](https://github.com/SilongYong/SQA3D) · [3D-LLaVA](https://github.com/djiajunustc/3D-LLaVA) · [LEO](https://github.com/embodied-generalist/embodied-generalist)

[MIT](LICENSE) covers project-owned materials only; see [third-party notices](THIRD_PARTY_NOTICES.md) and [data access](DATA_ACCESS.md) for upstream terms. [Synthetic scene provenance](docs/demo.md).
