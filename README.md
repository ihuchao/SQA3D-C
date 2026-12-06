# SQA3D-C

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

## Citation and license

[Cite the software](CITATION.cff). Paper link coming soon. Cite upstream
datasets and models separately. [MIT](LICENSE) covers project-owned code,
configuration and synthetic examples only; see [third-party notices](THIRD_PARTY_NOTICES.md).
[How the web scene is made](docs/demo.md).
