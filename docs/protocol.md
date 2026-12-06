# Benchmark protocol

Each comparison holds the scene, situated question, first reference answer, model and inference protocol fixed. Only the point cloud changes. A **setting** specifies families, severities and execution order; it is not a model run. The frozen test population is 67 scenes and 3,519 processed QA IDs per setting. Clean is the control, not another corruption. See [Data access](../DATA_ACCESS.md) for the exact inputs and [Quick start](../README.md) for a synthetic run.

## Tracks and identities

| Track | Settings | What varies |
| --- | ---: | --- |
| V1 Basic | 15 | One of five families at one of three levels. Historical positional RNG. Listing and scoring are supported, not historical cloud regeneration. |
| V2 Pair-Severity | 90 | Ten unordered family pairs, each with nine independent level assignments; execute in canonical order. |
| V3 Pair-Order | 180 | Each V2 pair in both orders, with matched random fields. Compare 90 forward/reverse pairs. |
| V4 Full-Composition | 1,008 | Choose 2, 3, 4 or 5 distinct families with independent levels, in canonical order only. Layer sizes: 90, 270, 405, 243. No permutation sweep. |

Canonical order is `den, res, jit, gho, crp`, restricted to the chosen families. In `c2__den1-jit3__o-den-jit` the members are mild density and severe jitter, applied density first. Its V3 partner ends in `__o-jit-den` with the **same members**. V2 is the intersection of V3 and V4; the three tracks contain **1,098 distinct Compound IDs**, not 1,278 independent settings. A shared ID has identical configuration and generated output for the same Clean input, replicate and environment. V1 and analysis-only singletons do not belong to this union.

The [registry](../sqa3dc_compound/registry/) is authoritative. `python -m sqa3dc_compound registry validate` regenerates and compares the canonical bytes; `settings list --track V3` lists exact IDs. Each configuration hash covers its canonical JSON excluding the hash itself. Replicate **0** is the only supported replicate. `generate --track V4 --dry-run` reports scope only. Actual generation is limited to one scene and setting per call.

## Operators

The engine aligns raw coordinates once, applies all stages in aligned metres using float64, then inverts the transform once and restores the original coordinate dtype. Each stage operates on the **current** cloud, including surviving ghosts from earlier stages. Let N be its input count. Empty output is a failure, not a reason to change a seed.

| Family | Mild / moderate / severe | Compound operation |
| --- | --- | --- |
| `den` density sparsification | 0.50 / 0.25 / 0.10 retained | Keep the floor of ratio × N lowest per-ID random ranks; preserve input row order. |
| `res` resolution quantization | 0.02 / 0.05 / 0.10 m grid | Round coordinates to the nearest zero-origin grid location using NumPy rounding. Keep coincident rows; no pooling. |
| `jit` coordinate jitter | 0.01 / 0.03 / 0.05 m standard deviation | Add an independent three-axis standard normal vector per ID, scaled by the level. No clipping. |
| `gho` ghost outliers | 0.05 / 0.10 / 0.20 appended | Append floor(ratio × N) uniform samples within the current bounding box expanded by 1.05 about its midpoint. New memberships use 0.25 m voxels. |
| `crp` partial observation crop | 0.80 / 0.60 / 0.40 side ratio | Center on the minimum-ranked current point. Clip the axis-aligned window to the current bounds and keep points inclusively. Side ratio is **not** retained-point fraction. |

Masks gather coordinates, attributes, memberships and IDs together. New ghost attributes are zero-filled except optional object IDs, which use -1. Membership labels are compacted after each stage. The cache preserves lineage even when the model-facing export does not. See the [kernels](../sqa3dc_compound/operators.py) and [registry parameters](../sqa3dc_compound/registry/operators.json).

## Randomness and replay

V1 uses the first **8** SHA-256 bytes (unsigned little-endian) of the UTF-8 string `20260628|scene_id|long_family_name|severity_word|0` to seed a NumPy generator for the scene-setting. Draws depend on row position. The Compound protocol is separate: `sqa3dc_compound_v1`. It uses the first **16** SHA-256 bytes (little-endian) of sorted, compact, ASCII-escaped JSON containing `protocol, master_seed, scene_id, family, level, replicate, stream, entity_id`; master seed **20260628**. This initializes PCG64 for each entity. The original ID is `orig:<zero-based Clean row>`; an appended ID is `ghost:gho:<level>:<ordinal>`. See [seed implementation](../sqa3dc_compound/seed.py) and [vectors](../sqa3dc_compound/synthetic_fixture/seed_vectors.json).

Track, order, stage index and companion families are absent from the random identity. Reversing a pair preserves the latent draw on common IDs, **not** necessarily the selected rows or final coordinates: the first stage can change the population and bounds. For V2 comparisons use the matching `r1__<family><level>__compound-v1` [singleton reference](../sqa3dc_compound/evaluation/singleton_reference.py), not V1 draws.

Cache location: `<cache>/<protocol>/<setting>/<scene>/replicate-0/`. The seal binds the manifest, which records input, configuration, implementation, environment and output hashes. `write` refuses an existing entry, `reuse` validates a hit or builds a miss, `verify` replays from Clean and compares, and geometry diagnostics read a verified entry. Do not use an old private cache as the write destination. Compare logical fields (R2) and the [canonical array digest](../sqa3dc_compound/digest.py) (R3), not just serialized file bytes (R4). Historical Windows Phase 3 smoke matched R2/R3 on 16 scene-settings, not the full population. Cross-platform real replay: **R5_UNVERIFIED**.

Geometry diagnostics compare exported coordinates back in the aligned frame. Survivor displacement is paired by original ID; ghosts are not displaced originals. Voxel coverage uses 0.05 and 0.10 m grids with the Clean minimum as origin. Retention, ghost fraction and coverage describe geometry, not QA accuracy.

## Predictions and scoring

Run inference externally on each chosen cloud with the same prompt and decoding settings. Submit JSONL with exactly one row per selected setting and processed QA ID; input order need not be sorted. Required fields: `qa_id` (processed `question_id`), `scene_id`, `setting_id`, integer `replicate: 0` and string `prediction`. Supply `--model-id` and `--inference-protocol-id` to `score`. Optional row declarations must agree with the run. For paired analysis include `protocol_id` and the corresponding `clean_array_sha256` on every row, including controls. See [row validation](../sqa3dc_compound/evaluation/prediction_schema.py).

The [pinned external evaluator](../DATA_ACCESS.md#prepare-the-external-scorer) normalizes the prediction and the **first** reference. EM is exact equality after normalization. EM-R also accepts a substring in either direction after removing whitespace. In particular, an empty normalized prediction against a nonempty reference scores EM=0, EM-R=1 under the historical rule. A missing prediction is **not** an empty string. Report accuracy in percent and contrasts in percentage points.

- For one setting, divide correct counts by all 3,519 QA; do not average per-scene percentages. For a complete track, average its settings equally, excluding Clean. Full V1 scoring additionally requires Clean rows (52,785 degraded rows + 3,519 Clean). For other tracks, `--include-clean` adds a matched control for loss and answer transitions.
- Select a subset with repeated `--setting-id`, a JSON list via `--setting-ids`, or `--preset`. A complete subset yields `subset_mean` with sorted IDs and their hash. Only a complete full track yields `Mean-15/90/180/1008` as appropriate. Duplicate or mismatched identities fail; missing or explicitly failed predictions yield `INCOMPLETE` without a mean. `--diagnostics-only` yields `NOT_COMPARABLE`.
- `--fixture-only` uses marked toy QA and predictions, with a finite lookup if no external scorer is provided. Summaries are prefixed `fixture_`. The 20 toy questions are independent of the 64-point grid and cannot estimate benchmark performance.

## Paired analysis

Formal `analyze` requires complete score reports, the original prediction files under `--prediction-root`, pinned `--qa-root` and `--scorer`. It verifies report hashes and replays predictions. Keep model, inference protocol, QA mapping, replicate and Clean identities matched. For fixture reports use `--fixture-only` consistently.

| Analysis | Contrast |
| --- | --- |
| `interaction` (V2) | With loss L(X) = score(Clean) − score(X), report L(AB) − L(A) − L(B). Positive means joint loss exceeds the sum of matched singleton losses. Supply both singleton and Clean reports. |
| `order` (V3) | Canonical score minus reverse score; a subset must include both orders of every selected pair. |
| `higher-order` (V4) | Equal-setting means by layer k; incomplete selections within a layer are labeled `subset_mean_k`, not full-layer means. |

For interaction and order, optional `--bootstrap` resamples paired **scenes** with replacement, retaining their QA counts. It uses 2,000 PCG64 draws, seed 20260628 and a 95% percentile interval. Formal intervals require all 67 scenes; a two-scene toy check is not population evidence.

## Evidence boundary

The historical V1 audit rescored 56,304 archived 3D-LLaVA predictions: Clean EM/EM-R **55.1861% / 57.8858%**; Mean-15 **49.9896% / 52.3956%**. These are historical regression values, not new inference. Neither those predictions nor that model is distributed. **V2/V3/V4 real model EM and EM-R: NOT_EVALUATED.**
