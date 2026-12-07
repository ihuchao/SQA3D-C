# Prepare and use benchmark inputs

Run these examples from the repository root with Python 3.11 or 3.12. The examples use a POSIX shell. `../authorized` stands for your approved local source tree; create a separate, private sibling directory `../private` for outputs. Nothing here acquires data permissions or downloads a dataset.

## 1. Try the synthetic benchmark

```sh
python -m pip install .
python -B -m sqa3dc_compound registry validate
python -B -m sqa3dc_compound generate --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root ../private/toy-cache --cache-mode write
```

Expect 32 of 64 points. The [synthetic walkthrough](walkthrough.md) includes verification, geometry diagnostics and fixture-only scoring; it needs no real QA, PyTorch, model or external scorer.

## 2. Prepare authorized real inputs

Obtain permission under the [ScanNet agreement](https://github.com/ScanNet/ScanNet#scannet-data) and follow the [3D-LLaVA data instructions](https://github.com/djiajunustc/3D-LLaVA#data). The [processed revision](https://huggingface.co/datasets/djiajunustc/3D-LLaVA-Data/tree/f5aff5d554ff62a94f85458be3c8f7dee3346a32) is `f5aff5d554ff62a94f85458be3c8f7dee3346a32`. The [SQA3D annotation license](https://github.com/SilongYong/SQA3D#license) applies to the original annotations; it is not a redistribution grant for all processed inputs. See [data access](../DATA_ACCESS.md) for object SHA-256 values and [third-party notices](../THIRD_PARTY_NOTICES.md) for attribution.

Use an authorized, already-extracted copy, or verify the four local archive/object hashes against [the Clean and QA pins](../DATA_ACCESS.md#prepare-clean-geometry) before extracting:

```sh
(cd ../authorized && sha256sum -c - <<'PINS'
ba1bf61852a99027e8c0a4d369a0e6613b640966c202ad6841820847791ff6cf  scannet/val.tar
236073571a5590008f3ebcbebfc1eda31a0e486f1f39b511ccfde7019023e768  scannet/super_points.tar
5388df2c1ba011dba2c954fe3b30dc22326e592796572f004e643f0c8f9d2e6b  scannet/scannet_axis_align_matrix_trainval.pkl
02d1b6ac709c35302c2d0553619520da50b4ccdeaee8d441022222bcd5a00d6d  eval_info.zip
PINS
)
```

Use regular files from `val/` and `super_points/` beneath `../authorized/scannet`. Use the separate alignment pickle and `eval_info/sqa3d/sqa3d_test_question.json` from `eval_info.zip`. The latter is a JSON Lines member with SHA-256 `71b167011f86a9310dc6ec75f225a0057a5010d6b7dee4b6a70530e4fb87d2fd`; the converted scoring questions are **not** a substitute. No test answers are required to generate geometry.

```sh
python -m pip install '.[real]'
python -B tools/prepare_scene_settings.py --clean-root ../authorized/scannet --alignment ../authorized/scannet/scannet_axis_align_matrix_trainval.pkl --questions ../authorized/eval_info/sqa3d/sqa3d_test_question.json --output ../private/inputs
```

Allow space for private copies of 67 PTH/BIN pairs, alignment and the manifest. The output must not exist. The builder takes question IDs in processed source order; it does not print them. In the [public checksum table](../public_metadata/v1_output_checksums.json), each public V1 setting has 67 rows in ascending scene-name order; the names themselves are **absent**. The four cells are historical degraded PTH SHA-256, PTH byte length, BIN SHA-256 and BIN byte length. These are measurements of project-produced V1 files, **not** checksums derived from upstream Clean, nor permission to share any underlying file.

Success reports 1,005 rows and SHA-256 `980fe87f01115996796b1675cdd46f38ea82ec7748f8ff48b78ff5d3a1046676`. That authenticates the original key order, CRLF, QA membership and every file reference. The frozen reader checks all 67 scenes before the new root becomes available. An absent member, digest mismatch or existing destination is an error; there is no download, fallback or hand-written substitute. Keep `inputs/metadata/scene_settings.jsonl` private.

## 3. Generate and replay a real cloud

The first public smoke-preset scene is a convenient choice. Cache and exported PTH/BIN stay outside both the repository and the private input root.

```sh
SCENE=$(python -c "import json; print(json.load(open('sqa3dc_compound/registry/presets.json'))['smoke_fixed']['scene_ids'][0])")
python -B -m sqa3dc_compound generate --scene-id "$SCENE" --setting-id c2__den1-jit3__o-den-jit --data-root ../private/inputs --cache-root ../private/cache --cache-mode write
python -B -m sqa3dc_compound verify --scene-id "$SCENE" --setting-id c2__den1-jit3__o-den-jit --data-root ../private/inputs --cache-root ../private/cache
```

Look under `cache/sqa3dc_compound_v1/<setting>/<scene>/replicate-0/` for `val/` and `super_points/`. Run inference separately on authorized data. This is a single scene/setting example, not a new model score. V2/V3/V4 model results remain **NOT_EVALUATED**; cross-platform real replay remains **R5_UNVERIFIED**.

## 4. Score external predictions

[Prepare the frozen QA files](../DATA_ACCESS.md#prepare-qa-for-scoring) and [prepare the trusted standalone scorer](../DATA_ACCESS.md#prepare-the-external-scorer) under the applicable terms. Geometry preparation does not create either of them. Use your own predictions in the [required schema](protocol.md#predictions-and-scoring).

```sh
python -B -m sqa3dc_compound score --track clean --qa-root ../private/qa --scorer ../private/sqa3d_metric.py --predictions ../private/clean_predictions.jsonl --model-id my-model --inference-protocol-id my-decoding --output ../private/reports/clean.json
```

This is the historical SQA3D-C protocol, not a hosted leaderboard. Never use `--fixture-only` for real predictions. No scorer source, historical predictions, model weights, real QA or geometry are included.
