# Data access

The public package runs on synthetic inputs without a dataset, a model or an external scorer. Real inputs are **external and restricted**. Nothing in the CLI downloads them. Choose the path that fits your task:

| Task | Inputs you need |
| --- | --- |
| Try generation and scoring | Packaged [synthetic fixture](sqa3dc_compound/synthetic_fixture/); use `--fixture-only` for toy scoring. |
| Score your own test predictions | Authorized processed QA, the exact external scorer and your predictions. No geometry, PyTorch or model weights needed. |
| Generate a real V2, V3 or V4 cloud | Authorized processed Clean and alignment, the original processed test question member for local manifest preparation, and the CPU PyTorch reader. No answers, scorer, model or author-supplied manifest needed. |
| Recheck historical V1 predictions | Processed QA, the external scorer and the private historical prediction files. These are not a public download. |

## Obtain permission first

1. For scans, follow [ScanNet's application instructions and linked Terms of Use](https://github.com/ScanNet/ScanNet#scannet-data). Use is limited to noncommercial research and education. The agreement sets conditions for sharing with colleagues; it is not a public redistribution grant.
2. For original annotations, follow [SQA3D](https://github.com/SilongYong/SQA3D#license): the data is CC BY 4.0, distinct from its Apache-2.0 code and from ScanNet. Credit the authors and identify modifications. Original question IDs are not the processed evaluation IDs.
3. For the processed inputs, consult the [3D-LLaVA authors' data instructions](https://github.com/djiajunustc/3D-LLaVA#data) and the [pinned 3D-LLaVA-Data file tree](https://huggingface.co/datasets/djiajunustc/3D-LLaVA-Data/tree/f5aff5d554ff62a94f85458be3c8f7dee3346a32). Confirm your rights to use the processed files with their providers. The pinned tree does not declare a separate dataset license. Public availability does not remove the underlying terms. See [third-party notices](THIRD_PARTY_NOTICES.md).

Use a private workspace **outside this repository**, including for scripts, reports and caches. The examples below run from that workspace in a Python 3.11 or 3.12 environment with this package installed. The [package pins](sqa3dc_compound/pins.json) identify required bytes, not download credentials or licenses. Do not edit a pin to accommodate a different file.

## Prepare QA for scoring

If an authorized custodian supplies the pinned `questions.jsonl` and `answers.jsonl`, point `--qa-root` at their directory (or its parent if it is called `metadata`). Otherwise, obtain **only `eval_info.zip`** from the pinned processed release for this step. Its two test members are JSON Lines despite the `.json` suffix. The answer member is already byte-exact. The question member is not: V1 retains its original fields, then adds the split situation, question and references in a particular serialization.

For this revision only, the following offline converter reproduces both pins. It copies no annotation from this repository. The 31 numeric offsets preserve the historical split for prompts where splitting at the last period gives the wrong boundary; they apply only to the hash-checked member in its original order. They do not modify the prompt or gold. Use the code as `prepare_qa.py` in the private workspace and run `python prepare_qa.py eval_info.zip qa` with a **new** destination directory.

```python
import hashlib
import json
from pathlib import Path
import sys
import zipfile

archive, out = map(Path, sys.argv[1:])
with archive.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
if digest != "02d1b6ac709c35302c2d0553619520da50b4ccdeaee8d441022222bcd5a00d6d":
    raise SystemExit("Wrong eval_info.zip or incomplete download")
with zipfile.ZipFile(archive) as z:
    prefix = "eval_info/sqa3d/sqa3d_test_"
    questions = z.read(prefix + "question.json")
    answers = z.read(prefix + "answer.json")

def verify(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit("QA digest mismatch; no output directory created")

verify(questions, "71b167011f86a9310dc6ec75f225a0057a5010d6b7dee4b6a70530e4fb87d2fd")
verify(answers, "2681186f7d643ff68761286c4f28e2721cbcbf5adb184f287ca50d3e6719952d")
by_id = {row["question_id"]: row for row in map(json.loads, answers.splitlines())}
# Zero-based row -> situation length when the last period is not the V1 boundary.
offsets = {
    707:79, 718:79, 738:69, 745:69, 753:69, 756:69, 1019:92, 1052:92,
    1067:100, 1513:137, 1524:137, 1671:65, 1688:65, 1822:45, 2089:84,
    2208:80, 2257:104, 2293:104, 2393:103, 2395:103, 2562:87, 2565:87,
    2626:119, 2629:119, 2989:113, 2997:113, 2998:113, 3110:37, 3128:87,
    3142:87, 3170:87,
}
result = bytearray()
suffix = " Answer the question using a single word or phrase."
for i, row in enumerate(map(json.loads, questions.splitlines())):
    gold = by_id[row["question_id"]]
    prompt = row["text"].removesuffix(suffix)
    cut = offsets.get(i, prompt.rfind(". ") + 1)
    row.update(situation=prompt[:cut], question=prompt[cut+1:], answers=gold["text"])
    result.extend((json.dumps(row, ensure_ascii=True) + "\r\n").encode("ascii"))
verify(result, "4a141609e68b1be70f83f33ff27287d678592fbea8f1460b71fdb13fb3af385e")
out.mkdir(parents=True, exist_ok=False)
(out / "questions.jsonl").write_bytes(result)
(out / "answers.jsonl").write_bytes(answers)
```

The CLI checks both output hashes, the joint ID/scene/reference mapping, 3,519 test questions and 67 scenes. Do not deduplicate by raw SQA3D ID, re-sort, or normalize line endings. Keep references out of model inputs.

## Prepare the external scorer

Here, **official scoring** means the historical SQA3D-C scoring protocol, not a hosted SQA3D leaderboard. Its pin is for a **standalone extract**, not the entire [3D-LLaVA evaluator](https://github.com/djiajunustc/3D-LLaVA/blob/559e4ab55b421c4f3f782a5b73820b0e96316ca7/llava/eval/eval_sqa3d.py). The latter credits LEO. The extract is neither bundled here nor published under this project's license. Obtain the exact `sqa3d_metric.py` from an authorized source, or, **if authorized to use and adapt the upstream file**, prepare it locally as follows.

1. Obtain the [raw evaluator at the pinned commit](https://raw.githubusercontent.com/djiajunustc/3D-LLaVA/559e4ab55b421c4f3f782a5b73820b0e96316ca7/llava/eval/eval_sqa3d.py) as `eval_sqa3d.py`, retaining its exact bytes and upstream attribution. Do not use the HTML page or the current branch.
2. In the private workspace, use the following as `prepare_scorer.py` and run `python prepare_scorer.py eval_sqa3d.py sqa3d_metric.py`. It checks the source, extracts text without importing or executing it, checks the result and refuses to overwrite. Python may warn about legacy regex escapes; editing them would break the pin. Keep the [LEO MIT notice](https://github.com/embodied-generalist/embodied-generalist/blob/477dc44b8b18dbfbe6823c307436d896ec8b062e/LICENSE) with your local copy.

```python
import ast
import hashlib
import sys
from pathlib import Path

revision = "559e4ab55b421c4f3f782a5b73820b0e96316ca7"
source = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(source).hexdigest() != "0d6ed39f12bb5b73290233a61e072edb8ad43af6284b40895e225f701de8dc77":
    raise SystemExit("Wrong upstream evaluator; use the raw file at the pinned revision")
text = source.decode("utf-8")
functions = {node.name: ast.get_source_segment(text, node)
             for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)}
header = f"# Exact scoring functions from llava/eval/eval_sqa3d.py at {revision}.\nimport re\n\n"
result = (header + functions["clean_answer"] + "\n\n" + functions["answer_match"] + "\n").encode("utf-8")
digest = hashlib.sha256(result).hexdigest()
if digest != "0cfc7c4f1a4e823c0c9a470f1e5843163e6fdd91346bb56595e8370d11d47f47":
    raise SystemExit("Standalone scorer does not match the benchmark pin")
with Path(sys.argv[2]).open("xb") as f:
    f.write(result)
print(digest)
```

3. Provide `--scorer sqa3d_metric.py` explicitly; the loader verifies SHA-256 **before executing** the Python file. Use a trusted file only. From the private workspace, score predictions in the [required schema](docs/protocol.md):

```sh
python -m sqa3dc_compound score --track clean --qa-root qa --scorer sqa3d_metric.py --predictions clean_predictions.jsonl --model-id my-model --inference-protocol-id my-decoding --output reports/clean.json
```

`EXTERNAL_OFFICIAL_SCORER_REQUIRED` means no scorer was provided; `OFFICIAL_SCORER_MISMATCH` usually means the full upstream script, another revision or altered line endings. A `FROZEN_SHA` error names a mismatched metadata file. `--fixture-only` cannot fix a real evaluation: it selects a different QA population and labels every result as a fixture.

## Prepare Clean geometry

**Build the frozen manifest locally; there is no need to request it from the authors.** The [four-path setup guide](docs/real_data_setup.md) shows the exact command. The [builder](tools/prepare_scene_settings.py) combines authorized Clean files and processed question IDs with [project-measured V1 output checksums and lengths](public_metadata/v1_output_checksums.json). Those measurements describe historical files; they are not generated from Clean. The table contains neither scene names nor question IDs. The private result must have SHA-256 `980fe87f01115996796b1675cdd46f38ea82ec7748f8ff48b78ff5d3a1046676` before any PTH or pickle is loaded. Do not publish the resulting manifest.

From the pinned processed tree obtain `scannet/val.tar`, `scannet/super_points.tar` and `scannet/scannet_axis_align_matrix_trainval.pkl` under the applicable terms. The first two supply the per-scene files; the alignment is a separate file. Check the upstream object digests before extraction:

| Processed object | SHA-256 |
| --- | --- |
| `scannet/val.tar` | `ba1bf61852a99027e8c0a4d369a0e6613b640966c202ad6841820847791ff6cf` |
| `scannet/super_points.tar` | `236073571a5590008f3ebcbebfc1eda31a0e486f1f39b511ccfde7019023e768` |
| `scannet/scannet_axis_align_matrix_trainval.pkl` | `5388df2c1ba011dba2c954fe3b30dc22326e592796572f004e643f0c8f9d2e6b` |

For first-time setup also obtain the exact processed test question member from the pinned `eval_info.zip` described above (not the converted scoring questions). The builder needs all 67 test-scene pairs once and creates the following private layout. If you already have an authorized byte-exact private manifest you may still supply it with the required scene's Clean pair and pinned alignment. Do not reserialize tensors, alter row order or pre-apply alignment. Layout for `--data-root inputs`:

```text
inputs/
  metadata/scene_settings.jsonl
  private_clean/
    val/<scene_id>.pth
    super_points/<scene_id>.bin
    scannet_axis_align_matrix_trainval.pkl
```

The loader requires 15 matching test rows per scene, verifies each file's size and hash, and checks the matrix hash before unpickling. PTH contains `scene_id`, float32 `coord/color/normal` and int64 `semantic_gt20/semantic_gt200/instance_gt`; BIN contains one little-endian int64 membership per point. Only use trusted serialized inputs. No raw-scan preprocessing, train archive, historical degraded files or model checkpoint is needed for Compound generation. Replace `SCENE_ID` with a scene from the approved manifest:

```sh
python -m sqa3dc_compound generate --scene-id SCENE_ID --setting-id c2__den1-jit3__o-den-jit --data-root inputs --cache-root cache --cache-mode write
```

Use a **separate private cache** outside the input tree. The exported PTH/BIN are model-facing formats, not publicly redistributable outputs. Keep derived clouds, QA, predictions, reports containing identifiers and historical files private. For historical regression only, `historical-score` expects `--predictions-dir` with `clean_reference_predictions.jsonl` and 15 `<setting>_predictions.jsonl`, plus `--qa-root`, `--scorer` and a new `--output`. The legacy V1 positional generator is not included.
