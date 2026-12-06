# Third-party notices

The [project MIT license](LICENSE) covers SQA3D-C's own code, configuration, documentation and original synthetic examples. It does not relicense a dependency, a dataset, an external evaluator, a model or any output derived from a restricted scan. The Python package includes no upstream evaluator source, dataset records, weights, wheels or native libraries. See [Data access](DATA_ACCESS.md) for the authorized-input workflow.

## Data and research attribution

| Work | Role and terms |
| --- | --- |
| Dai et al., [ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes](https://github.com/ScanNet/ScanNet#citation), CVPR 2017 | Source of scene geometry. The [data agreement linked by ScanNet](https://github.com/ScanNet/ScanNet#scannet-data) is separate from the repository's MIT code license. No scans, derived geometry, alignment or superpoint files are shipped. |
| Ma et al., [SQA3D: Situated Question Answering in 3D Scenes](https://github.com/SilongYong/SQA3D), ICLR 2023 | Original situated QA annotations: [CC BY 4.0](https://github.com/SilongYong/SQA3D#license); upstream code: [Apache-2.0](https://github.com/SilongYong/SQA3D/blob/master/LICENSE). Cite the original annotations, retain attribution and identify changes when using adapted annotations. Neither original nor processed QA is included. |
| Deng et al., [3D-LLaVA: Towards Generalist 3D LMMs with Omni Superpoint Transformer](https://github.com/djiajunustc/3D-LLaVA), CVPR 2025 | Processed test inputs, historical V1 baseline and evaluation convention. [3D-LLaVA-Data revision](https://huggingface.co/datasets/djiajunustc/3D-LLaVA-Data/tree/f5aff5d554ff62a94f85458be3c8f7dee3346a32): no separate license declaration found. [Evaluator revision](https://github.com/djiajunustc/3D-LLaVA/blob/559e4ab55b421c4f3f782a5b73820b0e96316ca7/llava/eval/eval_sqa3d.py): no repository license file found at this commit. Neither is included; do not infer redistribution permission. |
| Huang et al., [An Embodied Generalist Agent in 3D World](https://github.com/embodied-generalist/embodied-generalist), ICML 2024 | LEO is credited in the 3D-LLaVA evaluator for its [answer normalization](https://github.com/embodied-generalist/embodied-generalist/blob/477dc44b8b18dbfbe6823c307436d896ec8b062e/data/data_utils.py#L322) and [answer matching](https://github.com/embodied-generalist/embodied-generalist/blob/477dc44b8b18dbfbe6823c307436d896ec8b062e/evaluator/scanqa_eval.py#L41). [MIT](https://github.com/embodied-generalist/embodied-generalist/blob/477dc44b8b18dbfbe6823c307436d896ec8b062e/LICENSE), Copyright (c) 2023 embodied-generalist. The 3D-LLaVA matcher is modified; the LEO grant alone is not evidence of a grant for that modification. |

The project's historical Step08 operators are the semantic reference for the Compound kernels, not third-party operator implementations copied into the package. The [operator registry](sqa3dc_compound/registry/operators.json) records the historical source hash. Two scene identifiers in the smoke preset are references, not scene contents. The 64-point grid and 20 fictional QA records are independent project fixtures. [The toy oracle](sqa3dc_compound/synthetic_fixture/toy_oracle.json) records the upstream scorer's results on six project-chosen strings and their normalized pairings. It contains no scorer implementation or real QA. It is not a general evaluator.

## Python dependencies

Versions below distinguish the published package requirements from the historical test environment. These components are installed separately; each distribution may include its own third-party notices. The table is not a license inventory for a bundled environment.

| Component | Version / use | Upstream license |
| --- | --- | --- |
| CPython | 3.11 or 3.12; Phase 5 tested 3.12.4 | [PSF License Agreement and historical notices](https://docs.python.org/3.12/license.html) |
| NumPy | 1.26.4; arrays, PCG64 and bootstrap | [BSD-3-Clause](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) |
| PyTorch | 2.6.0, optional `real` extra for PTH I/O; Phase 5 tested 2.6.0+cpu | [BSD-style license and component licenses](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE), [notices](https://github.com/pytorch/pytorch/blob/v2.6.0/NOTICE) |
| setuptools | >=77, build backend only; not a runtime pin | [MIT](https://github.com/pypa/setuptools/blob/main/LICENSE) |

Cite [the benchmark software](CITATION.cff) alongside the upstream works you actually use. Citation is not a substitute for a license or an access agreement.

## Website

[Astro](https://github.com/withastro/astro) 7.4.14 and @astrojs/check 0.9.12 (MIT),
[TypeScript](https://github.com/microsoft/TypeScript) 5.9.3 (Apache-2.0),
@types/three 0.187.0 (DefinitelyTyped, MIT) are build tools.
The browser viewer uses [Three.js](https://github.com/mrdoob/three.js) 0.187.0 (MIT)
and [Lucide](https://github.com/lucide-icons/lucide) 1.88.0 (ISC with inherited icon notices).
The build copies their upstream license files with Astro's to NOTICES.txt.
See the [lockfile](website/package-lock.json) for package origins, versions and integrity.
The scene and dotted cube mark are original project assets.
